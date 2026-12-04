"""How a save is built: the loaded spec with the user's edits applied, checked
against the view spec schema's contracts."""

import copy

import wandb_workspaces.reports.v2 as wr
import wandb_workspaces.workspaces as ws
from wandb_workspaces.workspaces import _save

from .fake_view_server import (
    UPDATED_AT_SAVED,
    FakeViewServer,
    capture_termwarns,
    fetch_then_save,
    load_workspace,
    save_workspace,
)
from .spec_harness import SPEC_FIXTURES_DIR, load_spec, minimal_spec, run_set

APP_SPEC = load_spec(SPEC_FIXTURES_DIR / "app-panel-sandbox.json")

MODERN_LINE_PLOT = {
    "xAxis": "_step",
    "smoothingType": "gaussian",
    "smoothingWeight": 3,
    "excludeOutliers": "exclude-outliers",
    "showLegend": False,
    "showOriginalAfterSmoothing": True,
}


def test_workspace_settings_are_read_from_the_modern_block_and_edited_in_place():
    """The app keeps workspace settings in `workspaceSettings.linePlot`. The
    SDK reads them from there, and an edit changes only the key edited."""
    spec = minimal_spec(
        workspaceSettings={
            "linePlot": dict(MODERN_LINE_PLOT),
            "scatterDefaultByWorkspaceType": True,
        }
    )
    server = FakeViewServer(spec=spec)
    workspace = load_workspace(server)

    assert workspace.settings.smoothing_type == "gaussian"
    assert workspace.settings.smoothing_weight == 3
    assert workspace.settings.ignore_outliers is True
    assert workspace.settings.remove_legends_from_panels is True

    workspace.settings.smoothing_weight = 5
    save_workspace(server, workspace)
    [saved] = server.saved_specs()

    assert saved["section"]["workspaceSettings"] == {
        "linePlot": {**MODERN_LINE_PLOT, "smoothingWeight": 5},
        "scatterDefaultByWorkspaceType": True,
    }
    assert "settings" not in saved["section"]


def test_editing_legacy_workspace_settings_writes_the_modern_block():
    """A workspace saved before `workspaceSettings` has only the legacy
    `settings`. An edit writes the modern block, which the app reads first;
    the legacy block is sent as loaded."""
    legacy = {"xAxis": "_step", "smoothingType": "none", "smoothingWeight": 0}
    server = FakeViewServer(spec=minimal_spec(settings=dict(legacy)))
    workspace = load_workspace(server)
    workspace.settings.ignore_outliers = True
    save_workspace(server, workspace)
    [saved] = server.saved_specs()

    # The app's migration of the stored block plus the edit: no SDK default
    # the stored block did not have.
    assert saved["section"]["workspaceSettings"] == {
        "linePlot": {**legacy, "excludeOutliers": "exclude-outliers"}
    }
    assert saved["section"]["settings"] == legacy


def test_a_stored_setting_with_no_place_in_the_modern_block_stays_where_it_was(
    monkeypatch,
):
    """The panel bank's settings can hold a key the modern block has no
    place for, such as the old `toggleRunAggregation`. An edit writes the
    modern block without it, leaves it where it was stored, and so warns
    about nothing."""
    warnings = capture_termwarns(monkeypatch)
    spec = minimal_spec(settings={"xAxis": "_step"})
    bank_settings = {"showEmptySections": False, "toggleRunAggregation": True}
    spec["section"]["panelBankConfig"]["settings"] = dict(bank_settings)
    server = FakeViewServer(spec=spec)
    workspace = load_workspace(server)
    workspace.settings.smoothing_weight = 7
    save_workspace(server, workspace)
    [saved] = server.saved_specs()

    assert saved["section"]["workspaceSettings"] == {
        "showEmptySections": False,
        "linePlot": {"xAxis": "_step", "smoothingWeight": 7},
    }
    assert saved["section"]["panelBankConfig"]["settings"] == bank_settings
    assert not [w for w in warnings if "schema" in w]


def test_legacy_settings_the_sdk_does_not_model_survive_an_edit():
    """The modern block is built from the stored legacy block, so a key the
    SDK has no attribute for moves with the rest, and a current key stored
    in the legacy block is read."""
    legacy = {
        "xAxis": "_step",
        "xAxisFormat": "datetime",
        "displayFullRunName": True,
        "excludeOutliers": "exclude-outliers",
    }
    server = FakeViewServer(spec=minimal_spec(settings=dict(legacy)))
    workspace = load_workspace(server)
    assert workspace.settings.ignore_outliers is True

    workspace.settings.smoothing_weight = 5
    save_workspace(server, workspace)
    [saved] = server.saved_specs()

    assert saved["section"]["workspaceSettings"] == {
        "linePlot": {**legacy, "smoothingWeight": 5}
    }


def test_a_modern_block_holding_only_ref_is_filled_from_the_legacy_block():
    """The app reads `workspaceSettings` as soon as it has a key other than
    `ref`, so a partial block would make it drop every legacy setting."""
    legacy = {"xAxis": "_step", "smoothingType": "gaussian", "smoothingWeight": 3}
    ref = {"type": "runs", "viewID": "v", "id": "r"}
    spec = minimal_spec(settings=dict(legacy), workspaceSettings={"ref": ref})
    server = FakeViewServer(spec=spec)
    workspace = load_workspace(server)
    workspace.settings.smoothing_weight = 9
    save_workspace(server, workspace)
    [saved] = server.saved_specs()

    assert saved["section"]["workspaceSettings"] == {
        "ref": ref,
        "linePlot": {**legacy, "smoothingWeight": 9},
    }


def test_editing_legacy_section_settings_writes_the_modern_block():
    legacy = {"xAxis": "_step", "smoothingWeight": 2, "colorRunNames": False}
    spec = minimal_spec()
    spec["section"]["panelBankConfig"]["sections"] = [
        _bank_section("s1", "A", localPanelSettings=dict(legacy))
    ]
    server = FakeViewServer(spec=spec)
    workspace = load_workspace(server)
    workspace.sections[0].panel_settings.smoothing_weight = 7
    save_workspace(server, workspace)
    [saved] = server.saved_specs()

    [section] = saved["section"]["panelBankConfig"]["sections"]
    assert section["sectionSettings"] == {"linePlot": {**legacy, "smoothingWeight": 7}}
    assert section["localPanelSettings"] == legacy


def test_an_unedited_legacy_workspace_is_sent_as_loaded():
    spec = minimal_spec(settings={"xAxis": "_step", "smoothingWeight": 2})
    spec["section"]["panelBankConfig"]["sections"] = [
        _bank_section("s1", "A", localPanelSettings={"smoothingWeight": 1})
    ]
    assert fetch_then_save(copy.deepcopy(spec)) == spec


def _bank_section(id, name, **overrides):
    section = {
        "__id__": id,
        "name": name,
        "isOpen": False,
        "panels": [],
        "sorted": 0,
        "pinned": False,
        "isPanelsAuto": False,
    }
    section.update(overrides)
    return section


def test_an_edited_panel_in_an_auto_section_is_marked_custom():
    """The app's save keeps only `isAuto: false` panels in an auto section
    and regenerates the rest, so the edit must mark the panel custom. The
    untouched panel is sent as loaded, and so is everything on a second
    save."""
    panels = [
        {
            "__id__": "p1",
            "viewType": "Run History Line Plot",
            "config": {"chartTitle": "loss", "metrics": ["loss"], "xAxis": "_step"},
        },
        {
            "__id__": "p2",
            "viewType": "Run History Line Plot",
            "config": {"chartTitle": "acc", "metrics": ["acc"], "xAxis": "_step"},
        },
    ]
    spec = minimal_spec()
    spec["section"]["panelBankConfig"]["sections"] = [
        _bank_section("s1", "A", panels=panels, isPanelsAuto=True)
    ]
    server = FakeViewServer(spec=spec)
    workspace = load_workspace(server)
    workspace.sections[0].panels[0].title = "training loss"
    save_workspace(server, workspace)
    save_workspace(server, workspace)
    first, second = server.saved_specs()

    edited, untouched = first["section"]["panelBankConfig"]["sections"][0]["panels"]
    assert edited["config"]["chartTitle"] == "training loss"
    assert edited["isAuto"] is False
    assert untouched == panels[1]
    assert second == first


def test_a_panel_or_section_put_in_place_of_another_takes_nothing_from_it():
    """A replacement is new content: the keys the SDK does not model on the
    panel or section it replaced are dropped with it."""
    panel = {
        "__id__": "p1",
        "key": "loss",
        "viewType": "Run History Line Plot",
        "config": {"metrics": ["loss"], "xAxis": "_step", "notModeled": 1},
    }
    spec = minimal_spec()
    spec["section"]["panelBankConfig"]["sections"] = [
        _bank_section("s1", "A", panels=[panel]),
        _bank_section("s2", "B", notModeled=1),
    ]

    def replace(workspace):
        workspace.sections[0].panels[0] = wr.LinePlot(y=["val_acc"])
        workspace.sections[1] = ws.Section(name="C")

    saved = fetch_then_save(copy.deepcopy(spec), replace)

    first, second = saved["section"]["panelBankConfig"]["sections"]
    (new_panel,) = first["panels"]
    assert new_panel["config"]["metrics"] == ["val_acc"]
    assert new_panel["__id__"] != "p1"
    assert "key" not in new_panel
    assert "notModeled" not in new_panel["config"]
    assert second["name"] == "C"
    assert "notModeled" not in second


def test_a_new_run_setting_shows_the_run_in_an_additive_tree():
    """With `root: 0` the tree lists the visible runs. A new `RunSettings`
    is not disabled unless the user says so, so an entry made to set a
    color also shows the run: it joins the tree."""
    spec = minimal_spec(
        runSets=[run_set(selections={"root": 0, "bounds": [], "tree": ["run-a"]})]
    )
    server = FakeViewServer(spec=spec)
    workspace = load_workspace(server)
    workspace.runset_settings.run_settings["run-c"] = ws.RunSettings(color="red")
    save_workspace(server, workspace)
    [saved] = server.saved_specs()

    assert saved["section"]["runSets"][0]["selections"]["tree"] == ["run-a", "run-c"]
    assert saved["section"]["customRunColors"]["run-c"] == "red"


def test_a_new_run_setting_on_a_grouped_additive_tree_warns(monkeypatch):
    """The SDK cannot add a run to a tree that lists the visible runs by
    group. The color is written, the tree is sent as loaded, and a warning
    says the run was not shown."""
    warnings = capture_termwarns(monkeypatch)
    grouped = [{"value": "group-a", "children": ["run-a"], "skip": False}]
    spec = minimal_spec(
        runSets=[run_set(selections={"root": 0, "bounds": [], "tree": grouped})]
    )
    server = FakeViewServer(spec=spec)
    workspace = load_workspace(server)
    workspace.runset_settings.run_settings["run-c"] = ws.RunSettings(color="red")
    save_workspace(server, workspace)
    [saved] = server.saved_specs()

    assert saved["section"]["runSets"][0]["selections"]["tree"] == grouped
    assert saved["section"]["customRunColors"]["run-c"] == "red"
    assert len(warnings) == 1
    assert "visibility changes were not saved" in warnings[0]


def test_a_colored_run_outside_an_additive_tree_loads_hidden_and_can_be_shown():
    """With `root: 0`, a run with a stored color that the tree does not list
    is hidden. It loads as disabled, changing its color leaves it hidden,
    and enabling it adds it to the tree."""
    spec = minimal_spec(
        customRunColors={"run-b": "#00ff00"},
        runSets=[run_set(selections={"root": 0, "bounds": [], "tree": ["run-a"]})],
    )
    server = FakeViewServer(spec=spec)
    workspace = load_workspace(server)
    run_b = workspace.runset_settings.run_settings["run-b"]
    assert run_b.disabled is True

    run_b.color = "red"
    save_workspace(server, workspace)
    assert server.saved_specs()[-1]["section"]["runSets"][0]["selections"]["tree"] == [
        "run-a"
    ]

    run_b.disabled = False
    save_workspace(server, workspace)
    assert server.saved_specs()[-1]["section"]["runSets"][0]["selections"]["tree"] == [
        "run-a",
        "run-b",
    ]


# What the save path relies on: the rebuild is a pure function of the
# public objects, so saving again without an edit sends the same spec.


def test_saving_a_new_workspace_again_sends_the_same_spec():
    workspace = ws.Workspace(
        entity="ent", project="proj", sections=[ws.Section(name="S")]
    )
    server = FakeViewServer()
    assert _save.rebuilt_spec(workspace) == _save.rebuilt_spec(workspace)
    save_workspace(server, workspace)
    assert _save.rebuilt_spec(workspace) == _save.rebuilt_spec(workspace)
    save_workspace(server, workspace)
    first, second = server.saved_specs()
    assert second == first


def test_saving_a_loaded_workspace_again_sends_the_same_spec():
    server = FakeViewServer(spec=copy.deepcopy(APP_SPEC))
    workspace = load_workspace(server)
    save_workspace(server, workspace)
    save_workspace(server, workspace)
    first, second = server.saved_specs()
    assert first == APP_SPEC
    assert second == APP_SPEC


def test_an_edit_lands_on_its_own_section_when_hidden_panels_was_loaded_first():
    """The rebuild puts Hidden Panels last, so the rebuilt sections are a
    permutation of the loaded ones; each edit must follow its section."""
    spec = minimal_spec()
    spec["section"]["panelBankConfig"]["sections"] = [
        _bank_section("hp", "Hidden Panels", unmodeled="hp"),
        _bank_section("a", "A", unmodeled="a"),
    ]
    server = FakeViewServer(spec=spec)
    workspace = load_workspace(server)
    workspace.sections[1].is_open = True
    save_workspace(server, workspace)
    [saved] = server.saved_specs()

    sections = {s["name"]: s for s in saved["section"]["panelBankConfig"]["sections"]}
    assert sections["A"]["isOpen"] is True
    assert sections["A"]["unmodeled"] == "a"
    assert sections["Hidden Panels"]["isOpen"] is False
    assert sections["Hidden Panels"]["unmodeled"] == "hp"


def test_section_settings_are_read_from_the_modern_block_and_edited_in_place():
    section = {
        "__id__": "s1",
        "name": "Charts",
        "isOpen": True,
        "panels": [],
        "sectionSettings": {
            "linePlot": {"smoothingType": "average", "smoothingWeight": 2}
        },
    }
    spec = minimal_spec(
        panelBankConfig={"state": 1, "settings": {}, "sections": [section]}
    )
    server = FakeViewServer(spec=spec)
    workspace = load_workspace(server)

    assert workspace.sections[0].panel_settings.smoothing_type == "average"

    workspace.sections[0].panel_settings.smoothing_weight = 4
    save_workspace(server, workspace)
    [saved] = server.saved_specs()
    [saved_section] = saved["section"]["panelBankConfig"]["sections"]

    assert saved_section["sectionSettings"]["linePlot"]["smoothingWeight"] == 4
    assert saved_section["sectionSettings"]["linePlot"]["smoothingType"] == "average"
    assert "localPanelSettings" not in saved_section


def test_a_second_save_starts_from_the_first():
    """After a save, the next edit is applied onto what was just stored, so
    fields the SDK does not model survive a second save too."""
    server = FakeViewServer(spec=copy.deepcopy(APP_SPEC))
    workspace = load_workspace(server)
    workspace.sections[0].is_open = False
    save_workspace(server, workspace)
    workspace.runset_settings.query = "loss"
    save_workspace(server, workspace)

    first, second = server.saved_specs()
    assert second["section"]["runSets"][0]["search"]["query"] == "loss"
    assert second["section"]["panelBankConfig"]["sections"][0]["isOpen"] is False
    assert second["section"]["customRunNames"] == APP_SPEC["section"]["customRunNames"]
    assert second["section"]["runSets"][0]["runFeed"]["pageSize"] == 20


# The app fixture with its run set filter stored as the legacy tree:
# OR[AND[loss <= 0.5, lr = 0.01]].
LEGACY_FILTERS_SPEC = load_spec(SPEC_FIXTURES_DIR / "legacy-filters.json")
LEGACY_FILTERS = LEGACY_FILTERS_SPEC["section"]["runSets"][0]["filters"]


def _spec_with_legacy_filters():
    return copy.deepcopy(LEGACY_FILTERS_SPEC)


def test_legacy_filters_the_user_did_not_change_are_sent_as_stored():
    """The SDK reads a filter stored in the legacy tree format as v2. It
    does not write that conversion back unless the user changes the filter:
    the app converts it when it next saves."""

    def edit_the_query(workspace):
        workspace.runset_settings.query = "abc"

    spec = _spec_with_legacy_filters()

    assert fetch_then_save(spec) == spec
    saved = fetch_then_save(spec, edit_the_query)
    assert saved["section"]["runSets"][0]["filters"] == LEGACY_FILTERS


def test_an_edit_to_legacy_filters_writes_the_whole_filter_in_the_v2_format():
    """The two rebuilds hold the filter as v2, so applying their difference
    onto the stored legacy tree would leave the legacy root around v2 items.
    The edited filter is written whole."""

    def change_the_filter(workspace):
        workspace.runset_settings.filters = "SummaryMetric('loss') <= 0.2"

    saved = fetch_then_save(_spec_with_legacy_filters(), change_the_filter)

    filters = saved["section"]["runSets"][0]["filters"]
    assert filters["filterFormat"] == "filterV2"
    assert "op" not in filters
    [item] = filters["filters"]
    assert item["key"] == {"section": "summary", "name": "loss"}
    assert item["value"] == 0.2


def test_a_condition_added_to_legacy_filters_is_joined_with_and():
    """Written onto the legacy tree, the added condition would sit beside
    the stored ones under the tree's OR root, and read back as `or`."""

    def add_a_condition(workspace):
        workspace.runset_settings.filters += " and Config('batch_size') == 32"

    saved = fetch_then_save(_spec_with_legacy_filters(), add_a_condition)

    reloaded = load_workspace(FakeViewServer(spec=saved))
    assert reloaded.runset_settings.filters == (
        'SummaryMetric("loss") <= 0.5 and Config("lr") == 0.01 '
        'and Config("batch_size") == 32'
    )


def test_a_new_group_color_writes_the_id_of_a_run_set_stored_without_one():
    """A group color is keyed by the run set's id. A run set stored with an
    empty id is given one by the SDK; it is written when a group color that
    uses it is, and not before."""

    def color_a_group(workspace):
        workspace.runset_settings.groupby = [ws.Config("model")]
        workspace.runset_settings.group_colors = {"resnet": "#2A9D8F"}

    spec = copy.deepcopy(APP_SPEC)
    spec["section"]["runSets"][0]["id"] = ""

    assert fetch_then_save(spec) == spec
    saved = fetch_then_save(spec, color_a_group)

    run_set_id = saved["section"]["runSets"][0]["id"]
    assert run_set_id
    [key] = [
        k for k, v in saved["section"]["customRunColors"].items() if v == "#2A9D8F"
    ]
    assert run_set_id in key


def test_keys_the_write_contract_rejects_are_sent_as_loaded_without_a_warning(
    monkeypatch, caplog
):
    """The app carries `vizExpanded` through from the stored row and the
    write contract rejects it. The SDK does the same: it is sent back as
    loaded. The user can do nothing about it, so it is a debug log, not a
    warning."""
    warnings = capture_termwarns(monkeypatch)
    spec = copy.deepcopy(APP_SPEC)
    spec["vizExpanded"] = False

    with caplog.at_level("DEBUG", logger="wandb_workspaces.workspaces"):
        saved = fetch_then_save(spec)

    assert saved["vizExpanded"] is False
    assert not [w for w in warnings if "schema" in w]
    [record] = [r for r in caplog.records if "write contract" in r.getMessage()]
    assert ".vizExpanded" in record.getMessage()


def test_values_a_save_writes_outside_the_write_contract_are_warned_about(
    monkeypatch, caplog
):
    """A new panel whose model writes keys the contract rejects was not
    carried from a stored spec, so it is a warning. The warning names the
    section and panel as the user knows them, gives the reason for each
    value, and does not say whose fault it is: the check cannot tell."""
    import wandb_workspaces.reports.v2 as wr

    warnings = capture_termwarns(monkeypatch)
    workspace = ws.Workspace(
        entity="ent",
        project="proj",
        sections=[ws.Section(name="Charts", panels=[wr.ParameterImportancePlot()])],
    )
    with caplog.at_level("DEBUG", logger="wandb_workspaces.workspaces"):
        save_workspace(FakeViewServer(), workspace)

    [warning] = [w for w in warnings if "schema" in w]
    lines = warning.splitlines()
    assert lines[0] == (
        "5 values in the saved workspace do not match the view spec schema"
    )
    assert lines[1].startswith("this SDK version checks against (wandb-workspaces ")
    assert lines[3:9] == [
        'Section "Charts", panel 1 (Parameter Importance):',
        "  config.columnOrder: not in the schema",
        "  config.columnWidths: not in the schema",
        "  config.columnsPinned: not in the schema",
        "  config.onlyShowSelected: not in the schema",
        "  config.pageSize: not in the schema",
    ]
    assert lines[-1] == _save.ISSUES_URL
    assert "bug" not in warning
    [record] = [r for r in caplog.records if "by path" in r.getMessage()]
    assert (
        ".section.panelBankConfig.sections[0].panels[0].config.columnOrder"
        in record.getMessage()
    )


def test_the_warning_for_one_value_is_worded_for_one():
    spec = minimal_spec()
    spec["section"]["runSets"][0]["stray"] = 1
    error = (("section", "runSets", 0, "stray"), "not in the schema")

    lines = _save.write_warning(spec, [error]).splitlines()

    assert lines[0] == (
        "1 value in the saved workspace does not match the view spec schema"
    )
    assert lines[3:5] == ["Run set 1:", "  stray: not in the schema"]


def test_a_save_the_server_refuses_does_not_warn_about_the_schema(monkeypatch):
    """The warning is about the saved workspace, so it is only shown once
    the server has accepted the spec."""
    import pytest

    import wandb_workspaces.reports.v2 as wr

    warnings = capture_termwarns(monkeypatch)
    workspace = ws.Workspace(
        entity="ent",
        project="proj",
        sections=[ws.Section(name="Charts", panels=[wr.ParameterImportancePlot()])],
    )
    with pytest.raises(RuntimeError):
        save_workspace(FakeViewServer(upsert_error=RuntimeError("refused")), workspace)

    assert not [w for w in warnings if "schema" in w]


def test_a_schema_check_that_fails_does_not_lose_the_save(monkeypatch):
    """The server has the save by the time the check runs, so the workspace
    records it whatever the check does: the save returns, and the next one
    is an update guarded by the new timestamp, not a conflict with the
    first or a second view."""
    from wandb_workspaces.workspaces import _contract

    def broken_check(spec):
        raise RuntimeError("the check broke")

    monkeypatch.setattr(_contract, "write_errors", broken_check)
    server = FakeViewServer(spec=copy.deepcopy(APP_SPEC))
    workspace = load_workspace(server)
    workspace.settings.max_runs = 17

    save_workspace(server, workspace)

    assert workspace._internal_name == "nw-saved-v"
    assert workspace._internal_updated_at == UPDATED_AT_SAVED
    workspace.settings.max_runs = 18
    save_workspace(server, workspace)
    assert len(server.upserts()) == 2


def test_a_spec_outside_the_read_contract_still_loads_without_a_warning(
    monkeypatch, caplog
):
    """A stored run set without `selections` fails the read contract. The
    app loads it anyway, and so does the SDK, quietly."""
    warnings = capture_termwarns(monkeypatch)
    spec = copy.deepcopy(APP_SPEC)
    del spec["section"]["runSets"][0]["selections"]

    with caplog.at_level("DEBUG", logger="wandb_workspaces.workspaces._api"):
        workspace = load_workspace(FakeViewServer(spec=spec))

    assert isinstance(workspace, ws.Workspace)
    assert not [w for w in warnings if "schema" in w]
    [record] = [r for r in caplog.records if "read contract" in r.getMessage()]
    assert "selections" in record.getMessage()


def test_the_read_contract_is_not_checked_on_load_unless_debug_logging_is_on(
    monkeypatch, caplog
):
    """The check's result only ever goes to the debug log, and it visits
    every value in the spec, so a load does not run it for nobody to see."""
    from wandb_workspaces.workspaces import _contract

    checked = []
    real = _contract.read_errors
    monkeypatch.setattr(
        _contract, "read_errors", lambda spec: checked.append(1) or real(spec)
    )
    server = FakeViewServer(spec=copy.deepcopy(APP_SPEC))

    with caplog.at_level("INFO", logger="wandb_workspaces.workspaces"):
        load_workspace(server)
    assert checked == []

    with caplog.at_level("DEBUG", logger="wandb_workspaces.workspaces"):
        load_workspace(server)
    assert checked == [1]
