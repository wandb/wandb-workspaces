"""Edits the comparison of two rebuilds cannot place on its own.

A save applies the difference between what the SDK's objects described right
after loading and what they describe now onto the loaded spec. These check
the cases that need more than that: a panel moved to another section keeps
what the SDK does not model, run sets beyond the first are sent as loaded, a
field set to its default is written when the stored spec lacks it, and an
edit changes nothing outside the part of the spec it belongs to.
"""

import copy
import dataclasses

import pytest

import wandb_workspaces.reports.v2 as wr
import wandb_workspaces.workspaces as ws
from wandb_workspaces import expr
from wandb_workspaces.workspaces import _fields_set

from .fake_view_server import (
    FakeViewServer,
    capture_termwarns,
    fetch_then_save,
    load_workspace,
    save_workspace,
)
from .spec_harness import (
    SPEC_FIXTURES_DIR,
    bank_section,
    line_plot,
    sections_of,
    spec_fixtures,
    spec_with_sections,
    corpus_root,
    corpus_specs,
    diff_specs,
    format_path,
    load_spec,
    minimal_spec,
    run_set,
    write_errors,
)

APP_SPEC = load_spec(SPEC_FIXTURES_DIR / "app-panel-sandbox.json")


def _all_specs():
    """The spec fixtures, and the corpus specs marked `corpus` so they
    run only with `SPEC_CORPUS` set (see test_spec_corpus.py)."""
    params = [pytest.param(p, id=p.stem) for p in spec_fixtures()]
    root = corpus_root()
    params += [
        pytest.param(p, id=f"corpus/{p.relative_to(root)}", marks=[pytest.mark.corpus])
        for p in corpus_specs()
    ]
    return params


# The three limits of the diff of rebuilds, now gone


def test_a_panel_moved_to_another_section_keeps_what_the_sdk_does_not_model():
    panel = line_plot(
        "p1",
        "loss",
        unmodelled={"kept": True},
        layout={"x": 0, "y": 0, "w": 12, "h": 6},
    )
    spec = spec_with_sections(
        bank_section("a", "A", [panel]), bank_section("b", "B", [])
    )

    def move(workspace):
        moved = workspace.sections[0].panels.pop(0)
        workspace.sections[1].panels.append(moved)

    saved = fetch_then_save(copy.deepcopy(spec), edit=move)

    first, second = sections_of(saved)
    assert first["panels"] == []
    assert second["panels"] == [panel]


def _unmodelled_panel():
    return line_plot(
        "p1",
        "loss",
        unmodelled={"kept": True},
        layout={"x": 0, "y": 0, "w": 12, "h": 6},
    )


def _move_into_an_appended_section(workspace):
    panel = workspace.sections[0].panels.pop(0)
    workspace.sections.append(ws.Section(name="New", panels=[panel]))


def _move_into_an_inserted_section(workspace):
    panel = workspace.sections[0].panels.pop(0)
    workspace.sections.insert(0, ws.Section(name="New", panels=[panel]))


def _replace_the_section_with_one_holding_its_panels(workspace):
    section = workspace.sections[0]
    workspace.sections[0] = ws.Section(name="New", panels=section.panels)


@pytest.mark.parametrize(
    "edit",
    [
        _move_into_an_appended_section,
        _move_into_an_inserted_section,
        _replace_the_section_with_one_holding_its_panels,
    ],
)
def test_a_panel_moved_to_a_new_section_keeps_what_the_sdk_does_not_model(edit):
    panel = _unmodelled_panel()
    spec = spec_with_sections(bank_section("a", "A", [panel]))

    saved = fetch_then_save(copy.deepcopy(spec), edit=edit)

    [new] = [s for s in sections_of(saved) if s["name"] == "New"]
    assert new["panels"] == [panel]


def _copy_into_a_new_section_after(workspace):
    duplicate = copy.deepcopy(workspace.sections[0].panels[0])
    workspace.sections.append(ws.Section(name="New", panels=[duplicate]))


def _copy_into_a_new_section_before(workspace):
    duplicate = copy.deepcopy(workspace.sections[0].panels[0])
    workspace.sections.insert(0, ws.Section(name="New", panels=[duplicate]))


def _copy_before_the_original(workspace):
    panels = workspace.sections[0].panels
    panels.insert(0, copy.deepcopy(panels[0]))


@pytest.mark.parametrize(
    "edit",
    [
        _copy_into_a_new_section_after,
        _copy_into_a_new_section_before,
        _copy_before_the_original,
    ],
    ids=["new section after", "new section before", "same section, before"],
)
def test_a_copied_panel_and_its_original_keep_what_the_sdk_does_not_model(edit):
    """Wherever the copy is put: the first of the two in the spec keeps the
    stored id, and the other one gets an id of its own."""
    panel = _unmodelled_panel()
    spec = spec_with_sections(bank_section("a", "A", [panel]))

    saved = fetch_then_save(copy.deepcopy(spec), edit=edit)

    panels = [p for section in sections_of(saved) for p in section["panels"]]
    assert len(panels) == 2
    assert [p["__id__"] == "p1" for p in panels] == [True, False]
    assert [{**p, "__id__": "p1"} for p in panels] == [panel, panel]


def test_a_panel_moved_out_of_a_section_stored_without_an_id_keeps_what_the_sdk_does_not_model():
    """The rebuild gives such a section an id, so its panels cannot be found
    through the section's id."""
    panel = line_plot(
        "p1",
        "loss",
        unmodelled={"kept": True},
        layout={"x": 0, "y": 0, "w": 12, "h": 6},
    )
    source = bank_section("a", "A", [panel])
    del source["__id__"]
    spec = spec_with_sections(source, bank_section("b", "B", []))

    def move(workspace):
        moved = workspace.sections[0].panels.pop(0)
        workspace.sections[1].panels.append(moved)

    saved = fetch_then_save(copy.deepcopy(spec), edit=move)

    first, second = sections_of(saved)
    assert first["panels"] == []
    assert second["panels"] == [panel]


def test_a_run_set_edit_leaves_the_other_run_sets_as_loaded():
    others = [run_set(id="rs2", unmodelled={"kept": 1}), run_set(id="rs3")]
    spec = minimal_spec(runSets=[run_set(id="rs1")] + others)

    def edit(workspace):
        workspace.runset_settings.query = "loss"

    saved = fetch_then_save(copy.deepcopy(spec), edit=edit)

    run_sets = saved["section"]["runSets"]
    assert run_sets[0]["search"]["query"] == "loss"
    assert run_sets[1:] == others


def test_a_field_set_to_its_default_is_written_when_the_stored_spec_lacks_it():
    section = bank_section("a", "A")
    del section["isOpen"]
    spec = spec_with_sections(section)

    def edit(workspace):
        assert workspace.sections[0].is_open is False
        workspace.sections[0].is_open = False

    saved = fetch_then_save(copy.deepcopy(spec), edit=edit)

    assert sections_of(saved)[0]["isOpen"] is False
    diff = diff_specs(spec, saved)
    assert [format_path(p) for p in diff.added] == [
        ".section.panelBankConfig.sections[0].isOpen"
    ]
    assert not diff.dropped and not diff.changed


def test_a_setting_set_to_its_default_writes_the_whole_modern_block():
    """The app ignores the legacy block as soon as the modern one has a key,
    so the forced write carries the migrated legacy block with it."""
    legacy = {"xAxis": "_step", "smoothingType": "none", "xAxisFormat": "datetime"}
    spec = minimal_spec(settings=dict(legacy))

    def edit(workspace):
        workspace.settings.smoothing_weight = 0

    saved = fetch_then_save(copy.deepcopy(spec), edit=edit)

    assert saved["section"]["workspaceSettings"] == {
        "linePlot": {**legacy, "smoothingWeight": 0}
    }
    assert saved["section"]["settings"] == legacy


def test_assigning_a_whole_settings_object_writes_each_of_its_fields():
    section = bank_section("a", "A")
    spec = spec_with_sections(section)

    def edit(workspace):
        workspace.sections[0].layout_settings = ws.SectionLayoutSettings()

    saved = fetch_then_save(copy.deepcopy(spec), edit=edit)

    assert sections_of(saved)[0]["flowConfig"] == {
        "columnsPerPage": 3,
        "rowsPerPage": 2,
    }


# Identity


def test_a_panel_removed_and_put_back_is_sent_as_loaded():
    panel = line_plot("p1", "loss", unmodelled=True)
    spec = spec_with_sections(bank_section("a", "A", [panel]))

    def edit(workspace):
        removed = workspace.sections[0].panels.pop()
        workspace.sections[0].panels.append(removed)

    assert fetch_then_save(copy.deepcopy(spec), edit=edit) == spec


# Where an edit lands: every path the save changed is under the part edited


SECTIONS_PATH = ".section.panelBankConfig.sections"


def _edit_section_flag(workspace):
    if not workspace.sections:
        pytest.skip("the workspace has no sections")
    workspace.sections[0].is_open = not workspace.sections[0].is_open
    return [".section.panelBankConfig.sections[0]"]


def _edit_panel_title(workspace):
    """The first line plot: a panel type the SDK models and that has a
    title. (Assigning an attribute on an `UnknownPanel` empties it, a
    reports-side bug outside this test's scope.)"""
    for i, section in enumerate(workspace.sections):
        for j, panel in enumerate(section.panels):
            if isinstance(panel, wr.LinePlot):
                panel.title = "renamed"
                return [f".section.panelBankConfig.sections[{i}].panels[{j}]"]
    pytest.skip("no line plot to edit")


def _edit_run_set_query(workspace):
    workspace.runset_settings.query = "loss"
    return [".section.runSets[0].search"]


def _edit_workspace_setting(workspace):
    workspace.settings.smoothing_weight = 7
    return [".section.workspaceSettings"]


def _edit_run_set_filter(workspace):
    workspace.runset_settings.filters = "Config('batch_size') == 32"
    return [".section.runSets[0].filters"]


@pytest.mark.parametrize(
    "edit",
    [
        _edit_section_flag,
        _edit_panel_title,
        _edit_run_set_query,
        _edit_run_set_filter,
        _edit_workspace_setting,
    ],
    ids=[
        "section flag",
        "panel title",
        "run set query",
        "run set filter",
        "workspace setting",
    ],
)
@pytest.mark.parametrize("path", _all_specs())
def test_an_edit_changes_nothing_outside_its_own_part_of_the_spec(path, edit):
    """Every path the save changed is under the part the edit belongs to,
    and the save adds no write-contract error the loaded spec did not have."""
    spec = load_spec(path)
    under = []
    saved = fetch_then_save(copy.deepcopy(spec), edit=lambda w: under.extend(edit(w)))

    diff = diff_specs(spec, saved)
    changed = [format_path(p) for p in diff.dropped + diff.changed + diff.added]
    assert changed, "the edit changed nothing"
    if any(u.startswith(SECTIONS_PATH) for u in under):
        # An edit to the sections also marks an uninitialised panel bank ready.
        under.append(".section.panelBankConfig.state")
    outside = [p for p in changed if not any(p.startswith(u) for u in under)]
    assert outside == [], f"changed outside {under}: {outside}"
    assert len(write_errors(saved)) <= len(write_errors(spec))


def _canonical_filter(filters):
    """A filter string as the SDK writes and reads it back."""
    return expr.filters_v2_to_string(
        expr.filters_tree_to_v2(expr.expr_to_filters(filters))
    )


def _legacy_nodes(items):
    """The AND and OR nodes of the legacy tree among v2 `items`, at any
    depth. A v2 group is a `filters` list with no `op`."""
    found = []
    for item in items:
        if item.get("op") in ("AND", "OR"):
            found.append(item)
        found += _legacy_nodes(item.get("filters") or [])
    return found


def _replace_the_filter(workspace):
    workspace.runset_settings.filters = "Config('batch_size') == 32"


def _add_to_the_filter(workspace):
    loaded = workspace.runset_settings.filters
    try:
        expr.expr_to_filters(loaded)
    except SyntaxError:
        pytest.skip("the SDK cannot parse the filter it loaded")
    added = "Config('batch_size') == 32"
    workspace.runset_settings.filters = f"({loaded}) and {added}" if loaded else added


@pytest.mark.parametrize(
    "edit", [_replace_the_filter, _add_to_the_filter], ids=["replace", "add"]
)
@pytest.mark.parametrize("path", _all_specs())
def test_an_edited_filter_is_saved_whole_in_the_v2_format_and_reads_back(path, edit):
    """Whatever format the filter was stored in. A filter stored as the
    legacy tree is read as v2, so writing only what the edit changed onto it
    would leave a legacy root around v2 items, which the app reads as `or`
    (legacy-filters.json is such a spec)."""
    server = FakeViewServer(spec=load_spec(path))
    workspace = load_workspace(server)
    edit(workspace)
    edited = workspace.runset_settings.filters
    save_workspace(server, workspace)
    [saved] = server.saved_specs()

    filters = saved["section"]["runSets"][0]["filters"]
    assert filters["filterFormat"] == "filterV2"
    assert set(filters) == {"filterFormat", "filters"}
    assert not _legacy_nodes(filters["filters"])
    reloaded = load_workspace(FakeViewServer(spec=saved))
    assert reloaded.runset_settings.filters == _canonical_filter(edited)


# Tracking


def test_fields_set_are_recorded_and_cleared_by_a_save():
    server = FakeViewServer(spec=copy.deepcopy(APP_SPEC))
    workspace = load_workspace(server)
    assert _fields_set.fields_set(workspace.sections[0]) == set()

    workspace.sections[0].is_open = True
    workspace.settings.smoothing_weight = 2
    assert _fields_set.fields_set(workspace.sections[0]) == {"is_open"}
    assert _fields_set.fields_set(workspace.settings) == {"smoothing_weight"}

    save_workspace(server, workspace)
    assert _fields_set.fields_set(workspace.sections[0]) == set()
    assert _fields_set.fields_set(workspace.settings) == set()


def test_recording_fields_set_does_not_change_the_public_classes():
    """Equality, repr and the dataclass fields are as before: the record is
    kept beside the fields, not as one of them."""
    a, b = ws.Section(name="A"), ws.Section(name="A")
    a.is_open = False
    assert _fields_set.fields_set(a) == {"is_open"}
    assert a == b
    assert repr(a) == repr(b)
    assert "_fields_set" not in repr(a)
    assert "_fields_set" not in dataclasses.asdict(a)
    assert "_fields_set" not in {f.name for f in dataclasses.fields(ws.Section)}
    public = [
        f.name for f in dataclasses.fields(ws.Section) if not f.name.startswith("_")
    ]
    assert public == [
        "name",
        "panels",
        "is_open",
        "pinned",
        "layout_settings",
        "panel_settings",
    ]


def test_a_copied_object_keeps_its_fields_set():
    section = ws.Section(name="A")
    section.is_open = True

    assert _fields_set.fields_set(copy.deepcopy(section)) == {"is_open"}


def test_panel_classes_are_unchanged():
    """Panels are matched by their id and compared, so the reports classes
    are not registered and record nothing."""
    panel = wr.LinePlot(title="loss")
    panel.title = "accuracy"

    assert wr.LinePlot not in _fields_set._TABLES
    assert _fields_set.fields_set(panel) == set()


# Replacing objects and copying the workspace


def test_replacing_the_run_set_object_edits_the_loaded_run_set():
    """The SDK models the first run set only, so a new `RunsetSettings` is an
    edit to it, not new content: what the SDK does not model stays."""
    spec = minimal_spec(
        runSets=[run_set(runFeed={"pageSize": 50, "metricValences": {}}, unmodelled=1)]
    )

    def edit(workspace):
        workspace.runset_settings = ws.RunsetSettings(query="abc")

    saved = fetch_then_save(copy.deepcopy(spec), edit=edit)

    [saved_run_set] = saved["section"]["runSets"]
    assert saved_run_set["search"]["query"] == "abc"
    assert saved_run_set["runFeed"]["pageSize"] == 50
    assert saved_run_set["runFeed"]["metricValences"] == {}
    assert saved_run_set["unmodelled"] == 1


def test_a_deep_copied_workspace_saves_like_the_original():
    """The copy saves as the original would: unedited, it sends the spec as
    loaded."""
    spec = load_spec(SPEC_FIXTURES_DIR / "unmodeled-fields.json")
    server = FakeViewServer(spec=copy.deepcopy(spec))
    workspace = copy.deepcopy(load_workspace(server))

    save_workspace(server, workspace)
    [saved] = server.saved_specs()

    assert saved == spec


def test_a_deep_copied_workspace_keeps_a_rearranged_section_list_rearranged():
    spec = spec_with_sections(
        bank_section("hp", "Hidden Panels"), bank_section("a", "A")
    )
    server = FakeViewServer(spec=copy.deepcopy(spec))
    workspace = load_workspace(server)
    workspace.sections.append(ws.Section(name="Added"))
    workspace = copy.deepcopy(workspace)
    save_workspace(server, workspace)
    [saved] = server.saved_specs()

    assert [s["name"] for s in sections_of(saved)] == ["A", "Added", "Hidden Panels"]


def test_assigning_an_object_back_to_itself_is_not_an_edit():
    """`section.layout_settings = section.layout_settings` changes nothing;
    assigning a scalar it already holds still writes it (set to default)."""

    def edit(workspace):
        for section in workspace.sections:
            section.layout_settings = section.layout_settings
            section.panel_settings = section.panel_settings
        workspace.settings = workspace.settings
        workspace.runset_settings = workspace.runset_settings

    assert fetch_then_save(copy.deepcopy(APP_SPEC), edit=edit) == APP_SPEC


# Settings the SDK cannot read


# Copies, section order, and stored values the SDK does not know


def test_a_copied_panel_is_new_content_with_its_own_id():
    spec = spec_with_sections(bank_section("a", "A", [line_plot("p1", "loss")]))

    def edit(workspace):
        panel = workspace.sections[0].panels[0]
        workspace.sections[0].panels.append(copy.deepcopy(panel))
        workspace.sections[0].panels.append(panel)

    saved = fetch_then_save(copy.deepcopy(spec), edit=edit)

    ids = [p["__id__"] for p in sections_of(saved)[0]["panels"]]
    assert ids[0] == "p1"
    assert len(set(ids)) == 3


def test_a_copied_section_keeps_its_content_under_a_fresh_id():
    section = bank_section("a", "A", [line_plot("p1", "loss")], unmodelled=1)
    spec = spec_with_sections(section)

    def edit(workspace):
        workspace.sections.append(copy.deepcopy(workspace.sections[0]))

    saved = fetch_then_save(copy.deepcopy(spec), edit=edit)

    original, duplicate = sections_of(saved)
    assert original == section
    assert duplicate["__id__"] != "a"
    assert duplicate["unmodelled"] == 1
    assert duplicate["panels"][0]["__id__"] != "p1"


def test_an_edit_elsewhere_does_not_move_hidden_panels():
    """A section list left as loaded keeps the stored order, even with
    Hidden Panels first; only a change to the list puts it last."""
    spec = spec_with_sections(
        bank_section("hp", "Hidden Panels"), bank_section("a", "A")
    )
    server = FakeViewServer(spec=copy.deepcopy(spec))
    workspace = load_workspace(server)
    workspace.sections[1].is_open = True
    save_workspace(server, workspace)
    workspace.sections.append(ws.Section(name="Added"))
    save_workspace(server, workspace)

    edited, added = server.saved_specs()
    assert [s["name"] for s in sections_of(edited)] == ["Hidden Panels", "A"]
    assert [s["name"] for s in sections_of(added)] == ["A", "Added", "Hidden Panels"]


def test_an_unknown_point_visualization_method_warns_and_shows_the_default(monkeypatch):
    warnings = capture_termwarns(monkeypatch)
    spec = minimal_spec(settings={"pointVisualizationMethod": "something-new"})
    server = FakeViewServer(spec=copy.deepcopy(spec))
    workspace = load_workspace(server)

    assert workspace.settings.point_visualization_method == "bucketing"
    assert any("pointVisualizationMethod" in w for w in warnings)
    save_workspace(server, workspace)
    [saved] = server.saved_specs()
    assert saved == spec


def test_a_section_block_holding_only_ref_is_filled_from_the_legacy_block():
    """As for the workspace: the app reads `sectionSettings` as soon as it
    has a key other than `ref`, so an edit writes the whole migrated block
    and keeps the `ref`."""
    legacy = {"xAxis": "_step", "smoothingWeight": 2}
    ref = {"type": "panelSettings", "viewID": "v", "id": "r"}
    spec = spec_with_sections(
        bank_section(
            "a", "A", localPanelSettings=dict(legacy), sectionSettings={"ref": ref}
        )
    )

    def edit(workspace):
        workspace.sections[0].panel_settings.smoothing_weight = 7

    saved = fetch_then_save(copy.deepcopy(spec), edit=edit)

    assert sections_of(saved)[0]["sectionSettings"] == {
        "ref": ref,
        "linePlot": {**legacy, "smoothingWeight": 7},
    }


def test_a_section_block_holding_only_ref_shows_the_legacy_settings():
    """The app migrates the legacy block into a `sectionSettings` that holds
    only `ref`, so those are the settings the section shows."""
    ref = {"type": "panelSettings", "viewID": "v", "id": "r"}
    spec = spec_with_sections(
        bank_section(
            "a",
            "A",
            localPanelSettings={"xAxis": "_step", "smoothingWeight": 2},
            sectionSettings={"ref": ref},
        )
    )

    workspace = load_workspace(FakeViewServer(spec=copy.deepcopy(spec)))

    assert workspace.sections[0].panel_settings.smoothing_weight == 2


def test_a_default_that_is_the_absence_of_a_key_writes_no_key():
    """`remove_legends_from_panels=False` and `tooltip_color_run_names=True`
    are stored as the key being absent, so assigning them where the stored
    spec has no key sends the spec as loaded."""
    spec = minimal_spec()

    def edit(workspace):
        workspace.settings.remove_legends_from_panels = False
        workspace.settings.tooltip_color_run_names = True

    saved = fetch_then_save(copy.deepcopy(spec), edit=edit)

    assert saved == spec


def test_a_copy_keeps_its_id_on_the_next_save():
    spec = spec_with_sections(bank_section("a", "A", [line_plot("p1", "loss")]))
    server = FakeViewServer(spec=copy.deepcopy(spec))
    workspace = load_workspace(server)
    workspace.sections.append(copy.deepcopy(workspace.sections[0]))

    save_workspace(server, workspace)
    save_workspace(server, workspace)

    first, second = server.saved_specs()
    assert second == first


def test_the_section_order_a_save_wrote_is_kept_by_the_next_save():
    spec = spec_with_sections(
        bank_section("hp", "Hidden Panels"), bank_section("a", "A")
    )
    server = FakeViewServer(spec=copy.deepcopy(spec))
    workspace = load_workspace(server)
    workspace.sections.append(ws.Section(name="Added"))
    save_workspace(server, workspace)
    workspace.sections[1].is_open = True
    save_workspace(server, workspace)

    added, edited = server.saved_specs()
    assert [s["name"] for s in sections_of(added)] == ["A", "Added", "Hidden Panels"]
    assert [s["name"] for s in sections_of(edited)] == ["A", "Added", "Hidden Panels"]
