"""Saves of stored specs in shapes the app rarely writes, and of values the
JSON a save sends cannot hold."""

import copy
import json

import pytest

import wandb_workspaces.reports.v2 as wr
import wandb_workspaces.workspaces as ws
from tests.fake_view_server import (
    FakeViewServer,
    capture_termwarns,
    fetch_then_save,
    load_workspace,
    save_workspace,
)
from tests.spec_harness import (
    line_plot,
    minimal_spec,
    sections_of,
    spec_with_sections,
)


def section(name, panels, **extra):
    return {"name": name, "isOpen": True, "panels": panels, **extra}


def retitle_first_panel(workspace):
    workspace.sections[0].panels[0].title = "Edited"


def sent_payload(spec, edit=None):
    server = FakeViewServer(spec=spec)
    workspace = load_workspace(server)
    if edit is not None:
        edit(workspace)
    save_workspace(server, workspace)
    [(_, variables)] = server.upserts()
    return variables["spec"]


def test_stored_invalid_run_color_is_not_sent_back():
    spec = minimal_spec(customRunColors={"r1": "#zzz", "r2": "#112233"})

    saved = fetch_then_save(spec)

    assert saved["section"]["customRunColors"] == {"r2": "#112233"}


def test_removing_a_run_with_an_invalid_stored_color_removes_it():
    spec = minimal_spec(customRunColors={"r1": "#zzz", "r2": "#112233"})

    saved = fetch_then_save(
        spec, lambda workspace: workspace.runset_settings.run_settings.pop("r1")
    )

    assert saved["section"]["customRunColors"] == {"r2": "#112233"}


def test_invalid_run_color_set_on_a_loaded_workspace_is_not_sent(monkeypatch):
    warnings = capture_termwarns(monkeypatch)
    spec = minimal_spec(customRunColors={"r2": "#112233"})

    def edit(workspace):
        workspace.runset_settings.run_settings["r1"] = ws.RunSettings(color="#zzz")

    saved = fetch_then_save(spec, edit)

    assert saved["section"]["customRunColors"] == {"r2": "#112233"}
    assert warnings == ["Omitting run color for 'r1'; '#zzz' is not a color."]


def test_stored_group_color_the_sdk_cannot_read_is_sent_back():
    key = "run-color-group:not-a-key-the-sdk-can-read"
    spec = minimal_spec(customRunColors={key: "#zzz"})

    saved = fetch_then_save(spec)

    assert saved == spec


def spec_with_group_colors(colors):
    """A stored spec grouped by `lr`, with a color for each group value."""
    server = FakeViewServer()
    save_workspace(
        server,
        ws.Workspace(
            entity="ent",
            project="proj",
            runset_settings=ws.RunsetSettings(
                groupby=[ws.Config("lr")],
                group_colors={value: "#000000" for value in colors},
            ),
        ),
    )
    [spec] = server.saved_specs()
    stored = spec["section"]["customRunColors"]
    for key, color in zip(list(stored), colors.values()):
        stored[key] = color
    return spec


def test_stored_invalid_group_color_is_not_sent_back(monkeypatch):
    warnings = capture_termwarns(monkeypatch)
    spec = spec_with_group_colors({"0.1": "#112233", "0.2": "#zzz"})

    saved = fetch_then_save(spec)

    assert list(saved["section"]["customRunColors"].values()) == ["#112233"]
    assert warnings == ["Omitting group color for path '0.2'; '#zzz' is not a color."]


def test_removing_a_group_with_an_invalid_stored_color_removes_it(monkeypatch):
    warnings = capture_termwarns(monkeypatch)
    spec = spec_with_group_colors({"0.1": "#112233", "0.2": "#zzz"})

    saved = fetch_then_save(
        spec, lambda workspace: workspace.runset_settings.group_colors.pop("0.2")
    )

    assert list(saved["section"]["customRunColors"].values()) == ["#112233"]
    assert warnings == []


def test_stored_empty_run_color_is_sent_back():
    spec = minimal_spec(customRunColors={"r1": "", "r2": "#112233"})

    saved = fetch_then_save(spec)

    assert saved == spec


def test_stored_run_color_entry_that_is_not_a_string_is_sent_back():
    ref = {"type": "run-colors", "viewID": "abc", "id": "def"}
    spec = minimal_spec(customRunColors={"ref": ref, "r2": "#112233"})

    saved = fetch_then_save(spec)

    assert saved == spec


def test_spec_with_no_sections_list_saves():
    spec = minimal_spec()
    del spec["section"]["panelBankConfig"]["sections"]

    saved = fetch_then_save(spec)

    assert saved == spec


def test_spec_with_no_run_sets_key_saves():
    spec = minimal_spec()
    del spec["section"]["runSets"]

    def edit_the_query(workspace):
        workspace.runset_settings.query = "abc"

    assert fetch_then_save(copy.deepcopy(spec)) == spec
    saved = fetch_then_save(spec, edit_the_query)

    [run_set] = saved["section"]["runSets"]
    assert run_set["search"]["query"] == "abc"


def test_section_subclass_appended_to_a_loaded_workspace_saves():
    class MySection(ws.Section):
        pass

    spec = spec_with_sections(section("A", [line_plot("p1")], __id__="s1"))

    saved = fetch_then_save(
        spec,
        lambda workspace: workspace.sections.append(
            MySection(name="Mine", panels=[wr.LinePlot(y=["x"])])
        ),
    )

    assert [s["name"] for s in sections_of(saved)] == ["A", "Mine"]


def test_unedited_save_leaves_panels_without_ids_in_an_auto_section_alone():
    panels = [line_plot(metric=f"m{i}") for i in range(3)]
    spec = spec_with_sections(
        section("Auto", panels, __id__="s1", isPanelsAuto=True),
    )

    saved = fetch_then_save(spec)

    assert saved == spec


def test_unedited_save_leaves_same_named_sections_without_ids_alone():
    spec = spec_with_sections(
        section("Same", [line_plot("a")], isPanelsAuto=True),
        section("Same", [line_plot("b")], isPanelsAuto=True),
    )

    saved = fetch_then_save(spec)

    assert saved == spec


@pytest.mark.parametrize(
    "section_flags, bank",
    [
        pytest.param({"isPanelsAuto": True}, {}, id="section stored auto"),
        pytest.param({}, {}, id="section with no flag"),
        pytest.param({"isPanelsAuto": False}, {}, id="section stored not auto"),
        pytest.param(
            {"isPanelsAuto": False},
            {"panelConfigOverrides": {"loss": {"config": {"smoothingWeight": 0.5}}}},
            id="section with a config override",
        ),
    ],
)
def test_edited_panel_stored_auto_is_marked_custom(section_flags, bank):
    """The app drops `isAuto: true` panels from any section it treats as
    auto when it next saves, so an edited one must not stay auto."""
    spec = spec_with_sections(
        section(
            "S",
            [
                line_plot("p1", isAuto=True),
                line_plot("p2", metric="acc", isAuto=True),
            ],
            __id__="s1",
            **section_flags,
        ),
        bank=bank,
    )

    server = FakeViewServer(spec=spec)
    workspace = load_workspace(server)
    retitle_first_panel(workspace)
    save_workspace(server, workspace)
    save_workspace(server, workspace)
    saved, saved_again = server.saved_specs()

    edited, untouched = sections_of(saved)[0]["panels"]
    assert edited["config"]["chartTitle"] == "Edited"
    assert edited["isAuto"] is False
    assert untouched == line_plot("p2", metric="acc", isAuto=True)
    assert saved_again == saved


@pytest.mark.parametrize(
    "bank",
    [
        pytest.param(
            {"panelConfigOverrides": {"loss": {"config": {"smoothingWeight": 0.5}}}},
            id="config override",
        ),
        pytest.param(
            {"panelPlacementOverrides": {"loss": {"sectionId": "s1", "orderKey": "a"}}},
            id="placement override",
        ),
    ],
)
def test_edited_and_new_panels_are_marked_custom_in_a_section_with_overrides(bank):
    spec = spec_with_sections(
        section(
            "S",
            [line_plot("p1"), line_plot("p2", metric="acc")],
            __id__="s1",
            isPanelsAuto=False,
        ),
        bank=bank,
    )

    def edit(workspace):
        retitle_first_panel(workspace)
        workspace.sections[0].panels.append(wr.LinePlot(y=["new"]))

    saved = fetch_then_save(spec, edit)

    edited, untouched, added = sections_of(saved)[0]["panels"]
    assert edited["isAuto"] is False
    assert "isAuto" not in untouched
    assert added["isAuto"] is False


def test_edited_panel_without_a_flag_keeps_none_in_a_plain_section():
    spec = spec_with_sections(
        section("S", [line_plot("p1")], __id__="s1", isPanelsAuto=False)
    )

    saved = fetch_then_save(spec, retitle_first_panel)

    assert "isAuto" not in sections_of(saved)[0]["panels"][0]


def test_infinity_and_nan_are_sent_as_null():
    spec = spec_with_sections(section("S", [line_plot("p1")], __id__="s1"))

    def edit(workspace):
        workspace.sections[0].panels.append(
            wr.LinePlot(y=["x"], range_x=(0, float("inf")))
        )

    payload = sent_payload(spec, edit)

    def reject(constant):
        raise AssertionError(f"{constant} is not JSON")

    sent = json.loads(payload, parse_constant=reject)
    assert sections_of(sent)[0]["panels"][1]["config"]["xAxisMax"] is None


def test_payload_is_compact_utf8():
    spec = spec_with_sections(section("Résumé ✓", [line_plot("p1")], __id__="s1"))

    payload = sent_payload(spec, retitle_first_panel)

    assert "Résumé ✓" in payload
    assert payload == json.dumps(
        json.loads(payload), separators=(",", ":"), ensure_ascii=False
    )


def test_uninitialised_panel_bank_is_marked_ready_when_a_section_is_added():
    spec = spec_with_sections(
        section("Hidden Panels", [], __id__="h1"), bank={"state": 0}
    )

    def add_section(workspace):
        workspace.sections = [
            ws.Section(name="Zeta", panels=[wr.LinePlot(y=["loss"])]),
            *workspace.sections,
        ]

    saved = fetch_then_save(spec, add_section)

    assert saved["section"]["panelBankConfig"]["state"] == 1
    assert [s["name"] for s in sections_of(saved)] == ["Zeta", "Hidden Panels"]


def test_uninitialised_panel_bank_stays_uninitialised_when_sections_are_unchanged():
    spec = spec_with_sections(
        section("Hidden Panels", [], __id__="h1"), bank={"state": 0}
    )

    def rename(workspace):
        workspace.name = "Renamed"

    assert fetch_then_save(spec) == spec
    assert fetch_then_save(spec, rename)["section"]["panelBankConfig"]["state"] == 0
