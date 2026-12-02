"""The contract checks report one error per offending value, at its path."""

import copy

from wandb_workspaces.workspaces import _contract

from .spec_harness import SPEC_FIXTURES_DIR, load_spec, minimal_spec

APP_SPEC = load_spec(SPEC_FIXTURES_DIR / "app-panel-sandbox.json")
UNMODELED_SPEC = load_spec(SPEC_FIXTURES_DIR / "unmodeled-fields.json")


def test_a_spec_the_app_saved_passes_both_contracts():
    assert _contract.read_errors(APP_SPEC) == []
    assert _contract.write_errors(APP_SPEC) == []


def test_a_key_outside_the_write_contract_is_reported_at_the_key():
    spec = copy.deepcopy(APP_SPEC)
    spec["vizExpanded"] = False
    spec["section"]["runSets"][0]["stray"] = 1

    paths = [path for path, _ in _contract.write_errors(spec)]

    assert paths == [("section", "runSets", 0, "stray"), ("vizExpanded",)]


def test_a_missing_required_key_is_reported_at_the_key():
    spec = minimal_spec()
    del spec["section"]["runSets"][0]["selections"]

    [(path, message)] = _contract.read_errors(spec)

    assert path == ("section", "runSets", 0, "selections")
    assert "required" in message


def test_an_error_inside_a_panel_is_reported_at_its_own_path():
    """The schema picks a panel's shape by its `viewType`; the error lands
    at the offending key, not at the panel."""
    spec = copy.deepcopy(UNMODELED_SPEC)
    panel = spec["section"]["panelBankConfig"]["sections"][0]["panels"][0]
    panel["layout"] = {"x": "left", "y": 0, "w": 8, "h": 6}

    [(path, _)] = _contract.write_errors(spec)

    assert path == (
        "section",
        "panelBankConfig",
        "sections",
        0,
        "panels",
        0,
        "layout",
        "x",
    )


def test_a_value_failing_every_member_of_a_union_is_reported_once():
    """`filters` is a union of the legacy and v2 filter shapes. A legacy
    filter with a frontend `ref` fails both; the error lands on the member
    that came closest, at the one key it rejects."""
    spec = minimal_spec()
    spec["section"]["runSets"][0]["filters"]["ref"] = {"type": "filters", "id": "x"}

    [(path, _)] = _contract.write_errors(spec)

    assert path == ("section", "runSets", 0, "filters", "ref")
