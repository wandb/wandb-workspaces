"""The contract checks report one error per offending value, at its path."""

import copy

import pytest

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
    assert message == "required by the schema, but missing"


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


# The reason given for each kind of rule the schema has

LINE_PLOT = {
    "__id__": "lp1",
    "viewType": "Run History Line Plot",
    "config": {"metrics": ["loss"]},
}


def _with_line_plot(**config):
    """The fixture spec with a second panel: a line plot with `config`."""
    spec = copy.deepcopy(UNMODELED_SPEC)
    panel = copy.deepcopy(LINE_PLOT)
    panel["config"].update(config)
    spec["section"]["panelBankConfig"]["sections"][0]["panels"].append(panel)
    return spec


def _section(spec):
    return spec["section"]["panelBankConfig"]["sections"][0]


def _run_set(spec):
    return spec["section"]["runSets"][0]


def test_a_line_plot_the_schema_accepts_has_no_errors():
    assert _contract.write_errors(_with_line_plot()) == []


@pytest.mark.parametrize(
    "config, where, reason",
    [
        pytest.param(
            {"stray": 1},
            ("config", "stray"),
            "not in the schema",
            id="a key the schema does not have",
        ),
        pytest.param(
            {"metrics": "loss"},
            ("config", "metrics"),
            'the schema expects a list; got the string "loss"',
            id="a string where a list belongs",
        ),
        pytest.param(
            {"metrics": [1]},
            ("config", "metrics", 0),
            "the schema expects a string; got the number 1",
            id="a wrong item in a list that may also be null",
        ),
        pytest.param(
            {"smoothingWeight": "0.5"},
            ("config", "smoothingWeight"),
            'the schema expects a number or null; got the string "0.5"',
            id="a string where a number or null belongs",
        ),
        pytest.param(
            {"smoothingWeight": True},
            ("config", "smoothingWeight"),
            "the schema expects a number or null; got the boolean true",
            id="a boolean where a number belongs",
        ),
        pytest.param(
            {"fontSize": "huge"},
            ("config", "fontSize"),
            '"huge" is not a value the schema allows '
            '("auto", "large", "medium", "small", and 1 more)',
            id="a value outside a list of allowed values",
        ),
        pytest.param(
            {"chartTitle": {"a": list(range(40))}},
            ("config", "chartTitle"),
            "the schema expects a string or null; got the object "
            '{"a": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, ...',
            id="a long value is cut short",
        ),
    ],
)
def test_the_reason_for_a_value_in_a_panel(config, where, reason):
    panel = ("section", "panelBankConfig", "sections", 0, "panels", 1)

    assert _contract.write_errors(_with_line_plot(**config)) == [
        (panel + where, reason)
    ]


def test_the_reason_for_null_where_an_object_belongs():
    spec = copy.deepcopy(UNMODELED_SPEC)
    _section(spec)["panels"][0]["config"] = None

    [(_, reason)] = _contract.write_errors(spec)

    assert reason == "the schema expects an object; got null"


def test_the_reason_for_a_panel_type_the_schema_does_not_know():
    spec = copy.deepcopy(UNMODELED_SPEC)
    _section(spec)["panels"][0]["viewType"] = "Hologram"

    [(path, reason)] = _contract.write_errors(spec)

    assert path[-1] == "viewType"
    assert reason.startswith('"Hologram" is not a value the schema allows (')
    assert reason.endswith(" more)")
    assert len(reason) < 140


def test_the_reason_for_a_value_that_must_be_one_constant():
    import jsonschema

    [error] = jsonschema.Draft7Validator({"const": "grid"}).iter_errors("flow")

    assert _contract._reason(error) == (
        '"flow" is not "grid", the only value the schema allows'
    )


# The errors as lines for a person to read


def test_errors_are_grouped_under_the_part_of_the_workspace_they_are_in():
    spec = _with_line_plot(fontSize="huge")
    spec["vizExpanded"] = False
    _run_set(spec)["stray"] = 1
    _run_set(spec)["grouping"] = "config:lr"
    _section(spec)["isOpen"] = "yes"
    _section(spec)["panels"][0]["config"]["stray"] = 1
    spec["section"]["workspaceSettings"]["stray"] = 2

    assert _contract.describe(spec, _contract.write_errors(spec)).splitlines() == [
        'Section "Charts":',
        '  isOpen: the schema expects a boolean; got the string "yes"',
        'Section "Charts", panel 1 (Media Browser):',
        "  config.stray: not in the schema",
        'Section "Charts", panel 2 (Run History Line Plot):',
        '  config.fontSize: "huge" is not a value the schema allows '
        '("auto", "large", "medium", "small", and 1 more)',
        "Run set 1:",
        '  grouping: the schema expects a list; got the string "config:lr"',
        "  stray: not in the schema",
        "Workspace settings:",
        "  stray: not in the schema",
        "Workspace:",
        "  vizExpanded: not in the schema",
    ]


def test_a_section_without_a_name_is_described_by_its_position():
    spec = copy.deepcopy(UNMODELED_SPEC)
    del _section(spec)["name"]

    assert _contract.describe(spec, _contract.write_errors(spec)).splitlines() == [
        "Section 1:",
        "  name: required by the schema, but missing",
    ]


def test_errors_past_the_limit_are_counted_not_listed():
    spec = copy.deepcopy(UNMODELED_SPEC)
    for i in range(7):
        _run_set(spec)[f"stray{i}"] = i

    lines = _contract.describe(spec, _contract.write_errors(spec), limit=3).splitlines()

    assert lines == [
        "Run set 1:",
        "  stray0: not in the schema",
        "  stray1: not in the schema",
        "  stray2: not in the schema",
        "and 4 more",
    ]


def test_a_section_is_listed_before_its_panels_and_positions_in_number_order():
    spec = copy.deepcopy(UNMODELED_SPEC)
    section = _section(spec)
    section["stray"] = 1
    section["panels"] += [copy.deepcopy(LINE_PLOT) for _ in range(10)]
    section["panels"][1]["config"]["stray"] = 1
    section["panels"][10]["config"]["stray"] = 1

    assert _contract.describe(spec, _contract.write_errors(spec)).splitlines() == [
        'Section "Charts":',
        "  stray: not in the schema",
        'Section "Charts", panel 2 (Run History Line Plot):',
        "  config.stray: not in the schema",
        'Section "Charts", panel 11 (Run History Line Plot):',
        "  config.stray: not in the schema",
    ]


def test_line_plot_settings_are_an_open_record_the_contract_does_not_check():
    """The write contract declares `linePlot` inside a settings block as an
    open record, so nothing inside it is reported, whatever it holds."""
    spec = copy.deepcopy(UNMODELED_SPEC)
    spec["section"]["workspaceSettings"]["linePlot"].update(
        stray=1, showLegend="no", smoothingWeight="heavy"
    )

    assert _contract.write_errors(spec) == []
