import re
import sys
import warnings
from typing import Any, Dict, Generic, Type, TypeVar
from unittest.mock import Mock

import pytest
from polyfactory.factories import DataclassFactory
from polyfactory.pytest_plugin import register_fixture

import wandb_workspaces.reports.v2 as wr
import wandb_workspaces.reports.v1 as wr_v1
from wandb_workspaces.expr import expr_to_filters, Filters, Key

T = TypeVar("T")


class CustomDataclassFactory(Generic[T], DataclassFactory[T]):
    __is_base_factory__ = True
    # __random_seed__ = 123

    @classmethod
    def get_provider_map(cls) -> Dict[Type, Any]:
        providers_map = super().get_provider_map()

        return {
            "TextLikeField": lambda: "",  # type: ignore
            "BlockTypes": lambda: wr.H1(),  # type: ignore
            "PanelTypes": lambda: wr.LinePlot(),  # type: ignore
            "AnyUrl": lambda: "https://link.com",  # type: ignore
            **providers_map,
        }


class GradientPointFactory(CustomDataclassFactory[wr.GradientPoint]):
    __model__ = wr.GradientPoint

    @classmethod
    def color(cls):
        return "#FFFFFF"


class ParallelCoordinatesPlotColumnFactory(
    CustomDataclassFactory[wr.ParallelCoordinatesPlotColumn]
):
    __model__ = wr.ParallelCoordinatesPlotColumn

    @classmethod
    def metric(cls):
        return wr.Config("test")


@register_fixture
class H1Factory(CustomDataclassFactory[wr.H1]):
    __model__ = wr.H1

    @classmethod
    def collapsed_blocks(cls):
        return None


@register_fixture
class H2Factory(CustomDataclassFactory[wr.H2]):
    __model__ = wr.H2

    @classmethod
    def collapsed_blocks(cls):
        return None


@register_fixture
class H3Factory(CustomDataclassFactory[wr.H3]):
    __model__ = wr.H3

    @classmethod
    def collapsed_blocks(cls):
        return None


@register_fixture
class BlockQuoteFactory(CustomDataclassFactory[wr.BlockQuote]):
    __model__ = wr.BlockQuote


@register_fixture
class CalloutBlockFactory(CustomDataclassFactory[wr.CalloutBlock]):
    __model__ = wr.CalloutBlock


@register_fixture
class CheckedListFactory(CustomDataclassFactory[wr.CheckedList]):
    __model__ = wr.CheckedList


@register_fixture
class CodeBlockFactory(CustomDataclassFactory[wr.CodeBlock]):
    __model__ = wr.CodeBlock


@register_fixture
class GalleryFactory(CustomDataclassFactory[wr.Gallery]):
    __model__ = wr.Gallery


@register_fixture
class HorizontalRuleFactory(CustomDataclassFactory[wr.HorizontalRule]):
    __model__ = wr.HorizontalRule


@register_fixture
class ImageFactory(CustomDataclassFactory[wr.Image]):
    __model__ = wr.Image


@register_fixture
class LatexBlockFactory(CustomDataclassFactory[wr.LatexBlock]):
    __model__ = wr.LatexBlock


@register_fixture
class MarkdownBlockFactory(CustomDataclassFactory[wr.MarkdownBlock]):
    __model__ = wr.MarkdownBlock


@register_fixture
class OrderedListFactory(CustomDataclassFactory[wr.OrderedList]):
    __model__ = wr.OrderedList


@register_fixture
class PFactory(CustomDataclassFactory[wr.P]):
    __model__ = wr.P


@register_fixture
class PanelGridFactory(CustomDataclassFactory[wr.PanelGrid]):
    __model__ = wr.PanelGrid

    @classmethod
    def panels(cls):
        return [wr.LinePlot()]

    @classmethod
    def runsets(cls):
        return [
            wr.Runset(filters="a >= 1"),
            wr.Runset(filters="b == 1 and c == 2"),
        ]


@register_fixture
class TableOfContentsFactory(CustomDataclassFactory[wr.TableOfContents]):
    __model__ = wr.TableOfContents


@register_fixture
class UnorderedListFactory(CustomDataclassFactory[wr.UnorderedList]):
    __model__ = wr.UnorderedList


@register_fixture
class VideoFactory(CustomDataclassFactory[wr.Video]):
    __model__ = wr.Video


@register_fixture
class BarPlotFactory(CustomDataclassFactory[wr.BarPlot]):
    __model__ = wr.BarPlot


@register_fixture
class CodeComparerFactory(CustomDataclassFactory[wr.CodeComparer]):
    __model__ = wr.CodeComparer


@register_fixture
class CustomChartFactory(CustomDataclassFactory[wr.CustomChart]):
    __model__ = wr.CustomChart

    @classmethod
    def query(cls):
        return {"history": {"keys": ["x", "y"], "id": None, "name": None}}

    @classmethod
    def chart_fields(cls):
        return {"x": "x", "y": "y"}

    @classmethod
    def chart_strings(cls):
        return {"x": "x-axis", "y": "y-axis"}


@register_fixture
class LinePlotFactory(CustomDataclassFactory[wr.LinePlot]):
    __model__ = wr.LinePlot


@register_fixture
class MarkdownPanelFactory(CustomDataclassFactory[wr.MarkdownPanel]):
    __model__ = wr.MarkdownPanel


@register_fixture
class MediaBrowserFactory(CustomDataclassFactory[wr.MediaBrowser]):
    __model__ = wr.MediaBrowser

    @classmethod
    def gallery_axis(cls):
        # Don't generate gallery_axis to avoid conflict with grid axes
        return None

    @classmethod
    def grid_x_axis(cls):
        # Don't generate grid axes to avoid conflict with gallery_axis
        return None

    @classmethod
    def grid_y_axis(cls):
        # Don't generate grid axes to avoid conflict with gallery_axis
        return None


@register_fixture
class ParallelCoordinatesPlotFactory(
    CustomDataclassFactory[wr.ParallelCoordinatesPlot]
):
    __model__ = wr.ParallelCoordinatesPlot

    @classmethod
    def gradient(cls):
        return [GradientPointFactory.build()]

    @classmethod
    def columns(cls):
        return [ParallelCoordinatesPlotColumnFactory.build()]


@register_fixture
class ParameterImportancePlotFactory(
    CustomDataclassFactory[wr.ParameterImportancePlot]
):
    __model__ = wr.ParameterImportancePlot


@register_fixture
class RunComparerFactory(CustomDataclassFactory[wr.RunComparer]):
    __model__ = wr.RunComparer


@register_fixture
class ScalarChartFactory(CustomDataclassFactory[wr.ScalarChart]):
    __model__ = wr.ScalarChart


@register_fixture
class ScatterPlotFactory(CustomDataclassFactory[wr.ScatterPlot]):
    __model__ = wr.ScatterPlot

    @classmethod
    def gradient(cls):
        gradient_point = GradientPointFactory.build()
        return [gradient_point]


block_factory_names = [
    "h1_factory",
    "h2_factory",
    "h3_factory",
    "block_quote_factory",
    "callout_block_factory",
    "checked_list_factory",
    "code_block_factory",
    "gallery_factory",
    "horizontal_rule_factory",
    "image_factory",
    "latex_block_factory",
    "markdown_block_factory",
    "ordered_list_factory",
    "p_factory",
    "panel_grid_factory",
    "table_of_contents_factory",
    "unordered_list_factory",
    "video_factory",
]

panel_factory_names = [
    "bar_plot_factory",
    "code_comparer_factory",
    "custom_chart_factory",
    "line_plot_factory",
    "markdown_panel_factory",
    "media_browser_factory",
    "parallel_coordinates_plot_factory",
    "parameter_importance_plot_factory",
    "run_comparer_factory",
    "scalar_chart_factory",
    "scatter_plot_factory",
]

factory_names = block_factory_names + panel_factory_names


@pytest.mark.skipif(
    sys.version_info < (3, 8), reason="polyfactory requires py38 or higher"
)
@pytest.mark.parametrize("factory_name", factory_names)
def test_idempotency(request, factory_name) -> None:
    factory = request.getfixturevalue(factory_name)
    instance = factory.build()

    cls = factory.__model__
    assert isinstance(instance, cls)

    model = instance._to_model()
    model2 = cls._from_model(model)._to_model()

    assert model.dict() == model2.dict()

    # Panels must preserve their id through the round-trip
    if factory_name in panel_factory_names:
        assert (
            model.id
        ), f"{cls.__name__}: panel id should not be empty after _to_model()"


def test_fix_panel_collisions():
    p1 = wr.interface.Panel(layout=wr.Layout(0, 0, 8, 6))
    p2 = wr.interface.Panel(layout=wr.Layout(1, 1, 8, 6))
    p3 = wr.interface.Panel(layout=wr.Layout(2, 1, 8, 6))

    panels = [p1, p2, p3]
    panels = wr.interface._resolve_collisions(panels)

    for p1 in panels:
        for p2 in panels[1:]:
            assert not wr.interface._collides(p1, p2)


def test_layout_config():
    DEFAULT_LAYOUT = {
        "x": wr.Layout.x,
        "y": wr.Layout.y,
        "w": wr.Layout.w,
        "h": wr.Layout.h,
    }
    CUSTOM_USER_DEFINED_LAYOUT = {"x": 0, "y": 0, "w": 24, "h": 24}

    p0 = wr.WeavePanelSummaryTable(table_name="test")
    p1 = wr.WeavePanelSummaryTable(table_name="test", layout=CUSTOM_USER_DEFINED_LAYOUT)
    p2 = wr.WeavePanelArtifact(artifact="test", layout=CUSTOM_USER_DEFINED_LAYOUT)
    p3 = wr.WeavePanelArtifactVersionedFile(
        artifact="test",
        version="vtest",
        file="test.txt",
        layout=CUSTOM_USER_DEFINED_LAYOUT,
    )
    p4 = wr.WeavePanel(layout=CUSTOM_USER_DEFINED_LAYOUT)

    assert p0._to_model().layout.model_dump() == DEFAULT_LAYOUT

    for panel in [p1, p2, p3, p4]:
        assert panel._to_model().layout.model_dump() == CUSTOM_USER_DEFINED_LAYOUT


def test_url_to_report_id_padding():
    import base64
    import wandb_workspaces.reports.v2 as wr

    # "test" -> base64 encoded becomes "dGVzdA=="
    original = b"test"
    encoded = base64.b64encode(original).decode("utf-8")  # "dGVzdA=="
    # Remove the '=' padding to simulate a URL-embedded report id.
    stripped = encoded.replace("=", "")

    # Construct a fake URL in the expected format:
    #   http://wandb.ai/{entity}/{project}/reports/{title}--{report_id}
    url = f"http://wandb.ai/my_entity/my_project/reports/my-report--{stripped}"

    # Call the function and verify that the returned id matches the properly padded version.
    result = wr.interface._url_to_report_id(url)
    assert result == encoded, f"Expected {encoded} but got {result}"


def test_codeblock_multiline_round_trip():
    """
    Ensure that CodeBlock._to_model and _from_model correctly round-trip
    multi-line code strings without losing blank lines.
    """
    lines = ["import wandb", "", "wandb.init()"]
    code_str = "\n".join(lines)
    # Create an interface CodeBlock with multilines
    block = wr.CodeBlock(code=code_str)
    # Convert to internal model and back
    model = block._to_model()
    restored = wr.CodeBlock._from_model(model)
    # The code and language should be identical after round-trip
    assert restored.code == code_str
    assert restored.language == block.language


def test_report_delete(monkeypatch):
    """Create a dummy report, monkey-patch the internal _get_api call, and verify
    that the Report.delete method sends the expected GraphQL mutation and
    returns True when the backend acknowledges success."""

    # Track the arguments that the mocked `execute_graphql` receives for later assertions
    captured: Dict[str, Any] = {}

    class _DummyServiceApi:
        def execute_graphql(self, query, *, variables):  # type: ignore
            # Save inputs so the test can inspect them later
            captured["query"] = query
            captured["variables"] = variables
            # Simulate a successful deleteView response from the backend
            return {"deleteView": {"success": True}}

    class _DummyApi:
        def __init__(self):
            self._service_api = _DummyServiceApi()

    # Monkey-patch the private helper used by Report.delete so that no real
    # network calls are made.
    monkeypatch.setattr(wr.interface, "_get_api", lambda: _DummyApi())

    # Create a Report instance and manually assign an id so that .delete() works
    report = wr.Report(project="proj", entity="ent")
    report.id = "dummy-id"

    # Call delete and assert it returns True (success)
    assert report.delete() is True

    # Ensure the GraphQL mutation received the correct variables (deleteDrafts always True)
    assert captured["variables"] == {"id": "dummy-id", "deleteDrafts": True}


def test_v1_report_url_uses_service_api_app_url_without_client():
    class _ServiceApi:
        app_url = "https://service.wandb.test/"

    class _Api:
        default_entity = "ent"

        def __init__(self):
            self._service_api = _ServiceApi()

    report = wr_v1.Report(project="proj", entity="ent", title="My Report", _api=_Api())
    report._viewspec["id"] = "abc123=="

    assert report.url == "https://service.wandb.test/ent/proj/reports/My-Report--abc123"


def test_v2_report_url_uses_service_api_app_url_without_client(monkeypatch):
    class _ServiceApi:
        app_url = "https://service.wandb.test/"

    class _Api:
        default_entity = "ent"

        def __init__(self):
            self._service_api = _ServiceApi()

    monkeypatch.setattr(wr.interface, "_get_api", lambda: _Api())

    report = wr.Report(project="proj", entity="ent", title="My Report")
    report.id = "abc123"

    assert report.url == "https://service.wandb.test/ent/proj/reports/My-Report--abc123"


@pytest.mark.parametrize("app_path", ["", "/", "/wandb", "/wandb/", "/some/prefix"])
def test_v2_report_url_keeps_the_app_url_path(monkeypatch, app_path):
    class _ServiceApi:
        app_url = f"https://service.wandb.test{app_path}"

    class _Api:
        default_entity = "ent"

        def __init__(self):
            self._service_api = _ServiceApi()

    monkeypatch.setattr(wr.interface, "_get_api", lambda: _Api())

    report = wr.Report(project="proj", entity="ent", title="My Report")
    report.id = "abc123"

    root = f"https://service.wandb.test{app_path.rstrip('/')}"
    assert report.url == f"{root}/ent/proj/reports/My-Report--abc123"


@pytest.mark.parametrize("app_path", ["", "/wandb", "/some/prefix", "/reports"])
@pytest.mark.parametrize(
    "report_path",
    [
        "/ent/proj/reports/My-Report--dGVzdA",
        "/ent/proj/reports/My-Report--dGVzdA/",
        "/ent/proj/reports/My-Report--dGVzdA/edit",
        "/ent/proj/reports/--dGVzdA",
        # an entity and a project called "reports"
        "/reports/reports/reports/My-Report--dGVzdA",
        "/reports/reports/reports/My-Report--dGVzdA/edit",
    ],
)
def test_url_to_report_id_finds_the_report_name(app_path, report_path):
    url = f"https://service.wandb.test{app_path}{report_path}?foo=bar"

    assert wr.interface._url_to_report_id(url) == "dGVzdA=="


@pytest.mark.parametrize(
    "url",
    [
        "https://service.wandb.test/",
        "https://service.wandb.test/ent/proj",
        "https://service.wandb.test/ent/proj/reports",
        "https://service.wandb.test/ent/proj/reports/",
        "https://service.wandb.test/reports/My-Report--dGVzdA",
        "https://service.wandb.test/ent/proj/runs/abc--dGVzdA",
        "https://service.wandb.test/ent/proj/sweeps/abc--dGVzdA",
    ],
)
def test_url_to_report_id_rejects_a_url_that_is_not_a_report(url):
    with pytest.raises(ValueError, match="invalid report URL"):
        wr.interface._url_to_report_id(url)


@pytest.mark.parametrize(
    "url",
    [
        "https://service.wandb.test/ent/proj/reports/My-Report--",
        "https://service.wandb.test/ent/proj/reports/My-Report--dGVzdA--",
        "https://service.wandb.test/wandb/ent/proj/reports/My-Report--/edit",
    ],
)
def test_url_to_report_id_rejects_an_empty_report_id(url):
    with pytest.raises(ValueError, match="no ID after separator"):
        wr.interface._url_to_report_id(url)


def test_runset_project_lookup(monkeypatch):
    """Test that Runset._to_model() correctly handles project ID lookup"""
    # Mock the wandb API service transport
    mock_service_api = Mock()

    def mock_get_api():
        api = type("MockApi", (), {})()
        api._service_api = mock_service_api
        return api

    monkeypatch.setattr("wandb_workspaces.reports.v2.interface._get_api", mock_get_api)

    # Test successful case - project exists and ID is added
    mock_service_api.execute_graphql.return_value = {
        "project": {"internalId": "UHJvamVjdEludGVybmFsSWQ6MTIzNDU="}
    }
    runset = wr.Runset(entity="test-entity", project="test-project")
    model = runset._to_model()
    assert model.project.entity_name == "test-entity"
    assert model.project.name == "test-project"
    assert model.project.id == "UHJvamVjdEludGVybmFsSWQ6MTIzNDU="

    # Test error case - project not found
    mock_service_api.execute_graphql.return_value = {"project": None}
    with pytest.raises(ValueError) as exc_info:
        wr.Runset(entity="bad-entity", project="bad-project")._to_model()
    assert "project 'bad-entity/bad-project' not found" in str(exc_info.value)


def test_media_browser_grid_axes():
    """Test that MediaBrowser correctly handles grid axis configuration."""
    # Test creating MediaBrowser with grid axes
    panel = wr.MediaBrowser(
        title="Test Media",
        media_keys=["images"],
        grid_x_axis="step",
        grid_y_axis="run",
    )

    # Convert to model
    model = panel._to_model()

    # Verify the config has grid_settings and mode is set to "grid"
    assert model.config.grid_settings is not None
    assert model.config.grid_settings.x_axis == "step"
    assert model.config.grid_settings.y_axis == "run"
    assert model.config.mode == "grid"

    # Test round-trip conversion
    restored = wr.MediaBrowser._from_model(model)
    assert restored.grid_x_axis == "step"
    assert restored.grid_y_axis == "run"
    assert restored.media_keys == ["images"]


def test_media_browser_grid_axes_none():
    """Test that MediaBrowser works when grid axes are not specified."""
    panel = wr.MediaBrowser(title="Test Media", media_keys=["image"])

    # Convert to model
    model = panel._to_model()

    # Verify no grid_settings when axes are None and mode is not set
    assert model.config.grid_settings is None
    assert model.config.mode is None

    # Test round-trip conversion
    restored = wr.MediaBrowser._from_model(model)
    assert restored.grid_x_axis is None
    assert restored.grid_y_axis is None


def test_media_browser_grid_axes_partial():
    """Test that MediaBrowser handles partial grid axis configuration."""
    panel = wr.MediaBrowser(
        title="Test Media", media_keys=["video"], grid_x_axis="index"
    )

    # Convert to model
    model = panel._to_model()

    # Verify grid_settings is created even with partial config and mode is set to "grid"
    assert model.config.grid_settings is not None
    assert model.config.grid_settings.x_axis == "index"
    assert model.config.grid_settings.y_axis is None
    assert model.config.mode == "grid"

    # Test round-trip conversion
    restored = wr.MediaBrowser._from_model(model)
    assert restored.grid_x_axis == "index"
    assert restored.grid_y_axis is None


def test_media_browser_gallery_axis():
    """Test that MediaBrowser correctly handles gallery axis configuration."""
    panel = wr.MediaBrowser(
        title="Test Media Gallery",
        media_keys=["images"],
        gallery_axis="step",
    )

    # Convert to model
    model = panel._to_model()

    # Verify the config has gallery_settings and mode is auto-set to "gallery"
    assert model.config.gallery_settings is not None
    assert model.config.gallery_settings.axis == "step"
    assert model.config.mode == "gallery"

    # Test round-trip conversion preserves mode
    restored = wr.MediaBrowser._from_model(model)
    assert restored.gallery_axis == "step"
    assert restored.mode == "gallery"
    assert restored.grid_x_axis is None
    assert restored.grid_y_axis is None


def test_media_browser_mode_conflict():
    """Test that MediaBrowser raises error when both gallery and grid axes are set without mode."""
    with pytest.raises(ValueError, match="Must specify 'mode' parameter"):
        panel = wr.MediaBrowser(
            title="Test Media",
            media_keys=["images"],
            gallery_axis="step",
            grid_x_axis="step",
            grid_y_axis="run",
        )
        panel._to_model()


def test_media_browser_explicit_mode_with_both_axes():
    """Test that MediaBrowser works when mode is explicitly set with both axes."""
    # Use grid mode even though gallery_axis is also set
    panel = wr.MediaBrowser(
        title="Test Media",
        media_keys=["images"],
        mode="grid",
        gallery_axis="step",
        grid_x_axis="step",
        grid_y_axis="run",
    )

    model = panel._to_model()

    # Verify grid mode is used
    assert model.config.mode == "grid"
    assert model.config.grid_settings is not None
    assert model.config.gallery_settings is not None

    # Test round-trip
    restored = wr.MediaBrowser._from_model(model)
    assert restored.mode == "grid"


def test_runset_query_parameter():
    """Test that Runset query parameter is properly passed through to internal model"""
    from wandb_workspaces.reports.v2 import internal

    # Test _to_model() - query parameter should be passed to internal model
    runset = wr.Runset(query="test-run-name")
    model = runset._to_model()
    assert model.search is not None
    assert model.search.query == "test-run-name"

    # Test empty query string
    runset_empty = wr.Runset(query="")
    model_empty = runset_empty._to_model()
    assert model_empty.search is not None
    assert model_empty.search.query == ""

    # Test _from_model() - query parameter should be reconstructed from internal model
    # Create a mock internal runset with search
    mock_search = internal.RunsetSearch(query="reconstructed-query")
    mock_runset = internal.Runset(name="test", search=mock_search)

    reconstructed = wr.Runset._from_model(mock_runset)
    assert reconstructed.query == "reconstructed-query"

    # Test _from_model() with empty search object
    mock_empty_search = internal.RunsetSearch(query="")
    mock_runset_empty_search = internal.Runset(name="test", search=mock_empty_search)
    reconstructed_empty_search = wr.Runset._from_model(mock_runset_empty_search)
    assert reconstructed_empty_search.query == ""


@pytest.mark.parametrize(
    ("key", "expected_groupby"),
    [
        (
            Key(section="config", name="algo_backbone.value"),
            "config.algo_backbone.value",
        ),
        (Key(section="summary", name="loss"), "summary.loss"),
        (Key(section="summary", name="eval.loss"), "summary.eval.loss"),
        (Key(section="run", name="group"), "run.Group"),
        (Key(section="run", name="custom.metric"), "run.custom.metric"),
    ],
)
def test_runset_groupby_round_trip_preserves_section(key, expected_groupby):
    """Loading and saving a runset must not reinterpret a grouping key's section."""
    from wandb_workspaces.reports.v2 import internal

    original = internal.Runset(grouping=[key])

    runset = wr.Runset._from_model(original)
    assert runset.groupby == [expected_groupby]

    round_tripped = runset._to_model()
    assert round_tripped.grouping == original.grouping


def test_metric_to_backend_groupby():
    """Test the _metric_to_backend_groupby function with various input formats"""

    # Test cases: (input, expected_output)
    test_cases = [
        # Core functionality - what users will actually use
        (wr.Config("epochs"), "epochs.value"),
        (wr.Config("keys.key1"), "keys.value.key1"),
        ("config.epochs", "epochs.value"),
        ("epochs", "epochs.value"),
        ("keys.key1", "keys.value.key1"),
        # Pass-through when ".value" is already present (nested-dict format)
        ("keys.value.key1", "keys.value.key1"),
        ("config.pbt.value.workspace", "pbt.value.workspace"),
        # Pass-through when ".value" is already present (flat-key format)
        ("pbt.workspace.value", "pbt.workspace.value"),
        ("config.pbt.workspace.value", "pbt.workspace.value"),
        # Run-level attributes map to their backend name with NO ".value"
        # (regression: "Group" used to serialize as "Group.value" and render
        # as a single collapsed "Group: -" bar).
        ("Group", "group"),
        ("Sweep", "sweep"),
        ("State", "state"),
        # Explicit Config() of a name that collides with a run attribute is
        # still treated as a config key.
        (wr.Config("Group"), "Group.value"),
        ("config.Group", "Group.value"),
        # A bare string already resolves a run attribute (above); wr.Metric is
        # the explicit form — same result, and the counterpart to wr.Config for
        # a colliding name. Names are FE-to-BE mapped like everywhere else.
        (wr.Metric("Group"), "group"),
        (wr.Metric("State"), "state"),
        (wr.Metric("CreatedTimestamp"), "createdAt"),
        # Edge cases
        (None, None),
        ("", ".value"),
    ]

    for input_val, expected in test_cases:
        result = wr.interface._metric_to_backend_groupby(input_val)
        assert (
            result == expected
        ), f"Input: {input_val!r}, Expected: {expected!r}, Got: {result!r}"


def test_metric_to_frontend_groupby():
    """Test the _metric_to_frontend_groupby function"""

    test_cases = [
        # Nested-dict format (.value after first segment)
        ("epochs.value", wr.Config("epochs")),
        ("keys.value.key1", wr.Config("keys.key1")),
        # Flat-key format (.value at end)
        ("pbt.workspace.value", wr.Config("pbt.workspace")),
        # Known run-level attributes map back to their plain frontend name.
        ("group", "Group"),
        ("sweep", "Sweep"),
        ("state", "State"),
        ("createdAt", "CreatedTimestamp"),
        # Unrecognized run-section paths stay a Metric (a bare string there
        # would re-serialize down the config ".value" path and not round-trip).
        ("non_config_path", wr.Metric("non_config_path")),
        (None, None),
        ("None", "None"),
    ]

    for input_val, expected in test_cases:
        result = wr.interface._metric_to_frontend_groupby(input_val)
        assert (
            result == expected
        ), f"Input: {input_val!r}, Expected: {expected!r}, Got: {result!r}"


def test_orderby_round_trip_preserves_section():
    """OrderBy must preserve the sort key section (run/summary/config) through a round-trip.

    Regression test for WB-32724: OrderBy._from_model discards model.key.section
    and _to_model defaults SortKeyKey.section to "run", so sorting by a summary
    metric gets rewritten as a run-level sort, causing SQL Error 1054 on the server.
    """
    from wandb_workspaces.expr import SortKey, SortKeyKey

    test_cases = [
        # (section, input_name, expected_frontend_type, expected_output_name)
        ("run", "createdAt", wr.Metric, "createdAt"),
        ("summary", "train_inner/ppl", wr.SummaryMetric, "train_inner/ppl"),
        # Canonical bare-key format (what the frontend creates)
        ("config", "learning_rate", wr.Config, "learning_rate"),
        # Legacy format with .value — _from_model strips it, _to_model emits bare key
        ("config", "learning_rate.value", wr.Config, "learning_rate"),
        # Nested config key
        ("config", "optimizer.params", wr.Config, "optimizer.params"),
        # Legacy nested format — .value stripped wherever it appears
        ("config", "optimizer.value.params", wr.Config, "optimizer.params"),
    ]

    for section, input_name, expected_type, expected_output_name in test_cases:
        model = SortKey(
            key=SortKeyKey(section=section, name=input_name),
            ascending=False,
        )

        # _from_model should produce the correct MetricType
        order_by = wr.OrderBy._from_model(model)
        assert isinstance(order_by.name, expected_type), (
            f"section={section!r}, name={input_name!r}: expected {expected_type.__name__}, "
            f"got {type(order_by.name).__name__}"
        )

        # _to_model should emit the correct section and bare config key name
        result = order_by._to_model()
        assert result.key.section == section, (
            f"section={section!r}, name={input_name!r}: expected section={section!r} after round-trip, "
            f"got section={result.key.section!r}"
        )
        assert result.key.name == expected_output_name, (
            f"section={section!r}, name={input_name!r}: expected name={expected_output_name!r} after round-trip, "
            f"got name={result.key.name!r}"
        )


def test_groupby_aggregate_behavior():
    """Test that panels automatically set aggregate=True when groupby is specified"""

    # Test that any panel with groupby automatically sets aggregate=True
    panels_with_groupby = [
        wr.LinePlot(groupby=wr.Config("epochs")),
        wr.LinePlot(groupby="epochs"),
        wr.BarPlot(groupby=wr.Config("epochs")),
        wr.BarPlot(groupby="epochs"),
    ]

    for panel in panels_with_groupby:
        model = panel._to_model()
        assert model.config.group_by == "epochs.value"
        assert model.config.aggregate is True

    # Test that panels without groupby can control aggregate manually
    panels_without_groupby = [
        wr.LinePlot(groupby=None, aggregate=False),
        wr.BarPlot(groupby=None, aggregate=False),
        wr.LinePlot(groupby="None", aggregate=False),
        wr.BarPlot(groupby="None", aggregate=False),
    ]

    for panel in panels_without_groupby:
        model = panel._to_model()
        assert model.config.group_by in (None, "None")
        assert model.config.aggregate is False


def test_groupby_metric_field_round_trip():
    """wr.Metric is a valid groupby and survives a panel round-trip."""

    for cls in (wr.LinePlot, wr.BarPlot):
        # wr.Metric is accepted on the field and serializes to its backend name.
        model = cls(groupby=wr.Metric("Group"))._to_model()
        assert model.config.group_by == "group"

        # Run attribute round-trips to its plain frontend name; a logged
        # metric stays a Metric.
        assert cls._from_model(model).groupby == "Group"
        loss = cls._from_model(cls(groupby=wr.Metric("loss"))._to_model())
        assert loss.groupby == wr.Metric("loss")


def test_strip_refs():
    """Test that _strip_refs removes ref fields correctly from nested structures"""
    # Test comprehensive nested structure with proper ref objects
    test_data = {
        "ref": {"viewID": "test123", "type": "panel", "id": "abc123"},
        "panelRef": {"viewID": "test456", "type": "panel", "id": "def456"},
        "sectionRefs": [
            {"viewID": "test789", "type": "section", "id": "ghi789"},
            {"viewID": "test012", "type": "section", "id": "jkl012"},
        ],
        "runSetRef": {"viewID": "test345", "type": "runSet", "id": "mno345"},
        "invalidRef": "should_not_be_removed",  # String, not a ref object
        "partialRef": {"viewID": "test", "type": "missing_id"},  # Missing id
        "normal_field": "should_remain",
        "nested": {
            "ref": {"viewID": "nested123", "type": "panel", "id": "nested_abc"},
            "innerRef": {"viewID": "nested456", "type": "inner", "id": "nested_def"},
            "dataRefs": [
                {"viewID": "data1", "type": "data", "id": "data_1"},
                {"viewID": "data2", "type": "data", "id": "data_2"},
            ],
            "invalidRefs": [1, 2, 3],  # Not ref objects
            "keep_me": "should_remain",
        },
        "list_field": [
            {
                "ref": {"viewID": "list1", "type": "item", "id": "list_1"},
                "data": "keep_me",
            },
            {
                "itemRef": {"viewID": "list2", "type": "item", "id": "list_2"},
                "value": 123,
            },
            {"normalField": "unchanged"},
        ],
    }

    wr.interface._strip_refs(test_data)

    # Check that valid ref fields are removed at top level
    assert "ref" not in test_data
    assert "panelRef" not in test_data
    assert "sectionRefs" not in test_data
    assert "runSetRef" not in test_data

    # Check that invalid refs remain
    assert test_data["invalidRef"] == "should_not_be_removed"
    assert test_data["partialRef"] == {"viewID": "test", "type": "missing_id"}

    # Check that normal fields remain
    assert test_data["normal_field"] == "should_remain"

    # Check nested dict removal
    assert "ref" not in test_data["nested"]
    assert "innerRef" not in test_data["nested"]
    assert "dataRefs" not in test_data["nested"]
    assert test_data["nested"]["invalidRefs"] == [1, 2, 3]  # Should remain
    assert test_data["nested"]["keep_me"] == "should_remain"

    # Check list processing
    assert "ref" not in test_data["list_field"][0]
    assert test_data["list_field"][0]["data"] == "keep_me"
    assert "itemRef" not in test_data["list_field"][1]
    assert test_data["list_field"][1]["value"] == 123
    assert test_data["list_field"][2]["normalField"] == "unchanged"

    # Test edge cases
    wr.interface._strip_refs({})  # Empty dict
    wr.interface._strip_refs([])  # Empty list
    wr.interface._strip_refs("string")  # Non-container types
    wr.interface._strip_refs(None)


def test_url_to_viewspec_strips_refs(monkeypatch):
    """Test that _url_to_viewspec properly strips refs from the spec field"""
    import json

    # Mock the API response with proper ref objects in the spec
    mock_viewspec = {
        "id": "test-id",
        "spec": json.dumps(
            {
                "blocks": [
                    {
                        "type": "panel-grid",
                        "ref": {
                            "viewID": "test123",
                            "type": "panel-grid",
                            "id": "abc123",
                        },
                        "metadata": {
                            "panelBankSectionConfig": {
                                "name": "Charts",
                                "sectionRef": {
                                    "viewID": "test456",
                                    "type": "section",
                                    "id": "def456",
                                },
                            }
                        },
                    }
                ]
            }
        ),
        "topLevelRef": {"viewID": "test789", "type": "view", "id": "ghi789"},
        "invalidRef": "should_remain",  # String, not a ref object
        "normalField": "should_remain",
    }

    mock_service_api = Mock()
    mock_service_api.execute_graphql.return_value = {"view": mock_viewspec}

    def mock_get_api():
        api = type("MockApi", (), {})()
        api._service_api = mock_service_api
        return api

    monkeypatch.setattr("wandb_workspaces.reports.v2.interface._get_api", mock_get_api)

    # Call _url_to_viewspec
    result = wr.interface._url_to_viewspec(
        "https://wandb.ai/entity/project/reports/test--abc123"
    )

    # Parse the spec field to check refs were removed
    spec_dict = json.loads(result["spec"])

    # Check that refs in spec were removed
    assert "ref" not in spec_dict["blocks"][0]
    assert (
        "sectionRef" not in spec_dict["blocks"][0]["metadata"]["panelBankSectionConfig"]
    )

    # Check that top-level ref was removed
    assert "topLevelRef" not in result

    # Check that invalid ref remains (it's a string, not a ref object)
    assert result["invalidRef"] == "should_remain"

    # Check that normal fields remain
    assert result["normalField"] == "should_remain"
    assert (
        spec_dict["blocks"][0]["metadata"]["panelBankSectionConfig"]["name"] == "Charts"
    )


def test_lineplot_xaxis_format():
    """Test LinePlot xaxis_format parameter with lowercase datetime."""
    # Test basic usage
    lp = wr.LinePlot(y=["loss"], xaxis_format="datetime")
    assert lp._to_model().config.x_axis_format == "datetime"

    # Test with custom metric
    lp2 = wr.LinePlot(x="timestamp", y=["loss"], xaxis_format="datetime")
    assert lp2._to_model().config.x_axis_format == "datetime"

    # Test None case
    lp3 = wr.LinePlot(y=["loss"])
    assert lp3._to_model().config.x_axis_format is None

    # Test round-trip serialization
    model = lp._to_model()
    reconstructed = wr.LinePlot._from_model(model)
    assert reconstructed.xaxis_format == "datetime"


def test_lineplot_metric_regex():
    """Test LinePlot metric_regex parameter for regex-based y-axis metric selection."""
    # Test basic usage with metric_regex
    lp = wr.LinePlot(
        y=["loss"],
        metric_regex="system/.*",
    )
    assert lp._to_model().config.metric_regex == "system/.*"
    assert lp._to_model().config.use_metric_regex is True  # Auto-set internally

    # Test with only metric_regex set
    lp2 = wr.LinePlot(metric_regex="train/.*")
    assert lp2._to_model().config.metric_regex == "train/.*"
    assert lp2._to_model().config.use_metric_regex is True  # Auto-set internally

    # Test None case (default)
    lp3 = wr.LinePlot(y=["loss"])
    assert lp3._to_model().config.metric_regex is None
    assert lp3._to_model().config.use_metric_regex is None

    # Test round-trip serialization
    model = lp._to_model()
    reconstructed = wr.LinePlot._from_model(model)
    assert reconstructed.metric_regex == "system/.*"

    # Verify that setting metric_regex results in use_metric_regex=True in the backend
    lp4 = wr.LinePlot(
        y=["loss"],
        metric_regex="val/.*",
    )
    assert lp4._to_model().config.metric_regex == "val/.*"
    assert lp4._to_model().config.use_metric_regex is True


def test_lineplot_series_overrides_roundtrip():
    """Per-series overrides (colors, marks, widths, titles) must survive a round-trip."""
    lp = wr.LinePlot(
        y=["loss", "accuracy"],
        line_colors={"run:loss": "#ff0000"},
        line_marks={"run:loss": "dashed"},
        line_widths={"run:loss": 2.0},
        line_titles={"run:loss": "Training Loss"},
    )
    model = lp._to_model()
    # Plain string colors are normalized to {color, transparentColor} for the frontend
    assert model.config.override_colors == {
        "run:loss": {"color": "#ff0000", "transparentColor": "#ff000019"}
    }
    assert model.config.override_marks == {"run:loss": "dashed"}
    assert model.config.override_line_widths == {"run:loss": 2.0}
    assert model.config.override_series_titles == {"run:loss": "Training Loss"}

    # Roundtrip preserves the expanded object format
    reconstructed = wr.LinePlot._from_model(model)
    assert reconstructed.line_colors == {
        "run:loss": {"color": "#ff0000", "transparentColor": "#ff000019"}
    }
    assert reconstructed.line_marks == {"run:loss": "dashed"}
    assert reconstructed.line_widths == {"run:loss": 2.0}
    assert reconstructed.line_titles == {"run:loss": "Training Loss"}

    # Already-expanded color objects are passed through unchanged
    expanded = {
        "run:loss": {"color": "#00ff00", "transparentColor": "rgba(0,255,0,0.1)"}
    }
    lp2 = wr.LinePlot(y=["loss"], line_colors=expanded)
    assert lp2._to_model().config.override_colors == expanded

    # None defaults should not be serialized
    lp_empty = wr.LinePlot(y=["loss"])
    spec = lp_empty._to_model().config.model_dump(by_alias=True, exclude_none=True)
    assert "overrideColors" not in spec
    assert "overrideMarks" not in spec
    assert "overrideLineWidths" not in spec
    assert "overrideSeriesTitles" not in spec


def test_block_validation_no_unknown_blocks():
    """Test that blocks are parsed correctly without creating UnknownBlock instances."""
    from wandb_workspaces.reports.v2 import internal

    # Simulate a report spec with various block types
    test_spec_dict = {
        "id": "test-report",
        "name": "test-report",
        "displayName": "Test Report",
        "description": "A test report",
        "project": {
            "name": "test-project",
            "entityName": "test-entity",
        },
        "spec": {
            "version": 5,
            "panelSettings": {},
            "blocks": [
                {
                    "type": "heading",
                    "level": 1,
                    "children": [{"text": "Test Heading"}],
                },
                {
                    "type": "paragraph",
                    "children": [{"text": "This is a test paragraph."}],
                },
                {
                    "type": "code-block",
                    "language": "python",
                    "children": [
                        {
                            "type": "code-line",
                            "children": [{"text": "print('Hello, World!')"}],
                        }
                    ],
                },
            ],
            "width": "readable",
            "authors": [],
            "discussionThreads": [],
        },
    }

    model = internal.ReportViewspec.model_validate(test_spec_dict)
    assert len(model.spec.blocks) == 3

    # Ensure no blocks are UnknownBlock
    for block in model.spec.blocks:
        assert not isinstance(
            block, internal.UnknownBlock
        ), f"Block should not be UnknownBlock, got {type(block).__name__}"

    # Verify specific block types
    assert isinstance(model.spec.blocks[0], internal.Heading)
    assert isinstance(model.spec.blocks[1], internal.Paragraph)
    assert isinstance(model.spec.blocks[2], internal.CodeBlock)


def test_unordered_list_complex_items():
    """Test that UnorderedList can handle items with multiple text segments."""
    from wandb_workspaces.reports.v2 import internal

    test_spec_dict = {
        "id": "test-report",
        "name": "test-report",
        "displayName": "Test Report",
        "description": "A test report",
        "project": {
            "name": "test-project",
            "entityName": "test-entity",
        },
        "spec": {
            "version": 5,
            "panelSettings": {},
            "blocks": [
                {
                    "type": "list",
                    "ordered": False,
                    "children": [
                        {
                            "type": "list-item",
                            "children": [
                                {
                                    "type": "paragraph",
                                    "children": [{"text": "Simple item"}],
                                }
                            ],
                        },
                        {
                            "type": "list-item",
                            "children": [
                                {
                                    "type": "paragraph",
                                    "children": [
                                        {"text": "Base Model"},
                                        {"text": ": OpenPipe/Qwen3-14B-Instruct"},
                                    ],
                                }
                            ],
                        },
                    ],
                }
            ],
            "width": "readable",
            "authors": [],
            "discussionThreads": [],
        },
    }

    # Should not raise validation error
    model = internal.ReportViewspec.model_validate(test_spec_dict)
    assert len(model.spec.blocks) == 1
    assert isinstance(model.spec.blocks[0], internal.List)
    assert len(model.spec.blocks[0].children) == 2


def test_ordered_list_complex_items():
    """Test that OrderedList can handle items with multiple text segments."""
    from wandb_workspaces.reports.v2 import internal

    test_spec_dict = {
        "id": "test-report",
        "name": "test-report",
        "displayName": "Test Report",
        "description": "A test report",
        "project": {
            "name": "test-project",
            "entityName": "test-entity",
        },
        "spec": {
            "version": 5,
            "panelSettings": {},
            "blocks": [
                {
                    "type": "list",
                    "ordered": True,
                    "children": [
                        {
                            "type": "list-item",
                            "ordered": True,
                            "children": [
                                {
                                    "type": "paragraph",
                                    "children": [{"text": "First"}, {"text": " item"}],
                                }
                            ],
                        },
                        {
                            "type": "list-item",
                            "ordered": True,
                            "children": [
                                {
                                    "type": "paragraph",
                                    "children": [
                                        {"text": "Second"},
                                        {"text": " item"},
                                        {"text": " with more"},
                                    ],
                                }
                            ],
                        },
                    ],
                }
            ],
            "width": "readable",
            "authors": [],
            "discussionThreads": [],
        },
    }

    # Should not raise validation error
    model = internal.ReportViewspec.model_validate(test_spec_dict)
    assert len(model.spec.blocks) == 1
    assert isinstance(model.spec.blocks[0], internal.List)
    assert len(model.spec.blocks[0].children) == 2


# Tests for Runset.custom_run_colors being merged into PanelGrid
class TestRunsetCustomRunColors:
    """Tests for custom_run_colors on Runset being properly merged into PanelGrid."""

    @pytest.fixture(autouse=True)
    def mock_api(self, monkeypatch):
        """Mock the wandb API to avoid network calls."""
        mock_service_api = Mock()
        mock_service_api.execute_graphql.return_value = {
            "project": {"internalId": "test-project-id"}
        }

        def _make_api():
            api = type("MockApi", (), {})()
            api._service_api = mock_service_api
            return api

        monkeypatch.setattr("wandb_workspaces.reports.v2.interface._get_api", _make_api)

    def test_runset_colors_applied_to_panel_grid(self):
        """Colors defined on Runset should be included in PanelGrid._to_model()."""
        runset = wr.Runset(
            entity="test",
            project="test",
            custom_run_colors={"run-1": "#FF0000", "run-2": "#00FF00"},
        )
        panel_grid = wr.PanelGrid(runsets=[runset])

        model = panel_grid._to_model()

        assert model.metadata.custom_run_colors == {
            "run-1": "#FF0000",
            "run-2": "#00FF00",
        }

    def test_panel_grid_colors_override_runset_colors(self):
        """PanelGrid colors should take precedence over Runset colors."""
        runset = wr.Runset(
            entity="test",
            project="test",
            custom_run_colors={"run-1": "#FF0000", "run-2": "#00FF00"},
        )
        panel_grid = wr.PanelGrid(
            runsets=[runset],
            custom_run_colors={"run-1": "#0000FF"},  # Override run-1
        )

        model = panel_grid._to_model()

        assert model.metadata.custom_run_colors == {
            "run-1": "#0000FF",  # PanelGrid color wins
            "run-2": "#00FF00",  # Runset color preserved
        }

    def test_multiple_runsets_colors_merged(self):
        """Colors from multiple runsets should all be merged."""
        runset1 = wr.Runset(
            entity="test",
            project="test",
            custom_run_colors={"run-1": "#FF0000"},
        )
        runset2 = wr.Runset(
            entity="test",
            project="test",
            custom_run_colors={"run-2": "#00FF00"},
        )
        panel_grid = wr.PanelGrid(runsets=[runset1, runset2])

        model = panel_grid._to_model()

        assert model.metadata.custom_run_colors == {
            "run-1": "#FF0000",
            "run-2": "#00FF00",
        }

    def test_config_group_color_uses_panel_grid_key_format(self):
        """Config group colors should use the frontend's config: prefix."""
        runset = wr.Runset(entity="test", project="test", name="My Runset")
        group = wr.RunsetGroup(
            runset_name=runset.name,
            keys=(wr.RunsetGroupKey(wr.Config("method"), "method-a"),),
        )
        panel_grid = wr.PanelGrid(
            runsets=[runset],
            custom_run_colors={group: "#FF0000"},
        )

        model = panel_grid._to_model()

        assert model.metadata.custom_run_colors == {
            f"{runset._id}-config:method.value:method-a": "#FF0000"
        }


# Tests for _from_color_dict edge cases (migration bug fixes)


class TestFromColorDict:
    """Tests for _from_color_dict handling of edge cases during report migration."""

    def test_plain_run_id_with_dashes(self):
        """Run IDs with dashes (e.g., 'abc-123') should not be parsed as RunsetGroup."""
        from wandb_workspaces.reports.v2.interface import _from_color_dict

        # Plain run ID with dashes - no colons means it's not a RunsetGroup
        color_dict = {"abc-123-def": "#FF0000", "simple": "#00FF00"}
        result = _from_color_dict(color_dict, runsets=[])

        # Both keys should be preserved as-is (not parsed as RunsetGroup)
        assert result == {"abc-123-def": "#FF0000", "simple": "#00FF00"}

    def test_missing_runset_preserves_key(self):
        """When runset ID not found, preserve original key instead of crashing."""
        from wandb_workspaces.reports.v2.interface import _from_color_dict

        # Valid RunsetGroup format but runset doesn't exist
        color_dict = {"nonexistent-runset-config:value": "#FF0000"}
        result = _from_color_dict(color_dict, runsets=[])

        # Key should be preserved when runset lookup fails
        assert result == {"nonexistent-runset-config:value": "#FF0000"}

    def test_valid_runset_group_format(self):
        """Valid RunsetGroup format with existing runset should parse correctly."""
        from wandb_workspaces.reports.v2.interface import _from_color_dict

        # Create a mock runset with matching _id
        mock_runset = wr.Runset(entity="test", project="test", name="My Runset")
        # Access private _id field
        runset_id = mock_runset._id

        color_dict = {f"{runset_id}-config:lr": "#FF0000"}
        result = _from_color_dict(color_dict, runsets=[mock_runset])

        # Should parse into RunsetGroup
        assert len(result) == 1
        key = list(result.keys())[0]
        assert isinstance(key, wr.RunsetGroup)
        assert key.runset_name == "My Runset"
        assert result[key] == "#FF0000"


def test_custom_chart_query_field_serialization():
    """Verify id/name query fields serialize with value=[] (not fields=[])."""
    from wandb_workspaces.reports.v2 import internal

    chart = wr.CustomChart(
        query={"summaryTable": {"tableKey": "test"}},
        chart_name="wandb/line/v0",
        chart_fields={"x": "Step", "y": "val"},
        chart_strings={"title": "My Chart"},
    )
    model = chart._to_model()

    # The top-level query field is "runSets"; dig into its fields
    run_sets_field = model.config.user_query.query_fields[0]
    field_map = {f.name: f for f in run_sets_field.fields}

    # id and name should use value=[] (leaf), not fields=[] (container)
    assert "id" in field_map
    assert field_map["id"].value == []
    assert "name" in field_map
    assert field_map["name"].value == []

    # chart_fields, chart_strings, and chart_name should be preserved
    assert model.config.panel_def_id == "wandb/line/v0"
    assert model.config.field_settings == {"x": "Step", "y": "val"}
    assert model.config.string_settings == {"title": "My Chart"}


def test_custom_chart_query_not_mutated():
    """Verify _to_model() does not mutate the user's original query dict."""
    query = {"summaryTable": {"tableKey": "test"}}
    chart = wr.CustomChart(query=query, chart_name="wandb/line/v0")
    chart._to_model()

    # The original dict should not have id/name injected
    assert "id" not in query
    assert "name" not in query


def test_panel_grid_active_runset_none():
    """Test that PanelGrid handles active_runset=None"""
    from wandb_workspaces.reports.v2 import internal

    # Simulate an internal model with open_run_set=None (as returned by some reports)
    metadata = internal.PanelGridMetadata(open_run_set=None)
    model = internal.PanelGrid(metadata=metadata)

    # This should not raise a ValidationError
    panel_grid = wr.PanelGrid._from_model(model)
    assert panel_grid.active_runset is None


class TestRunsetRunSettings:
    """Tests for per-run settings (color + visibility) on Runset."""

    @pytest.fixture(autouse=True)
    def mock_api(self, monkeypatch):
        """Mock the wandb API to avoid network calls."""
        mock_service_api = Mock()
        mock_service_api.execute_graphql.return_value = {
            "project": {"internalId": "test-project-id"}
        }

        def _make_api():
            api = type("MockApi", (), {})()
            api._service_api = mock_service_api
            return api

        monkeypatch.setattr("wandb_workspaces.reports.v2.interface._get_api", _make_api)

    def test_disabled_runs_serialize_to_selections_tree(self):
        """Disabled runs in run_settings should appear in selections.tree."""
        runset = wr.Runset(
            entity="test",
            project="test",
            run_settings={
                "run-1": wr.RunSettings(disabled=True),
                "run-2": wr.RunSettings(disabled=True),
            },
        )
        model = runset._to_model()
        assert sorted(model.selections.tree) == ["run-1", "run-2"]

    def test_no_disabled_runs_empty_selections(self):
        """When no runs are disabled, selections.tree should be empty."""
        runset = wr.Runset(
            entity="test",
            project="test",
            run_settings={
                "run-1": wr.RunSettings(color="#FF0000"),
            },
        )
        model = runset._to_model()
        assert model.selections.tree == []

    def test_disabled_runs_deserialize_from_selections_tree(self):
        """Disabled runs should be reconstructed from selections.tree."""
        from wandb_workspaces.reports.v2 import internal

        model = internal.Runset(
            selections=internal.RunsetSelections(tree=["run-1", "run-2"]),
        )
        runset = wr.Runset._from_model(model)
        assert "run-1" in runset.run_settings
        assert runset.run_settings["run-1"].disabled is True
        assert "run-2" in runset.run_settings
        assert runset.run_settings["run-2"].disabled is True

    def test_run_settings_colors_appear_in_panelgrid_model(self):
        """Colors from run_settings should be serialized into PanelGrid custom_run_colors."""
        runset = wr.Runset(
            entity="test",
            project="test",
            run_settings={
                "run-1": wr.RunSettings(color="#FF0000"),
                "run-2": wr.RunSettings(color="#00FF00"),
            },
        )
        panel_grid = wr.PanelGrid(runsets=[runset])
        model = panel_grid._to_model()
        assert model.metadata.custom_run_colors["run-1"] == "#FF0000"
        assert model.metadata.custom_run_colors["run-2"] == "#00FF00"

    def test_combined_color_and_disabled(self):
        """A run can be both colored and disabled."""
        runset = wr.Runset(
            entity="test",
            project="test",
            run_settings={
                "run-1": wr.RunSettings(color="#FF0000", disabled=True),
            },
        )
        # Check disabled serialized
        runset_model = runset._to_model()
        assert "run-1" in runset_model.selections.tree

        # Check color serialized
        panel_grid = wr.PanelGrid(runsets=[runset])
        pg_model = panel_grid._to_model()
        assert pg_model.metadata.custom_run_colors["run-1"] == "#FF0000"

    def test_backward_compat_custom_run_colors_still_works(self):
        """Existing custom_run_colors usage should still work."""
        runset = wr.Runset(
            entity="test",
            project="test",
            custom_run_colors={"run-1": "#FF0000"},
        )
        panel_grid = wr.PanelGrid(runsets=[runset])
        model = panel_grid._to_model()
        assert model.metadata.custom_run_colors["run-1"] == "#FF0000"

    def test_panelgrid_colors_override_run_settings_colors(self):
        """PanelGrid-level custom_run_colors should override run_settings colors."""
        runset = wr.Runset(
            entity="test",
            project="test",
            run_settings={
                "run-1": wr.RunSettings(color="#FF0000"),
            },
        )
        panel_grid = wr.PanelGrid(
            runsets=[runset],
            custom_run_colors={"run-1": "#0000FF"},
        )
        model = panel_grid._to_model()
        assert model.metadata.custom_run_colors["run-1"] == "#0000FF"

    def test_selection_tree_node_deserialization(self):
        """Grouped disabled runs (SelectionTreeNode) should deserialize correctly."""
        from wandb_workspaces.reports.v2 import internal

        model = internal.Runset(
            selections=internal.RunsetSelections(
                tree=[
                    internal.SelectionTreeNode(
                        value="group-1", children=["run-1", "run-2"]
                    )
                ]
            ),
        )
        runset = wr.Runset._from_model(model)
        assert "run-1" in runset.run_settings
        assert runset.run_settings["run-1"].disabled is True
        assert "run-2" in runset.run_settings
        assert runset.run_settings["run-2"].disabled is True

    def test_from_model_merges_colors_into_disabled_run_settings(self):
        """When deserializing PanelGrid, colors for disabled runs should merge into run_settings."""
        from wandb_workspaces.reports.v2 import internal

        rs_model = internal.Runset(
            selections=internal.RunsetSelections(tree=["run-1"]),
        )
        metadata = internal.PanelGridMetadata(
            run_sets=[rs_model],
            custom_run_colors={"run-1": "#FF0000", "run-other": "#00FF00"},
        )
        model = internal.PanelGrid(metadata=metadata)
        panel_grid = wr.PanelGrid._from_model(model)

        # run-1 should be in the runset's run_settings with both color and disabled
        rs = panel_grid.runsets[0]
        assert rs.run_settings["run-1"].disabled is True
        assert rs.run_settings["run-1"].color == "#FF0000"

        # run-other should stay on PanelGrid custom_run_colors
        assert panel_grid.custom_run_colors.get("run-other") == "#00FF00"

    def test_custom_run_colors_merged_into_run_settings(self):
        """Plain-string custom_run_colors should be merged into run_settings."""
        runset = wr.Runset(
            custom_run_colors={"run-1": "#FF0000"},
        )
        assert "run-1" in runset.run_settings
        assert runset.run_settings["run-1"].color == "#FF0000"
        assert runset.run_settings["run-1"].disabled is False

    def test_custom_run_colors_no_override_existing_run_settings(self):
        """custom_run_colors should not override existing run_settings entries."""
        runset = wr.Runset(
            run_settings={"run-1": wr.RunSettings(color="#0000FF", disabled=True)},
            custom_run_colors={"run-1": "#FF0000"},
        )
        # run_settings entry should be preserved (not overwritten by custom_run_colors)
        assert runset.run_settings["run-1"].color == "#0000FF"
        assert runset.run_settings["run-1"].disabled is True

    def test_additive_mode_from_model_marks_tree_as_visible(self):
        """With root=0 (additive), tree entries are visible, not disabled."""
        from wandb_workspaces.reports.v2 import internal

        model = internal.Runset(
            selections=internal.RunsetSelections(root=0, tree=["run-1", "run-2"]),
        )
        runset = wr.Runset._from_model(model)
        assert runset.run_settings["run-1"].disabled is False
        assert runset.run_settings["run-2"].disabled is False
        assert runset._selections_root == 0

    def test_additive_mode_to_model_preserves_root(self):
        """With root=0, _to_model should write root=0 and visible runs in tree."""
        runset = wr.Runset(
            entity="test",
            project="test",
            run_settings={
                "run-1": wr.RunSettings(disabled=False),
                "run-2": wr.RunSettings(disabled=True),
            },
        )
        object.__setattr__(runset, "_selections_root", 0)
        model = runset._to_model()
        assert model.selections.root == 0
        assert model.selections.tree == ["run-1"]

    def test_additive_mode_round_trip(self):
        """Reading and re-serializing an additive-mode runset should preserve root and tree."""
        from wandb_workspaces.reports.v2 import internal

        original = internal.Runset(
            selections=internal.RunsetSelections(root=0, tree=["visible-run"]),
        )
        runset = wr.Runset._from_model(original)
        assert runset.run_settings["visible-run"].disabled is False
        assert runset._selections_root == 0

        model = runset._to_model()
        assert model.selections.root == 0
        assert model.selections.tree == ["visible-run"]

    def test_subtractive_mode_unchanged(self):
        """Default subtractive mode (root=1) should behave exactly as before."""
        from wandb_workspaces.reports.v2 import internal

        model = internal.Runset(
            selections=internal.RunsetSelections(root=1, tree=["hidden-run"]),
        )
        runset = wr.Runset._from_model(model)
        assert runset.run_settings["hidden-run"].disabled is True
        assert runset._selections_root == 1

        result = runset._to_model()
        assert result.selections.root == 1
        assert result.selections.tree == ["hidden-run"]


class TestRunsetColumnConfig:
    """Round-trip and behavior tests for Runset column configuration."""

    @pytest.fixture(autouse=True)
    def mock_api(self, monkeypatch):
        mock_service_api = Mock()
        mock_service_api.execute_graphql.return_value = {
            "project": {"internalId": "test-project-id"}
        }

        def _make_api():
            api = type("MockApi", (), {})()
            api._service_api = mock_service_api
            return api

        monkeypatch.setattr("wandb_workspaces.reports.v2.interface._get_api", _make_api)

    def test_pinned_columns_serialize(self):
        runset = wr.Runset(
            entity="e",
            project="p",
            pinned_columns=["summary:accuracy", "summary:loss"],
        )
        model = runset._to_model()

        assert model.run_feed.column_pinned == {
            "summary:accuracy": True,
            "summary:loss": True,
        }
        # Pinned cols MUST be in column_visible with True — Reports render
        # with hideNewKey=true, which strips missing cols when the modified
        # flag is set.
        assert model.run_feed.column_visible == {
            "summary:accuracy": True,
            "summary:loss": True,
        }
        assert model.run_feed.column_order == ["summary:accuracy", "summary:loss"]

    def test_visible_and_hidden_lists_consolidate_to_column_visible(self):
        runset = wr.Runset(
            entity="e",
            project="p",
            visible_columns=["summary:accuracy"],
            hidden_columns=["config:internal_flag"],
        )
        model = runset._to_model()

        assert model.run_feed.column_visible == {
            "summary:accuracy": True,
            "config:internal_flag": False,
        }

    def test_visible_columns_appear_in_default_column_order(self):
        """The FE renders from column_order, not column_visible. visible_columns
        entries MUST appear in the default column_order so they actually render
        (especially under lock_columns=True). Hidden cols stay out of the
        order entirely."""
        runset = wr.Runset(
            entity="e",
            project="p",
            pinned_columns=["summary:accuracy"],
            visible_columns=["summary:loss", "summary:f1_score"],
            hidden_columns=["config:noise_param"],
            lock_columns=True,
        )
        model = runset._to_model()

        # Pinned first, then visible (in declared order). Hidden col absent.
        assert model.run_feed.column_order == [
            "summary:accuracy",
            "summary:loss",
            "summary:f1_score",
        ]
        # column_visible carries the full picture (including the hidden col).
        assert model.run_feed.column_visible == {
            "config:noise_param": False,
            "summary:loss": True,
            "summary:f1_score": True,
            "summary:accuracy": True,
        }

    def test_explicit_column_order_with_curated_cols_appends_missing(self):
        """Explicit column_order preserves the user's layout preference but
        curated cols (pinned + visible) missing from it are appended to the
        end — otherwise they'd ghost out, since column_order is the FE's
        render gate."""
        runset = wr.Runset(
            entity="e",
            project="p",
            pinned_columns=["summary:accuracy"],
            visible_columns=["summary:loss", "summary:f1_score"],
            column_order=["summary:loss", "summary:accuracy"],  # f1_score omitted
        )
        model = runset._to_model()
        # f1_score gets appended; user's order for loss/accuracy is preserved.
        assert model.run_feed.column_order == [
            "summary:loss",
            "summary:accuracy",
            "summary:f1_score",
        ]

    def test_explicit_column_order_alone_used_verbatim(self):
        """When no curated cols are specified, explicit column_order is
        written verbatim."""
        runset = wr.Runset(
            entity="e",
            project="p",
            column_order=["summary:a", "summary:b", "summary:c"],
        )
        model = runset._to_model()
        assert model.run_feed.column_order == [
            "summary:a",
            "summary:b",
            "summary:c",
        ]

    def test_hidden_col_excluded_from_column_order(self):
        """A col in both column_order and hidden_columns should not render
        (hidden wins over column_order alone, since column_order isn't an
        explicit 'keep visible' directive)."""
        runset = wr.Runset(
            entity="e",
            project="p",
            column_order=["summary:a", "summary:b", "summary:c"],
            hidden_columns=["summary:b"],
        )
        model = runset._to_model()
        # b excluded from column_order; column_visible carries the False.
        assert model.run_feed.column_order == ["summary:a", "summary:c"]
        assert model.run_feed.column_visible == {
            "summary:b": False,
            "summary:a": True,
            "summary:c": True,
        }

    def test_hidden_wins_over_pinned_columns(self):
        """Hide is absolute: a col in both pinned_columns and hidden_columns
        is stripped from column_pinned and not rendered. We don't silently
        keep something the user said to hide."""
        runset = wr.Runset(
            entity="e",
            project="p",
            pinned_columns=["summary:accuracy"],
            hidden_columns=["summary:accuracy"],
        )
        model = runset._to_model()
        assert model.run_feed.column_visible == {"summary:accuracy": False}
        assert model.run_feed.column_pinned == {}
        assert model.run_feed.column_order == []

    def test_hidden_wins_over_visible_columns(self):
        """Hide is absolute: a col in both visible_columns and hidden_columns
        is stripped from column_visible's True entries and from column_order."""
        runset = wr.Runset(
            entity="e",
            project="p",
            visible_columns=["summary:loss", "summary:f1_score"],
            hidden_columns=["summary:loss"],
        )
        model = runset._to_model()
        assert model.run_feed.column_visible == {
            "summary:loss": False,
            "summary:f1_score": True,
        }
        assert model.run_feed.column_order == ["summary:f1_score"]

    def test_locked_mode_drops_column_order_only_cols(self):
        """Under lock_columns=True, cols in column_order but not in
        pinned_columns / visible_columns are dropped — locked mode requires
        explicit declaration of what's visible. Layout preference alone is
        not enough."""
        runset = wr.Runset(
            entity="e",
            project="p",
            pinned_columns=["summary:accuracy"],
            visible_columns=["summary:loss"],
            column_order=[
                "summary:accuracy",
                "summary:noise",  # not declared anywhere else
                "summary:loss",
            ],
            lock_columns=True,
        )
        model = runset._to_model()
        # noise is dropped from column_order under locked mode.
        assert model.run_feed.column_order == [
            "summary:accuracy",
            "summary:loss",
        ]
        assert model.run_feed.column_visible == {
            "summary:accuracy": True,
            "summary:loss": True,
        }

    def test_triple_combo_locked_pin_order_hide(self):
        """Full combo under locked mode:
        - pinned col stays (and renders)
        - hidden col strips from column_order entirely
        - column_order-only col (not pinned/visible) drops under locked mode
        Verifies hide and lock-mode precedence rules both apply in one pass."""
        runset = wr.Runset(
            entity="e",
            project="p",
            pinned_columns=["summary:accuracy"],
            hidden_columns=["summary:noise"],
            column_order=[
                "summary:accuracy",
                "summary:noise",  # hidden — drops
                "summary:layout_only",  # not curated, locked → drops
            ],
            lock_columns=True,
        )
        model = runset._to_model()
        assert model.run_feed.column_order == ["summary:accuracy"]
        assert model.run_feed.column_visible == {
            "summary:noise": False,
            "summary:accuracy": True,
        }
        assert model.run_feed.column_pinned == {"summary:accuracy": True}

    def test_triple_combo_permissive_pin_order_hide(self):
        """Full combo under non-locked mode:
        - pinned col stays
        - hidden col strips from column_order
        - column_order-only col (not pinned/visible) is kept (permissive)
        Verifies non-locked mode is permissive about column_order entries."""
        runset = wr.Runset(
            entity="e",
            project="p",
            pinned_columns=["summary:accuracy"],
            hidden_columns=["summary:noise"],
            column_order=[
                "summary:accuracy",
                "summary:noise",  # hidden — drops
                "summary:layout_only",  # not curated, permissive → kept
            ],
        )
        model = runset._to_model()
        assert model.run_feed.column_order == [
            "summary:accuracy",
            "summary:layout_only",
        ]
        assert model.run_feed.column_visible == {
            "summary:noise": False,
            "summary:accuracy": True,
            "summary:layout_only": True,
        }
        assert model.run_feed.column_pinned == {"summary:accuracy": True}

    def test_pinned_col_not_in_column_order_appends(self):
        """A pinned col not listed in column_order gets appended to the wire's
        column_order. The FE anchors it visually to the left via column_pinned;
        the wire position is just metadata for if pinning changes."""
        runset = wr.Runset(
            entity="e",
            project="p",
            pinned_columns=["summary:b"],
            column_order=["summary:a"],
        )
        model = runset._to_model()
        # b appended after a; visual rendering anchors b left via column_pinned.
        assert model.run_feed.column_order == ["summary:a", "summary:b"]
        assert model.run_feed.column_pinned == {"summary:b": True}

    def test_permissive_keeps_column_order_only_cols(self):
        """Without lock_columns, cols in column_order render even if not
        listed in pinned/visible — non-locked mode is permissive."""
        runset = wr.Runset(
            entity="e",
            project="p",
            column_order=["summary:a", "summary:b"],
        )
        model = runset._to_model()
        assert model.run_feed.column_order == ["summary:a", "summary:b"]
        assert model.run_feed.column_visible == {
            "summary:a": True,
            "summary:b": True,
        }

    def test_round_trip_preserves_three_lists(self):
        """Round-trip reflects what the wire ends up rendering, not the
        user's original typed inputs. visible_columns on reload includes
        any col that's True in column_visible (i.e., in column_order and
        not pinned). column_order on reload is the full effective render
        list (explicit order + appended curated cols)."""
        runset = wr.Runset(
            entity="e",
            project="p",
            pinned_columns=["summary:accuracy"],
            visible_columns=["summary:f1_score"],
            hidden_columns=["config:internal_flag"],
            column_order=["summary:accuracy", "summary:loss"],
        )
        model = runset._to_model()
        reconstructed = wr.Runset._from_model(model)

        assert reconstructed.pinned_columns == ["summary:accuracy"]
        # summary:loss came from column_order (not visible_columns) but
        # ends up True in column_visible to match the FE's invariant —
        # so it surfaces in visible_columns on round-trip.
        assert sorted(reconstructed.visible_columns) == sorted(
            ["summary:f1_score", "summary:loss"]
        )
        assert reconstructed.hidden_columns == ["config:internal_flag"]
        # column_order includes the appended f1_score from visible_columns.
        assert reconstructed.column_order == [
            "summary:accuracy",
            "summary:loss",
            "summary:f1_score",
        ]

    def test_duplicates_in_list_fields_are_deduped_on_serialize(self):
        """Duplicate entries in list fields would render duplicate columns;
        _to_model must dedupe while preserving order."""
        runset = wr.Runset(
            entity="e",
            project="p",
            pinned_columns=["summary:a", "summary:a", "summary:b"],
            column_order=["summary:a", "summary:b", "summary:a"],
        )
        model = runset._to_model()

        assert model.run_feed.column_pinned == {
            "summary:a": True,
            "summary:b": True,
        }
        assert model.run_feed.column_order == ["summary:a", "summary:b"]

    def test_column_widths_round_trip(self):
        runset = wr.Runset(
            entity="e",
            project="p",
            column_widths={"summary:accuracy": 200, "summary:loss": 150},
        )
        model = runset._to_model()

        assert model.run_feed.column_widths == {
            "summary:accuracy": 200,
            "summary:loss": 150,
        }

        reconstructed = wr.Runset._from_model(model)
        assert reconstructed.column_widths == {
            "summary:accuracy": 200,
            "summary:loss": 150,
        }

    def test_lock_columns_default_is_none(self):
        """Default permissive — lock_columns left unset is None on the wire."""
        runset = wr.Runset(entity="e", project="p", pinned_columns=["summary:a"])
        model = runset._to_model()
        assert model.run_feed.lock_columns is None

    def test_lock_columns_true_round_trip(self):
        runset = wr.Runset(
            entity="e",
            project="p",
            visible_columns=["summary:a", "summary:b"],
            lock_columns=True,
        )
        model = runset._to_model()
        assert model.run_feed.lock_columns is True

        reconstructed = wr.Runset._from_model(model)
        assert reconstructed.lock_columns is True
        assert reconstructed.visible_columns == ["summary:a", "summary:b"]

    def test_lock_columns_false_round_trip(self):
        """Explicit False is the GM 'pin without losing the rest' case."""
        runset = wr.Runset(
            entity="e",
            project="p",
            pinned_columns=["summary:a"],
            lock_columns=False,
        )
        model = runset._to_model()
        assert model.run_feed.lock_columns is False

        reconstructed = wr.Runset._from_model(model)
        assert reconstructed.lock_columns is False

    def test_from_model_extracts_default_seed_entries(self):
        """Default RunFeed carries {'run:name': False} on the wire; _from_model
        surfaces it as hidden_columns."""
        from wandb_workspaces.reports.v2 import internal

        model = internal.Runset(name="rs")
        assert "run:name" in model.run_feed.column_visible

        runset = wr.Runset._from_model(model)
        assert runset.pinned_columns == []
        assert runset.visible_columns == []
        assert runset.hidden_columns == ["run:name"]

    def test_noop_round_trip_preserves_runfeed_verbatim(self):
        """Loading and re-saving without touching column fields writes the
        stashed RunFeed back verbatim (preserves legacy seed entries)."""
        from wandb_workspaces.reports.v2 import internal

        model = internal.Runset(name="rs")
        assert model.run_feed.column_visible == {"run:name": False}

        runset = wr.Runset._from_model(model)
        re_model = runset._to_model()

        assert re_model.run_feed.column_visible == {"run:name": False}

    def test_from_model_extracts_column_order_only_cols_as_visible(self):
        """If a wire spec has a col in column_order but missing from
        column_visible (e.g. hand-edited or non-canonical spec), _from_model
        should still surface it in visible_columns — column_order is the
        actual render gate."""
        from wandb_workspaces.reports.v2 import internal

        model = internal.Runset(
            name="rs",
            run_feed=internal.RunFeed(
                column_visible={"summary:a": True},  # only a, b missing
                column_order=["summary:a", "summary:b"],  # both render
            ),
        )
        runset = wr.Runset._from_model(model)
        assert sorted(runset.visible_columns) == ["summary:a", "summary:b"]

    def test_round_trip_preserves_non_column_runfeed_fields(self):
        """RunFeed fields the SDK doesn't expose (page_size, only_show_selected)
        survive round-trip via the stash, even when the user changes column
        config after loading."""
        from wandb_workspaces.reports.v2 import internal

        model = internal.Runset(
            name="rs",
            run_feed=internal.RunFeed(page_size=42, only_show_selected=True),
        )
        runset = wr.Runset._from_model(model)
        runset.pinned_columns = ["summary:accuracy"]  # touch a column field
        re_model = runset._to_model()

        assert re_model.run_feed.page_size == 42
        assert re_model.run_feed.only_show_selected is True
        assert re_model.run_feed.column_pinned == {"summary:accuracy": True}

    def test_modified_runfeed_round_trip(self):
        """Loaded runset with curated columns round-trips its column config
        verbatim."""
        from wandb_workspaces.reports.v2 import internal

        model = internal.Runset(
            name="rs",
            run_feed=internal.RunFeed(
                column_visible={"summary:a": True, "summary:b": False},
                column_pinned={"summary:a": True},
                column_order=["summary:a"],
            ),
        )

        runset = wr.Runset._from_model(model)
        re_model = runset._to_model()

        assert re_model.run_feed.column_visible == {
            "summary:a": True,
            "summary:b": False,
        }
        assert re_model.run_feed.column_pinned == {"summary:a": True}

    def test_user_change_after_load_reflected_in_wire(self):
        """After loading, mutating a column field flows through to the wire."""
        from wandb_workspaces.reports.v2 import internal

        model = internal.Runset(name="rs")
        runset = wr.Runset._from_model(model)

        runset.pinned_columns = ["summary:accuracy"]
        re_model = runset._to_model()

        assert re_model.run_feed.column_pinned == {"summary:accuracy": True}

    def test_under_limit_no_warning(self):
        """Below 500 rendered cols emits no warning."""
        from wandb_workspaces.reports.v2.interface import (
            MAX_RUNSET_VISIBLE_COLUMNS,
        )

        cols = [f"summary:m{i}" for i in range(MAX_RUNSET_VISIBLE_COLUMNS - 1)]
        runset = wr.Runset(entity="e", project="p", visible_columns=cols)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            model = runset._to_model()

        assert len(model.run_feed.column_order) == MAX_RUNSET_VISIBLE_COLUMNS - 1

    def test_at_limit_warns_but_does_not_truncate(self):
        """Exactly 500 cols warns (heads-up) but nothing is truncated."""
        from wandb_workspaces.reports.v2.interface import (
            MAX_RUNSET_VISIBLE_COLUMNS,
        )

        cols = [f"summary:m{i}" for i in range(MAX_RUNSET_VISIBLE_COLUMNS)]
        runset = wr.Runset(entity="e", project="p", visible_columns=cols)

        with pytest.warns(UserWarning, match="at the FE display limit"):
            model = runset._to_model()

        assert len(model.run_feed.column_order) == MAX_RUNSET_VISIBLE_COLUMNS
        # All cols intact — at-limit is a warning, not a truncation.
        assert model.run_feed.column_order == cols

    def test_over_limit_warns_but_does_not_truncate(self):
        """Combined visible set above 500 warns but keeps the full set on the
        wire — the FE enforces the display limit, not the SDK."""
        from wandb_workspaces.reports.v2.interface import (
            MAX_RUNSET_VISIBLE_COLUMNS,
        )

        over = MAX_RUNSET_VISIBLE_COLUMNS + 50
        cols = [f"summary:m{i}" for i in range(over)]
        runset = wr.Runset(entity="e", project="p", visible_columns=cols)

        with pytest.warns(UserWarning, match=f"{over} visible columns"):
            model = runset._to_model()

        # All cols stay on the wire — nothing dropped by the SDK.
        assert len(model.run_feed.column_order) == over
        assert model.run_feed.column_order == cols

    def test_over_limit_keeps_all_pinned(self):
        """Over the cap, pinned cols are all preserved (no SDK truncation)."""
        from wandb_workspaces.reports.v2.interface import (
            MAX_RUNSET_VISIBLE_COLUMNS,
        )

        pinned = [f"summary:p{i}" for i in range(10)]
        visible = [f"summary:v{i}" for i in range(MAX_RUNSET_VISIBLE_COLUMNS)]
        runset = wr.Runset(
            entity="e", project="p", pinned_columns=pinned, visible_columns=visible
        )

        with pytest.warns(UserWarning):
            model = runset._to_model()

        # 10 pinned + 500 visible = 510, all retained on the wire.
        assert len(model.run_feed.column_order) == 510
        assert set(model.run_feed.column_pinned.keys()) == set(pinned)
        assert "summary:v499" in model.run_feed.column_order

    def test_hidden_cols_do_not_count_toward_limit(self):
        """Hidden cols are not rendered, so they don't count against the cap.
        499 visible + many hidden should not warn (well under the limit)."""
        from wandb_workspaces.reports.v2.interface import (
            MAX_RUNSET_VISIBLE_COLUMNS,
        )

        visible = [f"summary:v{i}" for i in range(MAX_RUNSET_VISIBLE_COLUMNS - 1)]
        hidden = [f"summary:h{i}" for i in range(100)]
        runset = wr.Runset(
            entity="e",
            project="p",
            visible_columns=visible,
            hidden_columns=hidden,
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            model = runset._to_model()

        assert len(model.run_feed.column_order) == MAX_RUNSET_VISIBLE_COLUMNS - 1


class TestReportSharing:
    """Tests for Report magic link sharing methods."""

    @staticmethod
    def _query_name(query):
        match = re.search(r"\b(?:query|mutation)\s+(\w+)", query)
        return match.group(1) if match else None

    def _make_report(self, monkeypatch):
        """Create a report with a mocked API."""
        monkeypatch.setattr(wr.interface, "_get_api", lambda: self._api)
        report = wr.Report(project="proj", entity="ent")
        report.id = "dummy-id"
        return report

    def _make_unsaved_report(self, monkeypatch):
        """Create a report that has not been saved (no id)."""

        class _Api:
            default_entity = "ent"

        self._api = _Api()
        monkeypatch.setattr(wr.interface, "_get_api", lambda: self._api)
        return wr.Report(project="proj", entity="ent")

    def test_enable_share_link(self, monkeypatch):
        """enable_share_link creates a PUBLIC access token and returns the URL."""
        captured = {}

        class _ServiceApi:
            app_url = "https://wandb.ai/"

            def execute_graphql(self, query, *, variables):
                if TestReportSharing._query_name(query) == "ViewAccessTokens":
                    return {"view": {"accessTokens": []}}
                if TestReportSharing._query_name(query) == "createAccessToken":
                    captured["variables"] = variables
                    return {
                        "createAccessToken": {
                            "accessToken": {"token": "tok_abc123", "type": "PUBLIC"}
                        }
                    }
                raise AssertionError(f"Unexpected query: {query}")

        class _Api:
            default_entity = "ent"

            def __init__(self):
                self._service_api = _ServiceApi()

        self._api = _Api()
        report = self._make_report(monkeypatch)

        url = report.enable_share_link()
        assert "accessToken=tok_abc123" in url
        assert captured["variables"]["viewId"] == "dummy-id"
        assert captured["variables"]["projects"] == [
            {"entityName": "ent", "projectName": "proj"}
        ]

    def test_enable_share_link_includes_cross_project_runsets(self, monkeypatch):
        """Share links include deduplicated runset projects, including nested grids."""
        captured = {}

        class _ServiceApi:
            app_url = "https://wandb.ai/"

            def execute_graphql(self, query, *, variables):
                if TestReportSharing._query_name(query) == "ViewAccessTokens":
                    return {"view": {"accessTokens": []}}
                if TestReportSharing._query_name(query) == "createAccessToken":
                    captured["variables"] = variables
                    return {
                        "createAccessToken": {
                            "accessToken": {"token": "tok_xproj", "type": "PUBLIC"}
                        }
                    }
                raise AssertionError(f"Unexpected query: {query}")

        class _Api:
            default_entity = "ent"

            def __init__(self):
                self._service_api = _ServiceApi()

        self._api = _Api()
        report = self._make_report(monkeypatch)
        report.blocks = [
            wr.PanelGrid(
                runsets=[
                    wr.Runset(entity="ent", project="proj"),
                    wr.Runset(entity="other-ent", project="other-proj"),
                    wr.Runset(entity="other-ent", project="other-proj"),
                    wr.Runset(),
                ]
            ),
            wr.H1(
                text="Collapsed",
                collapsed_blocks=[
                    wr.PanelGrid(
                        runsets=[wr.Runset(entity="nested-ent", project="nested-proj")]
                    )
                ],
            ),
        ]

        report.enable_share_link()

        assert captured["variables"]["projects"] == [
            {"entityName": "ent", "projectName": "proj"},
            {"entityName": "other-ent", "projectName": "other-proj"},
            {"entityName": "nested-ent", "projectName": "nested-proj"},
        ]

    def test_enable_share_link_refreshes_existing_token_scope(self, monkeypatch):
        """enable_share_link refreshes the returned token when its scope changed."""
        updated = []

        class _ServiceApi:
            app_url = "https://wandb.ai/"

            def execute_graphql(self, query, *, variables):
                query_name = TestReportSharing._query_name(query)
                if query_name == "ViewAccessTokens":
                    return {
                        "view": {
                            "accessTokens": [
                                {
                                    "token": "existing_tok",
                                    "type": "PUBLIC",
                                    "revokedAt": None,
                                    "projects": [],
                                },
                                {
                                    "token": "another_tok",
                                    "type": "PUBLIC",
                                    "revokedAt": None,
                                    "projects": [],
                                },
                            ]
                        }
                    }
                if query_name == "updateAccessTokenProjects":
                    updated.append(variables)
                    return {"updateAccessTokenProjects": {"success": True}}
                raise AssertionError(f"Unexpected query: {query}")

        class _Api:
            default_entity = "ent"

            def __init__(self):
                self._service_api = _ServiceApi()

        self._api = _Api()
        report = self._make_report(monkeypatch)

        url = report.enable_share_link()
        assert "accessToken=existing_tok" in url
        assert updated == [
            {
                "token": "existing_tok",
                "projects": [{"entityName": "ent", "projectName": "proj"}],
            }
        ]

    def test_enable_share_link_skips_update_when_scope_matches(self, monkeypatch):
        """enable_share_link avoids a mutation when the existing scope is current."""

        class _ServiceApi:
            app_url = "https://wandb.ai/"

            def execute_graphql(self, query, *, variables):
                if TestReportSharing._query_name(query) == "ViewAccessTokens":
                    return {
                        "view": {
                            "accessTokens": [
                                {
                                    "token": "existing_tok",
                                    "type": "PUBLIC",
                                    "revokedAt": None,
                                    "projects": [
                                        {
                                            "entityName": "other-ent",
                                            "name": "other-proj",
                                        },
                                        {"entityName": "ent", "name": "proj"},
                                    ],
                                }
                            ]
                        }
                    }
                raise AssertionError(f"Unexpected query: {query}")

        class _Api:
            default_entity = "ent"

            def __init__(self):
                self._service_api = _ServiceApi()

        self._api = _Api()
        report = self._make_report(monkeypatch)
        report.blocks = [
            wr.PanelGrid(runsets=[wr.Runset(entity="other-ent", project="other-proj")])
        ]

        url = report.enable_share_link()

        assert "accessToken=existing_tok" in url

    def test_enable_share_link_raises_when_existing_token_refresh_fails(
        self, monkeypatch
    ):
        """enable_share_link reports a failed existing-token scope update."""

        class _ServiceApi:
            app_url = "https://wandb.ai/"

            def execute_graphql(self, query, *, variables):
                query_name = TestReportSharing._query_name(query)
                if query_name == "ViewAccessTokens":
                    return {
                        "view": {
                            "accessTokens": [
                                {
                                    "token": "existing_tok",
                                    "type": "PUBLIC",
                                    "revokedAt": None,
                                    "projects": [],
                                }
                            ]
                        }
                    }
                if query_name == "updateAccessTokenProjects":
                    return {"updateAccessTokenProjects": {"success": False}}
                raise AssertionError(f"Unexpected query: {query}")

        class _Api:
            default_entity = "ent"

            def __init__(self):
                self._service_api = _ServiceApi()

        self._api = _Api()
        report = self._make_report(monkeypatch)

        with pytest.raises(
            RuntimeError, match="failed to update access token projects"
        ):
            report.enable_share_link()

    def test_enable_share_link_raises_without_id(self, monkeypatch):
        """enable_share_link raises ValueError if report has no id."""
        report = self._make_unsaved_report(monkeypatch)
        with pytest.raises(ValueError):
            report.enable_share_link()

    def test_disable_share_link(self, monkeypatch):
        """disable_share_link revokes the active PUBLIC token."""
        captured = {}

        class _ServiceApi:
            def execute_graphql(self, query, *, variables):
                if TestReportSharing._query_name(query) == "ViewAccessTokens":
                    return {
                        "view": {
                            "accessTokens": [
                                {
                                    "token": "tok_to_revoke",
                                    "type": "PUBLIC",
                                    "revokedAt": None,
                                }
                            ]
                        }
                    }
                if TestReportSharing._query_name(query) == "revokeAccessToken":
                    captured["variables"] = variables
                    return {"revokeAccessToken": {"success": True}}
                raise AssertionError(f"Unexpected query: {query}")

        class _Api:
            default_entity = "ent"

            def __init__(self):
                self._service_api = _ServiceApi()

        self._api = _Api()
        report = self._make_report(monkeypatch)

        assert report.disable_share_link() is True
        assert captured["variables"]["token"] == "tok_to_revoke"

    def test_disable_share_link_revokes_all_tokens(self, monkeypatch):
        """disable_share_link revokes all active PUBLIC tokens."""
        revoked = []

        class _ServiceApi:
            def execute_graphql(self, query, *, variables):
                if TestReportSharing._query_name(query) == "ViewAccessTokens":
                    return {
                        "view": {
                            "accessTokens": [
                                {"token": "tok_1", "type": "PUBLIC", "revokedAt": None},
                                {"token": "tok_2", "type": "PUBLIC", "revokedAt": None},
                            ]
                        }
                    }
                if TestReportSharing._query_name(query) == "revokeAccessToken":
                    revoked.append(variables["token"])
                    return {"revokeAccessToken": {"success": True}}
                raise AssertionError(f"Unexpected query: {query}")

        class _Api:
            default_entity = "ent"

            def __init__(self):
                self._service_api = _ServiceApi()

        self._api = _Api()
        report = self._make_report(monkeypatch)

        assert report.disable_share_link() is True
        assert revoked == ["tok_1", "tok_2"]

    def test_disable_share_link_no_active_link(self, monkeypatch):
        """disable_share_link returns False when no active link exists."""

        class _ServiceApi:
            def execute_graphql(self, query, *, variables):
                return {"view": {"accessTokens": []}}

        class _Api:
            default_entity = "ent"

            def __init__(self):
                self._service_api = _ServiceApi()

        self._api = _Api()
        report = self._make_report(monkeypatch)

        assert report.disable_share_link() is False

    def test_disable_share_link_raises_without_id(self, monkeypatch):
        """disable_share_link raises ValueError if report has no id."""
        report = self._make_unsaved_report(monkeypatch)
        with pytest.raises(ValueError):
            report.disable_share_link()

    def test_get_share_url(self, monkeypatch):
        """get_share_url returns the magic link URL when active."""

        class _ServiceApi:
            app_url = "https://wandb.ai/"

            def execute_graphql(self, query, *, variables):
                return {
                    "view": {
                        "accessTokens": [
                            {"token": "prop_tok", "type": "PUBLIC", "revokedAt": None}
                        ]
                    }
                }

        class _Api:
            default_entity = "ent"

            def __init__(self):
                self._service_api = _ServiceApi()

        self._api = _Api()
        report = self._make_report(monkeypatch)

        url = report.get_share_url()
        assert url is not None
        assert "accessToken=prop_tok" in url

    def test_get_share_url_none_when_no_link(self, monkeypatch):
        """get_share_url returns None when no active share link exists."""

        class _ServiceApi:
            def execute_graphql(self, query, *, variables):
                return {"view": {"accessTokens": []}}

        class _Api:
            default_entity = "ent"

            def __init__(self):
                self._service_api = _ServiceApi()

        self._api = _Api()
        report = self._make_report(monkeypatch)

        assert report.get_share_url() is None

    def test_get_share_url_raises_without_id(self, monkeypatch):
        """get_share_url raises ValueError if report has no id."""
        report = self._make_unsaved_report(monkeypatch)
        with pytest.raises(ValueError):
            report.get_share_url()

    def test_get_share_url_none_when_view_is_null(self, monkeypatch):
        """get_share_url returns None when the API returns view: null."""

        class _ServiceApi:
            def execute_graphql(self, query, *, variables):
                return {"view": None}

        class _Api:
            default_entity = "ent"

            def __init__(self):
                self._service_api = _ServiceApi()

        self._api = _Api()
        report = self._make_report(monkeypatch)

        assert report.get_share_url() is None


def _report_viewspec_dict(blocks, **overrides):
    """Build a minimal report viewspec dict with the given raw blocks."""
    spec = {
        "id": "test-report-id",
        "name": "test-report",
        "displayName": "Untitled Report",
        "description": "",
        "project": {"name": "test-project", "entityName": "test-entity"},
        "spec": {
            "version": 5,
            "panelSettings": {},
            "blocks": blocks,
            "width": "readable",
            "authors": [],
            "discussionThreads": [],
        },
    }
    spec.update(overrides)
    return spec


# A single empty paragraph: the spec an empty report created in the UI has.
_SENTINEL_PARAGRAPH = {"type": "paragraph", "children": [{"text": ""}]}


class TestReportFromModelSentinelStripping:
    """`_from_model` strips the sentinel paragraphs that `_to_model` adds.

    `_to_model` pads with a leading and a trailing sentinel, and pads an empty
    report with two, so SDK-written reports always have at least two blocks.
    Reports created in the UI do not -- an empty one has exactly one sentinel,
    which used to raise IndexError here (WB-38722).
    """

    def _load(self, blocks):
        from wandb_workspaces.reports.v2 import internal

        model = internal.ReportViewspec.model_validate(_report_viewspec_dict(blocks))
        return wr.Report._from_model(model)

    def test_single_sentinel_paragraph_loads(self):
        """An empty UI-created report loads to a report with no blocks."""
        report = self._load([_SENTINEL_PARAGRAPH])
        assert report.blocks == []

    def test_no_blocks_loads(self):
        """A spec with an empty block list loads to a report with no blocks."""
        report = self._load([])
        assert report.blocks == []

    def test_sentinels_stripped_around_content(self):
        """Only the sentinels are stripped; the content between them survives."""
        report = self._load(
            [
                _SENTINEL_PARAGRAPH,
                {"type": "heading", "level": 1, "children": [{"text": "Title"}]},
                _SENTINEL_PARAGRAPH,
            ]
        )
        assert len(report.blocks) == 1
        assert isinstance(report.blocks[0], wr.H1)
        assert report.blocks[0].text == "Title"

    def test_single_content_block_survives(self):
        """A lone non-sentinel block must not be stripped by either guard."""
        report = self._load(
            [{"type": "heading", "level": 1, "children": [{"text": "Only"}]}]
        )
        assert len(report.blocks) == 1
        assert report.blocks[0].text == "Only"

    def test_paragraph_with_text_is_not_a_sentinel(self):
        """A paragraph with actual text is content, not padding."""
        report = self._load(
            [{"type": "paragraph", "children": [{"text": "real text"}]}]
        )
        assert len(report.blocks) == 1
        assert isinstance(report.blocks[0], wr.P)
        assert report.blocks[0].text == "real text"

    def test_empty_report_round_trips(self):
        """An empty UI-created report survives load -> save without raising."""
        from wandb_workspaces.reports.v2 import internal

        report = self._load([_SENTINEL_PARAGRAPH])
        model = report._to_model()

        # `_to_model` re-pads an empty report with two sentinels, so the result
        # loads again cleanly.
        assert model.spec.blocks == [internal.Paragraph(), internal.Paragraph()]
        assert wr.Report._from_model(model).blocks == []

    def test_from_url_loads_empty_report(self, monkeypatch):
        """The `from_url` entry point handles an empty UI-created report."""
        monkeypatch.setattr(
            wr.interface,
            "_url_to_viewspec",
            lambda url: _report_viewspec_dict([_SENTINEL_PARAGRAPH]),
        )

        report = wr.Report.from_url(
            "https://wandb.ai/test-entity/test-project/reports/x"
        )
        assert report.blocks == []
        assert report.title == "Untitled Report"
