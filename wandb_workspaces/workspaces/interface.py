"""Python library for programmatically working with W&B Workspace API.

```python
# How to import
import wandb_workspaces.workspaces as ws
import wandb_workspaces.reports.v2 as wr

# Example of creating a workspace
ws.Workspace(
    name="Example W&B Workspace",
    entity="entity", # entity that owns the workspace
    project="project", # project that the workspace is associated with
    sections=[
        ws.Section(
            name="Validation Metrics",
            panels=[
                wr.LinePlot(x="Step", y=["val_loss"]),
                wr.BarPlot(metrics=["val_accuracy"]),
                wr.ScalarChart(metric="f1_score", groupby_aggfunc="mean"),
            ],
            is_open=True,
        ),
    ],
)
workspace.save()
```
"""

import base64
import copy
import dataclasses
import logging
from typing import (
    Any,
    Dict,
    Iterable,
    Literal,
    Optional,
    Tuple,
    Type,
    TypeVar,
    Union,
    cast,
)
from typing import List as LList
from typing import NamedTuple, Set
from urllib.parse import urlparse, urlunparse

import wandb
from annotated_types import Annotated, Ge
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    PositiveInt,
    ValidationError,
    model_validator,
)
from pydantic.dataclasses import dataclass

from wandb_workspaces.reports.v2.interface import PanelTypes, _lookup_panel
from wandb_workspaces.reports.v2.internal import TooltipNumberOfRuns, _generate_name
from wandb_workspaces.utils.validators import parse_view_url, validate_no_emoji

from .. import expr
from . import (
    _api,
    _assignments,
    _contract,
    _modern_settings,
    _spec_edits,
    _spec_tree,
    _view_names,
    internal,
)
from .errors import ViewSpecConflictError
from ._run_color_groups import (
    RUN_COLOR_GROUP_KEY_PREFIX,
    GroupPath,
    build_run_color_group_key,
    group_path_key_from_segments,
    parse_run_color_group_key,
)


def _encode_run_gid(slug: str, project: str, entity: str) -> str:
    """Encode a run slug into the GraphQL Relay GID form the viewspec stores.

    The W&B app's viewspec stores pinned/baseline runs as base64-encoded
    `Run:v1:<slug>:<project>:<entity>` GIDs (see `gorilla.RunID`). The SDK
    accepts the user-friendly slug (the value of `wandb.Run.id`) and encodes
    here at the serialization boundary, so users never see the GID form.

    If the input already looks like a v1 Run GID, it's passed through
    unchanged so users with pre-existing GID values aren't broken.
    """
    if _decode_run_gid(slug) != slug:
        return slug
    payload = f"Run:v1:{slug}:{project}:{entity}".encode("utf-8")
    return base64.b64encode(payload).decode("ascii")


def _decode_run_gid(value: Optional[str]) -> Optional[str]:
    """Inverse of `_encode_run_gid`: extract the slug from a v1 Run GID.

    Non-GID inputs (already-decoded slugs, garbage strings) are returned
    unchanged so the read path is forgiving across spec format transitions.
    """
    if not value:
        return value
    try:
        decoded = base64.b64decode(value, validate=True).decode("utf-8")
    except Exception:
        return value
    parts = decoded.split(":")
    if len(parts) >= 5 and parts[0] in ("Run", "BucketType") and parts[1] == "v1":
        return ":".join(parts[2:-2])
    return value


def _decode_run_gid_parts(value: Optional[str]):
    """Inverse of `_encode_run_gid` returning the `(slug, project, entity)`
    triple, or `None` if `value` isn't a v1 Run GID.

    Mirrors `_decode_run_gid` but exposes all three parts so the read path
    in `_from_model` can decide whether a pin is same-project (decode back
    to a bare slug, for back-compat) or cross-project (decode to a `RunRef`).
    """
    if not value:
        return None
    try:
        decoded = base64.b64decode(value, validate=True).decode("utf-8")
    except Exception:
        return None
    parts = decoded.split(":")
    if len(parts) >= 5 and parts[0] in ("Run", "BucketType") and parts[1] == "v1":
        slug = ":".join(parts[2:-2])
        project = parts[-2]
        entity = parts[-1]
        return (slug, project, entity)
    return None


__all__ = [
    "SectionLayoutSettings",
    "SectionPanelSettings",
    "Section",
    "WorkspaceSettings",
    "RunSettings",
    "RunsetSettings",
    "RunRef",
    "GroupPath",
    "Workspace",
    "ViewSpecConflictError",
]

dataclass_config = ConfigDict(validate_assignment=True, extra="forbid")

logger = logging.getLogger(__name__)

# The app keeps the section that holds hidden panels last in every workspace.
HIDDEN_PANELS = "Hidden Panels"

# What a panel's `layout` dumps as when nobody set one. The app strips layout
# from workspace panels on load, so a save does not write this default.
DEFAULT_PANEL_LAYOUT = internal.Layout().model_dump(by_alias=True)

# Where each scalar field of the public objects lands in the spec, for the
# fields the user assigned (see _assignments): those are written whether or
# not their value moved, so a default the stored spec lacks is written when
# asked for. Paths are relative to the owner's node: the workspace root, a
# section, the run set. List and dict fields are left to the comparison, as
# their default is empty.
_WORKSPACE_LINE_PLOT = ("section", _modern_settings.WORKSPACE_BLOCK, "linePlot")
_WORKSPACE_SETTING_PATHS: Dict[str, Tuple[Tuple[Any, ...], ...]] = {
    "x_axis": (_WORKSPACE_LINE_PLOT + ("xAxis",),),
    "x_min": (_WORKSPACE_LINE_PLOT + ("xAxisMin",),),
    "x_max": (_WORKSPACE_LINE_PLOT + ("xAxisMax",),),
    "smoothing_type": (_WORKSPACE_LINE_PLOT + ("smoothingType",),),
    "smoothing_weight": (_WORKSPACE_LINE_PLOT + ("smoothingWeight",),),
    "ignore_outliers": (_WORKSPACE_LINE_PLOT + ("excludeOutliers",),),
    "remove_legends_from_panels": (_WORKSPACE_LINE_PLOT + ("showLegend",),),
    "tooltip_number_of_runs": (_WORKSPACE_LINE_PLOT + ("tooltipNumberOfRuns",),),
    "tooltip_color_run_names": (_WORKSPACE_LINE_PLOT + ("colorRunNames",),),
    "max_runs": (_WORKSPACE_LINE_PLOT + ("maxRuns",),),
    "point_visualization_method": (
        _WORKSPACE_LINE_PLOT + ("pointVisualizationMethod",),
    ),
    "sort_panels_alphabetically": (
        ("section", _modern_settings.WORKSPACE_BLOCK, "sortAlphabetically"),
        ("section", "panelBankConfig", "settings", "sortAlphabetically"),
    ),
    "group_by_prefix": (
        ("section", _modern_settings.WORKSPACE_BLOCK, "autoOrganizePrefix"),
        ("section", "panelBankConfig", "settings", "autoOrganizePrefix"),
    ),
}
_SECTION_PATHS: Dict[str, Tuple[Tuple[Any, ...], ...]] = {
    "name": (("name",),),
    "is_open": (("isOpen",),),
    "pinned": (("pinned",),),
}
_SECTION_LAYOUT_PATHS: Dict[str, Tuple[Tuple[Any, ...], ...]] = {
    "columns": (("flowConfig", "columnsPerPage"),),
    "rows": (("flowConfig", "rowsPerPage"),),
}
_SECTION_LINE_PLOT = (_modern_settings.SECTION_BLOCK, "linePlot")
_SECTION_PANEL_SETTING_PATHS: Dict[str, Tuple[Tuple[Any, ...], ...]] = {
    "x_axis": (_SECTION_LINE_PLOT + ("xAxis",),),
    "x_min": (_SECTION_LINE_PLOT + ("xAxisMin",),),
    "x_max": (_SECTION_LINE_PLOT + ("xAxisMax",),),
    "smoothing_type": (_SECTION_LINE_PLOT + ("smoothingType",),),
    "smoothing_weight": (_SECTION_LINE_PLOT + ("smoothingWeight",),),
}
_RUNSET_PATHS: Dict[str, Tuple[Tuple[Any, ...], ...]] = {
    "query": (("search", "query"),),
    "regex_query": (("search", "isRegex"),),
    "baseline_run": (("baselineRunId",),),
}


def _forced(
    obj: Any, table: Dict[str, Tuple[Tuple[Any, ...], ...]], whole: bool = False
) -> LList[Tuple[Any, ...]]:
    """The spec paths of the fields assigned on `obj`, per `table`; all of
    them when `whole` (the object itself was assigned)."""
    names = table.keys() if whole else _assignments.assigned(obj)
    return [path for name in names for path in table.get(name, ())]


def _with_unique_id(node: dict, emitted: Set[str]) -> dict:
    """`node` with an `__id__` no other section or panel of this save has:
    a copied section or panel, or one listed twice, would otherwise share
    its original's id, and the app and the overlay key on it."""
    node_id = node.get("__id__")
    if isinstance(node_id, str) and node_id:
        if node_id in emitted:
            node = {**node, "__id__": _generate_name()}
        emitted.add(node["__id__"])
    return node


class _Pieces(NamedTuple):
    """The rebuilt spec, sliced into what each owner describes. `root` is
    the spec without its sections and run sets; `sections` pairs each
    section as the save orders them (Hidden Panels last) with its owner,
    its dump without panels, and its panels' dumps, the owner being None
    for the Hidden Panels section a new workspace gets; `run_set` is the
    first run set."""

    root: dict
    sections: LList[Tuple[Optional["Section"], dict, LList[dict]]]
    run_set: dict


SettingsModel = TypeVar("SettingsModel", bound=BaseModel)


def _read_settings(
    model_cls: Type[SettingsModel], legacy: dict, fallback: SettingsModel
) -> SettingsModel:
    """`legacy`, a settings block in the legacy shape, as `model_cls`. A value
    the model cannot read (a setting the SDK has no attribute for, stored in
    a shape it does not expect) keeps the SDK from showing the settings, not
    from loading the workspace: the save leaves them as stored anyway."""
    try:
        return model_cls.model_validate(legacy)
    except ValidationError as e:
        paths = [tuple(err["loc"]) for err in e.errors()]
        wandb.termwarn(
            f"Could not read {len(paths)} workspace setting(s) "
            f"({_spec_edits.format_paths(paths)}); showing defaults for them. "
            "They are kept as stored on save."
        )
        return fallback


def _workspace_settings_from_legacy(
    legacy: Dict[str, Any], **extra: Any
) -> "WorkspaceSettings":
    """The `WorkspaceSettings` a legacy `settings` block describes: the keys
    the SDK models, read with the app's defaults for the ones it lacks. A
    value the settings object cannot take (a setting stored in a shape it
    does not expect) keeps the SDK from showing the settings, not from
    loading the workspace: the save leaves them as stored anyway. `extra`
    is the fields that come from elsewhere in the spec."""
    x_axis = expr._convert_be_to_fe_metric_name(legacy.get("xAxis", "_step"))
    point_viz_method: Literal["bucketing", "downsampling"]
    pvm = legacy.get("pointVisualizationMethod")
    if pvm in ("bucketing-gorilla", None):
        point_viz_method = "bucketing"
    elif pvm == "sampling":
        point_viz_method = "downsampling"
    else:
        # A value the SDK does not know, like the neighbouring settings: show
        # the default and leave it as stored.
        wandb.termwarn(
            f"Could not read the workspace setting pointVisualizationMethod={pvm!r}; "
            "showing the default for it. It is kept as stored on save."
        )
        point_viz_method = "bucketing"
    values = dict(
        x_axis=x_axis,
        x_min=legacy.get("xAxisMin"),
        x_max=legacy.get("xAxisMax"),
        smoothing_type=legacy.get("smoothingType", "exponential"),
        smoothing_weight=legacy.get("smoothingWeight", 0),
        ignore_outliers=legacy.get("ignoreOutliers", False),
        remove_legends_from_panels=legacy.get("suppressLegends") is not None,
        tooltip_number_of_runs=legacy.get("tooltipNumberOfRuns") or "default",
        tooltip_color_run_names=legacy.get("colorRunNames") is None,
        max_runs=legacy.get("maxRuns") or 10,
        point_visualization_method=point_viz_method,
        **extra,
    )
    try:
        return WorkspaceSettings(**values)
    except ValidationError as e:
        paths = [tuple(err["loc"]) for err in e.errors()]
        wandb.termwarn(
            f"Could not read {len(paths)} workspace setting(s) "
            f"({_spec_edits.format_paths(paths)}); showing defaults for them. "
            "They are kept as stored on save."
        )
        return WorkspaceSettings(**extra)


def _key_to_string(key: expr.Key) -> str:
    return f"{key.section}:{key.name}"


def _groupby_to_key(group: expr.MetricType) -> expr.Key:
    key = group.to_key()
    group_str = key.name if key.section == "run" else f"{key.section}.{key.name}"
    return expr.groupby_str_to_key(group_str)


def _groupby_from_key(key: expr.Key) -> expr.MetricType:
    if key.section == "config":
        path = ".".join(part for part in key.name.split(".") if part != "value")
        config = expr.Config(path)
        if _groupby_to_key(config) == key:
            return config
    return expr.BaseMetric.from_key(key)


def _group_color_path_segments(path: object) -> Optional[Tuple[Any, ...]]:
    if isinstance(path, str):
        return (path,)
    if isinstance(path, GroupPath):
        return path.segments
    return None


def _serialize_group_colors(
    group_colors: Dict[object, object],
    groupby: LList[expr.MetricType],
    runset_id: str,
) -> Dict[str, str]:
    if not group_colors:
        return {}

    if len(groupby) == 0:
        wandb.termwarn(
            "Omitting group_colors because runset_settings.groupby is empty."
        )
        return {}

    group_keys = [_key_to_string(_groupby_to_key(group)) for group in groupby]
    serialized: Dict[str, str] = {}
    seen_paths: set[Tuple[str, ...]] = set()

    for raw_path, raw_color in group_colors.items():
        segments = _group_color_path_segments(raw_path)
        if segments is None:
            wandb.termwarn(
                f"Omitting group color for unsupported path key {raw_path!r}; "
                "use a string or ws.GroupPath(...)."
            )
            continue
        if len(segments) == 0:
            wandb.termwarn("Omitting group color for empty GroupPath().")
            continue
        if not all(isinstance(segment, str) for segment in segments):
            wandb.termwarn(
                f"Omitting group color for path {raw_path!r}; "
                "all group path segments must be strings."
            )
            continue
        if len(segments) > len(group_keys):
            wandb.termwarn(
                f"Omitting group color for path {raw_path!r}; depth "
                f"{len(segments)} exceeds groupby depth {len(group_keys)}."
            )
            continue
        if not isinstance(raw_color, str):
            wandb.termwarn(
                f"Omitting group color for path {raw_path!r}; color must be a string."
            )
            continue

        normalized_segments = tuple(segments)
        if normalized_segments in seen_paths:
            wandb.termwarn(
                f"Omitting duplicate group color for path {raw_path!r}; "
                "the first color for this path was kept."
            )
            continue

        seen_paths.add(normalized_segments)
        path_entries = [
            {"kind": "group", "key": group_keys[index], "value": segment}
            for index, segment in enumerate(normalized_segments)
        ]
        serialized[build_run_color_group_key(runset_id, path_entries)] = raw_color

    return serialized


def _deserialize_group_color(
    key: str,
    color: object,
    runset_id: str,
    groupby: LList[expr.Key],
) -> Optional[Tuple[object, str]]:
    parsed = parse_run_color_group_key(key)
    if parsed is None:
        return None
    if parsed["runset_id"] != runset_id:
        return None
    if not isinstance(color, str):
        return None

    path = parsed["path"]
    if len(path) == 0 or len(path) > len(groupby):
        return None

    group_keys = [_key_to_string(group) for group in groupby]
    segments = []
    for index, entry in enumerate(path):
        if entry["key"] != group_keys[index]:
            return None
        value = entry["value"]
        if not isinstance(value, str):
            return None
        segments.append(value)

    return group_path_key_from_segments(tuple(segments)), color


# RunRef is a pure data container with no validation requirements, so we use
# the stdlib `dataclasses.dataclass` (frozen) rather than `pydantic.dataclasses`.
# Pydantic v2 supports stdlib dataclasses transparently as field types, and
# this avoids a benign-but-noisy pydantic warning that fires when a frozen
# pydantic dataclass appears inside a Union[...] field annotation.
@dataclasses.dataclass(frozen=True)
class RunRef:
    """Typed reference to a W&B run, optionally in another (entity, project).

    Use for cross-project pinned and baseline runs, where a bare slug can't
    disambiguate which project the run lives in. When `entity` or `project`
    are `None`, they fall back to the enclosing workspace's own values at
    serialization time.

    Attributes:
        slug (str): The run's slug (the value of `wandb.Run.id`, also the
            last path segment of a run URL). For example, `"abc1234"`.
        entity (Optional[str]): The owning entity of the referenced run.
            `None` means "same as the workspace's entity".
        project (Optional[str]): The project the referenced run lives in.
            `None` means "same as the workspace's project".

    Example:
        ```python
        # Cross-project, fully specified
        ws.RunRef("abc1234", entity="other-team", project="other-project")

        # Same project (entity / project default to the workspace's own)
        ws.RunRef("abc1234")
        ```
    """

    slug: str
    entity: Optional[str] = None
    project: Optional[str] = None


def _resolve_run_ref(
    value: Union[str, RunRef],
    workspace_entity: str,
    workspace_project: str,
):
    """Normalize a user-supplied run reference to `(slug, entity, project)`.

    Accepted input forms:
    - `RunRef(slug, entity=None, project=None)` — `None` fields fall back
      to the workspace's own `(entity, project)`.
    - `"entity/project/slug"` slash-form string — split into 3 non-empty
      parts; anything else raises `ValueError`.
    - bare slug `"abc1234"` — paired with the workspace's own
      `(entity, project)`.

    Pre-encoded `Run:v1:` GID strings pass through unchanged; the wire
    encoder detects them and short-circuits to avoid double-encoding.
    """
    if isinstance(value, RunRef):
        return (
            value.slug,
            value.entity if value.entity is not None else workspace_entity,
            value.project if value.project is not None else workspace_project,
        )
    if not isinstance(value, str):
        raise TypeError(
            f"Run reference must be str or RunRef, got {type(value).__name__}"
        )
    # Pre-encoded GID: `_encode_run_gid` will detect and passthrough,
    # so we don't need to parse the embedded entity/project here.
    if _decode_run_gid(value) != value:
        return (value, workspace_entity, workspace_project)
    if "/" in value:
        parts = value.split("/")
        if len(parts) != 3 or not all(parts):
            raise ValueError(
                f"Cross-project run reference {value!r} must be of the form "
                "'entity/project/slug' with three non-empty parts."
            )
        entity, project, slug = parts
        return (slug, entity, project)
    return (value, workspace_entity, workspace_project)


def _encode_pin(
    value: Union[str, RunRef], workspace_entity: str, workspace_project: str
) -> str:
    """Encode a single user-supplied pin into the wire-format GID."""
    slug, entity, project = _resolve_run_ref(value, workspace_entity, workspace_project)
    return _encode_run_gid(slug, project, entity)


def _format_decoded_pin(
    value: Optional[str],
    workspace_entity: str,
    workspace_project: str,
):
    """Convert a wire-format GID into the user-facing pin shape.

    Returns:
    - The bare slug string when the decoded `(entity, project)` matches
      the workspace's own — preserving zero back-compat break for the
      same-project case.
    - A `RunRef(slug, entity, project)` when the pin lives in a different
      `(entity, project)`.
    - `value` unchanged if it isn't a v1 Run GID (forgiving for legacy or
      non-encoded values that may exist in older specs).
    """
    parts = _decode_run_gid_parts(value)
    if parts is None:
        return value
    slug, project, entity = parts
    if entity == workspace_entity and project == workspace_project:
        return slug
    return RunRef(slug=slug, entity=entity, project=project)


def _canonicalize_pin(value):
    """Canonical `(slug, entity_or_None, project_or_None)` for the
    baseline-dedupe check in `RunsetSettings.ensure_baseline_pinned`.

    Bare-slug strings canonicalize with `None` for entity/project because
    the workspace's defaults aren't visible at validator time. That's fine
    because two bare-slug entries are still equal iff their slugs are
    equal, which is the only thing the dedupe needs to detect.
    """
    if isinstance(value, RunRef):
        return (value.slug, value.entity, value.project)
    if isinstance(value, str):
        parts = _decode_run_gid_parts(value)
        if parts is not None:
            slug, project, entity = parts
            return (slug, entity, project)
        if "/" in value:
            split = value.split("/")
            if len(split) == 3 and all(split):
                entity, project, slug = split
                return (slug, entity, project)
    return (value, None, None)


def _is_internal(k):
    return k.startswith("_")


def _should_show(v):
    """This is a workaround because BaseMetric.__eq__ returns FilterExpr."""
    if isinstance(v, Iterable) and not isinstance(v, str):
        return any(_should_show(x) for x in v)
    if isinstance(v, expr.BaseMetric):
        return True
    return False


@dataclass(config=dataclass_config, repr=False)
class Base:
    def __repr__(self):
        fields = (
            f"{k}={v!r}"
            for k, v in self.__dict__.items()
            if (not _is_internal(k)) or (_should_show(v))
        )
        fields_str = ", ".join(fields)
        return f"{self.__class__.__name__}({fields_str})"

    def __rich_repr__(self):
        for k, v in self.__dict__.items():
            if (not _is_internal(k)) or (_should_show(v)):
                yield k, v

    @property
    def _model(self):
        return self._to_model()

    @property
    def _spec(self):
        return self._model.model_dump(by_alias=True, exclude_none=True)


@_assignments.tracked
@dataclass(config=dataclass_config, repr=False)
class SectionLayoutSettings(Base):
    """Panel layout settings for a section, typically seen at the
    top right of the section of the W&B App Workspace UI.

    Attributes:
        columns (int): The number of columns in the layout. Default is 3.
        rows (int): The number of rows in the layout. Default is 2.
    """

    columns: int = 3
    rows: int = 2

    _assigned: Set[str] = _assignments.tracking_field()

    @classmethod
    def _from_model(cls, model: internal.FlowConfig):
        return cls(
            columns=model.columns_per_page,
            rows=model.rows_per_page,
        )

    def _to_model(self):
        return internal.FlowConfig(
            snap_to_columns=True,
            columns_per_page=self.columns,
            rows_per_page=self.rows,
        )


@_assignments.tracked
@dataclass
class SectionPanelSettings(Base):
    """
    Panel settings for a section, similar to `WorkspaceSettings` for a section.

    Settings applied here can be overrided by more granular Panel settings in this priority:
    Section < Panel.

    Attributes:
        x_axis (str): X-axis metric name setting. By default, set to "Step".
        x_min Optional[float]: Minimum value for the x-axis.
        x_max Optional[float]: Maximum value for the x-axis.
        smoothing_type (Literal['exponentialTimeWeighted', 'exponential', 'gaussian', 'average', 'none']): Smoothing
            type applied to all panels.
        smoothing_weight (int): Smoothing weight applied to all panels.
    """

    # Axis settings
    x_axis: str = "Step"
    x_min: Optional[float] = None
    x_max: Optional[float] = None

    # Smoothing settings
    smoothing_type: internal.SmoothingType = "none"
    smoothing_weight: Annotated[int, Ge(0)] = 0

    _assigned: Set[str] = _assignments.tracking_field()

    @classmethod
    def _from_model(cls, model: internal.LocalPanelSettings):
        x_axis = expr._convert_be_to_fe_metric_name(model.x_axis)

        return cls(
            x_axis=x_axis,
            x_min=model.x_axis_min,
            x_max=model.x_axis_max,
            smoothing_type=model.smoothing_type,
            smoothing_weight=model.smoothing_weight,
        )

    def _to_model(self):
        x_axis = expr._convert_fe_to_be_metric_name(self.x_axis)

        return internal.LocalPanelSettings(
            x_axis=x_axis,
            x_axis_min=self.x_min,
            x_axis_max=self.x_max,
            smoothing_type=self.smoothing_type,
            smoothing_weight=self.smoothing_weight,
        )


@_assignments.tracked
@dataclass(config=dataclass_config, repr=False)
class Section(Base):
    """Represents a section in a workspace.

    Attributes:
        name (str): The name/title of the section.
        panels (LList[PanelTypes]): An ordered list of panels in the section. By default, first is top-left and last is bottom-right.
        is_open (bool): Whether the section is open or closed. Default is closed.
        pinned (bool): Whether the section is pinned. Pinned sections appear at the top of the workspace. Default is False.
        layout_settings (SectionLayoutSettings): Settings for panel layout in the section.
        panel_settings: Panel-level settings applied to all panels in the section, similar to `WorkspaceSettings` for a `Section`.
    """

    name: str
    panels: LList[PanelTypes] = Field(default_factory=list)
    is_open: bool = False
    pinned: bool = False

    layout_settings: SectionLayoutSettings = Field(
        default_factory=SectionLayoutSettings
    )
    panel_settings: SectionPanelSettings = Field(default_factory=SectionPanelSettings)

    # The section's `__id__`: from the spec for a loaded section, generated on
    # the first save for one made in the SDK, as the app does for a section
    # made in the UI. Placement overrides refer to it.
    _id: Optional[str] = Field(default=None, init=False, repr=False)

    # App-managed section flags loaded from the spec and round-tripped verbatim
    # so an SDK save can't strip them. `isPanelsAuto` gates the app's save-time
    # compression of auto panels (stripping it can permanently trap a section's
    # auto panels in the saved spec); `defaultName` keeps a renamed section
    # matched to its auto panels. Fresh sections omit both.
    _is_panels_auto: Optional[bool] = Field(default=None, init=False, repr=False)
    _default_name: Optional[str] = Field(default=None, init=False, repr=False)

    # The section owns its node of the loaded spec: `_node` is the section
    # as stored (without the panels, which follow their own objects) and
    # `_baseline` what this object described right after loading, so a save
    # can apply only the edits made since onto the node. Both are None for a
    # section made in the SDK until its first save.
    _node: Optional[dict] = dataclasses.field(
        default=None, init=False, repr=False, compare=False
    )
    _baseline: Optional[dict] = dataclasses.field(
        default=None, init=False, repr=False, compare=False
    )
    _assigned: Set[str] = _assignments.tracking_field()

    @classmethod
    def _from_model(
        cls, model: internal.PanelBankConfigSectionsItem, raw: Optional[dict] = None
    ):
        # `raw` is the section as stored. The app keeps section settings in
        # `sectionSettings`, which the internal model does not carry; the
        # legacy `localPanelSettings` is the fallback, as in the app.
        organized = (raw or {}).get("sectionSettings")
        if organized:
            legacy = _modern_settings.legacy_from_organized(organized)
        elif raw and raw.get("localPanelSettings"):
            # The legacy block may hold the app's current keys too.
            legacy = _modern_settings.normalized_legacy(raw["localPanelSettings"])
        else:
            legacy = None
        if legacy is not None:
            local_panel_settings = _read_settings(
                internal.LocalPanelSettings, legacy, model.local_panel_settings
            )
        else:
            local_panel_settings = model.local_panel_settings
        obj = cls(
            name=model.name,
            panels=[_lookup_panel(p) for p in model.panels],
            is_open=model.is_open,
            pinned=model.pinned if model.pinned is not None else False,
            layout_settings=SectionLayoutSettings._from_model(model.flow_config),
            panel_settings=SectionPanelSettings._from_model(local_panel_settings),
        )
        obj._id = model.id
        obj._is_panels_auto = model.is_panels_auto
        obj._default_name = model.default_name
        return obj

    def _to_model(self):
        panel_models = [p._to_model() for p in self.panels]

        # In a section the app has marked `isPanelsAuto: true`, the app's
        # save-time compression keeps only panels explicitly marked
        # `isAuto: false` and strips the rest (regenerating true auto panels
        # from history keys). A panel without the flag — e.g. one authored in
        # this SDK and appended to a loaded section — would be silently
        # deleted by the app's next save. Stamp unflagged panels as custom so
        # they survive. Sections without a preserved `true` flag emit their
        # panels untouched.
        if self._is_panels_auto is True:
            for pm in panel_models:
                if getattr(pm, "is_auto", False) is None:
                    pm.is_auto = False

        flow_config = self.layout_settings._to_model()
        local_panel_settings = self.panel_settings._to_model()

        if not self._id:
            object.__setattr__(self, "_id", _generate_name())

        # Add warning that panel layout only works if they set section settings layout = "custom"

        return internal.PanelBankConfigSectionsItem(
            id=self._id,
            name=self.name,
            panels=panel_models,
            is_open=self.is_open,
            pinned=self.pinned,
            flow_config=flow_config,
            local_panel_settings=local_panel_settings,
            is_panels_auto=self._is_panels_auto,
            default_name=self._default_name,
        )


@_assignments.tracked
@dataclass(config=dataclass_config, repr=False)
class WorkspaceSettings(Base):
    """Settings for the workspace, typically seen at the top of the workspace in the UI.

    This object includes settings for the x-axis, smoothing, outliers, panels, tooltips, runs, and panel query bar.

    Settings applied here can be overrided by more granular Section and Panel settings in this priority:
    Workspace < Section < Panel

    Attributes:
        x_axis (str): X-axis metric name setting.
        x_min (Optional[float]): Minimum value for the x-axis.
        x_max (Optional[float]): Maximum value for the x-axis.
        smoothing_type (Literal['exponentialTimeWeighted', 'exponential', 'gaussian', 'average', 'none']): Smoothing
            type applied to all panels.
        smoothing_weight (int): Smoothing weight applied to all panels.
        ignore_outliers (bool): Ignore outliers in all panels.
        sort_panels_alphabetically (bool): Sorts panels in all sections alphabetically.
        group_by_prefix (Literal["first", "last"]): Group panels by the first or up to last
            prefix (first or last). Default is set to `last`.
        remove_legends_from_panels (bool): Remove legends from all panels.
        tooltip_number_of_runs (Literal["default", "all", "none"]): The number of runs to show in the tooltip.
        tooltip_color_run_names (bool): Whether to color run names in the tooltip to
            match the runset (True) or not (False). Default is set to `True`.
        max_runs (int): The maximum number of runs to show per panel (this will be the first 10 runs in the runset).
        point_visualization_method (Literal["line", "point", "line_point"]): The visualization method for points.
        panel_search_query (str): The query for the panel search bar (can be a regex expression).
        auto_expand_panel_search_results (bool): Whether to auto expand the panel search results.
    """

    # Axis settings
    x_axis: str = "Step"
    x_min: Optional[float] = None
    x_max: Optional[float] = None

    # Smoothing settings
    smoothing_type: internal.SmoothingType = "none"
    smoothing_weight: Annotated[int, Ge(0)] = 0

    # Outlier settings
    ignore_outliers: bool = False

    # Section settings
    sort_panels_alphabetically: bool = False

    group_by_prefix: Literal["first", "last"] = "last"
    """
    Group panels by the first or up to last prefix
    
    first: "a/b/c/d" -> section a
    last: "a/b/c/d" -> section a/b/c
    """

    # Panel settings
    remove_legends_from_panels: bool = False

    # Tooltip settings
    tooltip_number_of_runs: TooltipNumberOfRuns = "default"
    tooltip_color_run_names: bool = True

    # Run settings
    max_runs: PositiveInt = 10
    point_visualization_method: Literal["bucketing", "downsampling"] = "bucketing"
    """
    Bucketing buckets all data points along the x-axis, showing the min, max, and avg within each bucket,
    which ensures that outliers and spikes are clearly displayed.

    Downsampling shows a non-deterministic selection of points which is faster to render, but may miss outliers.
    """

    # Panel query bar settings
    panel_search_query: str = ""
    auto_expand_panel_search_results: bool = False

    # Internal only
    _panel_search_history: Optional[LList[Dict[Literal["query"], str]]] = Field(
        None, init=False, repr=False
    )
    "Search history for the panel search bar."

    _assigned: Set[str] = _assignments.tracking_field()


@_assignments.tracked
@dataclass(config=dataclass_config, repr=False)
class RunSettings(Base):
    """Settings for a run in a runset (left hand bar).

    Attributes:
        color (str): The color of the run in the UI.  Can be hex (#ff0000), css color (red), or rgb (rgb(255, 0, 0))
        disabled (Optional[bool]): Whether the run is deactivated (eye closed in the UI). Left unset, the run's visibility stays as stored, so an entry made to set a color changes nothing else.
    """

    color: str = ""  # hex, css color, or rgb
    disabled: Optional[bool] = None

    _assigned: Set[str] = _assignments.tracking_field()


@_assignments.tracked
@dataclass(config=dataclass_config, repr=False)
class RunsetSettings(Base):
    """Settings for the runset (the left bar containing runs) in a workspace.

    Attributes:
        query (str): A query to filter the runset (can be a regex expr, see next param).
        regex_query (bool): Controls whether the query (above) is a regex expr. Default is set to `False`.
        filters (Union[str, LList[FilterExpr], Or, And]): Filters for the runset.
            - As a list of FilterExpr: filters are AND'd together.
            - As a string: Python-like expressions, e.g., "Config('lr') = 0.001 and State = 'finished'"
              Supports operators: =, ==, !=, <, >, <=, >=, in, not in, and, or
            - As an Or/And combinator: allows OR logic and nested groups.
              e.g., Or(And(Config("lr") == 0.01, Metric("State") == "finished"), Config("lr") == 0.1)
        groupby (LList[expr.MetricType]): A list of metrics to group by in the runset. Set to
            `Metric`, `Summary`, `Config`, `Tags`, or `KeysInfo`.
        order (LList[expr.Ordering]): A list of metrics and ordering to apply to the runset.
        run_settings (Dict[str, RunSettings]): A dictionary of run settings, where the key
            is the run's ID and the value is a RunSettings object.
        group_colors (Dict[Union[str, GroupPath], str]): Colors for grouped run
            hierarchy nodes. Keys follow `groupby` order; a string targets the
            first group level and `GroupPath(...)` targets nested levels.
        pinned_columns (LList[str]): List of column names to pin.
            Column names use format: "run:displayName", "summary:metric", "config:param".
            run:displayName is automatically added if not present.
            Example: ["summary:accuracy", "summary:loss"]
        baseline_run (Optional[Union[str, RunRef]]): The baseline run used
            for delta columns and comparison styling. Accepts any of:

            - a bare slug `"1mbku38n"` (the value of `wandb.Run.id`, also
              the last path segment of a run URL), interpreted as a run in
              the workspace's own project.
            - a slash-form string `"entity/project/abc1234"` for a run in
              a different entity/project (cross-project).
            - a `RunRef(slug, entity=None, project=None)`; `None`
              entity/project default to the workspace's own.

            When set, the baseline run is automatically added to
            `pinned_runs` to match the W&B app's behavior.
        pinned_runs (LList[Union[str, RunRef]]): Ordered list of runs to
            keep visible in the run selector and always fetched for plots.
            Each entry accepts the same three forms as `baseline_run`. The
            W&B app caps this list at 20 entries.

    Example:
        ```python
        # Using string filters
        RunsetSettings(
            filters="Config('learning_rate') = 0.001 and State = 'finished'",
            pinned_columns=["summary:accuracy", "summary:loss"],
            baseline_run="1mbku38n",  # wandb.Run.id (the slug from the URL)
            pinned_runs=["1mbku38n", "2u1g3j1c"],
        )

        # Cross-project pins / baseline
        RunsetSettings(
            baseline_run=RunRef(
                "abc1234", entity="other-team", project="other-project"
            ),
            pinned_runs=[
                "1mbku38n",                                  # same project
                "other-team/other-project/abc1234",          # slash shorthand
                RunRef("xyz9876", entity="t", project="p"),  # typed RunRef
            ],
        )

        # Using FilterExpr list (original way)
        RunsetSettings(
            filters=[expr.Config("learning_rate") == 0.001],
            pinned_columns=["summary:accuracy", "summary:loss"],
        )
        ```
    """

    query: str = ""
    regex_query: bool = False
    filters: Union[str, LList[expr.FilterExpr], expr.Or, expr.And] = ""
    groupby: LList[expr.MetricType] = Field(default_factory=list)
    "A list of metrics to group by in the runset."

    order: LList[expr.Ordering] = Field(
        default_factory=lambda: [
            expr.Ordering(expr.Metric("CreatedTimestamp"), ascending=False)
        ]
    )
    run_settings: Dict[str, RunSettings] = Field(default_factory=dict)
    """
    A dictionary of run settings, where the key is the run's ID and the value is a RunSettings object.

    Example usage:
    ```
    run_settings = {
        "1mbku38n": RunSettings(color="red"),
        "2u1g3j1c": RunSettings(disabled=True),
    }
    ```
    """
    group_colors: Dict[object, object] = Field(default_factory=dict)
    """
    A dictionary of group path colors. A string key targets the first groupby
    level; use GroupPath(...) for nested group paths.

    Example usage:
    ```
    group_colors = {
        "sweep_alpha": "#4E79A7",
        GroupPath("sweep_alpha", "model_vit"): "#59A14F",
    }
    ```
    """

    # Column management
    pinned_columns: LList[str] = Field(default_factory=list)

    # Baseline / pinned runs
    baseline_run: Optional[Union[str, RunRef]] = None
    pinned_runs: LList[Union[str, RunRef]] = Field(default_factory=list)

    # Internal fields for backend serialization (not user-facing)
    _visible_columns: LList[str] = Field(default_factory=list, init=False, repr=False)
    _column_order: LList[str] = Field(default_factory=list, init=False, repr=False)
    _custom_run_colors_passthrough: Dict[str, object] = Field(
        default_factory=dict, init=False, repr=False
    )

    _assigned: Set[str] = _assignments.tracking_field()

    @model_validator(mode="after")
    def validate_and_setup_columns(self):
        """Ensure run:displayName is present and set up internal column fields."""
        if self.pinned_columns:
            # Ensure run:displayName is in pinned_columns
            if "run:displayName" not in self.pinned_columns:
                # Add it as the first element
                self.pinned_columns.insert(0, "run:displayName")
            elif self.pinned_columns[0] != "run:displayName":
                # Move it to the first position
                self.pinned_columns.remove("run:displayName")
                self.pinned_columns.insert(0, "run:displayName")

            # Set internal fields to match pinned_columns
            # Use object.__setattr__ to avoid recursion with Pydantic validation
            object.__setattr__(self, "_visible_columns", list(self.pinned_columns))
            object.__setattr__(self, "_column_order", list(self.pinned_columns))

        return self

    @model_validator(mode="after")
    def ensure_baseline_pinned(self):
        """Mirror the W&B app's invariant: a baseline run is always also pinned.

        The frontend's `setBaselineRun` action handler routes through
        `setRunPinnedAndBaseline`, so any spec produced by the UI has the
        baseline ID present in `pinnedRunIds`. We enforce the same here so
        SDK-produced specs match.

        The dedupe check compares canonical `(slug, entity, project)`
        tuples (see `_canonicalize_pin`), so a baseline given as
        `RunRef("abc", "e", "p")` is correctly recognized as already
        present when `pinned_runs` contains the slash-form `"e/p/abc"`.
        """
        if self.baseline_run is not None:
            baseline_canon = _canonicalize_pin(self.baseline_run)
            pinned_canons = {_canonicalize_pin(p) for p in self.pinned_runs}
            if baseline_canon not in pinned_canons:
                new_pinned = list(self.pinned_runs)
                new_pinned.append(self.baseline_run)
                object.__setattr__(self, "pinned_runs", new_pinned)
        if len(self.pinned_runs) > 20:
            wandb.termwarn(
                f"pinned_runs has {len(self.pinned_runs)} entries; "
                "the W&B app caps pinned runs at 20."
            )
        return self

    @model_validator(mode="after")
    def convert_filterexpr_list_to_string(self):
        """Convert FilterExpr list or Or/And to string expression."""
        if isinstance(self.filters, list):
            object.__setattr__(
                self, "filters", expr.filterexpr_list_to_string(self.filters)
            )
        elif isinstance(self.filters, (expr.Or, expr.And)):
            tree = expr._filter_items_to_filters_tree([self.filters])
            v2 = expr.filters_tree_to_v2(tree)
            object.__setattr__(self, "filters", expr.filters_v2_to_string(v2))
        return self


@_assignments.tracked
@dataclass(config=dataclass_config, repr=False)
class Workspace(Base):
    """Represents a W&B workspace, including sections, settings, and config for run sets.

    Attributes:
        entity (str): The entity this workspace will be saved to (usually user or team name).
        project (str): The project this workspace will be saved to.
        name: The name of the workspace.
        sections (LList[Section]): An ordered list of sections in the workspace.
            The first section is at the top of the workspace.
        settings (WorkspaceSettings): Settings for the workspace, typically seen at
            the top of the workspace in the UI.
        runset_settings (RunsetSettings): Settings for the runset
            (the left bar containing runs) in a workspace.
        auto_generate_panels (Optional[bool]): Whether to automatically generate panels for all keys logged in this project.
            Recommended if you would like all available data to be visualized by default.
            None defers to the app default (generate); a value loaded from an existing
            view is preserved on save. This can only be set during workspace creation.
    """

    entity: str
    project: str
    name: Annotated[str, AfterValidator(validate_no_emoji)] = "Untitled view"
    sections: LList[Section] = Field(default_factory=list)
    settings: WorkspaceSettings = Field(default_factory=WorkspaceSettings)
    runset_settings: RunsetSettings = Field(default_factory=RunsetSettings)
    # Default False keeps from-scratch workspaces curated (explicit false). A
    # value loaded via _from_model (None/True/False) is preserved on round-trip.
    _auto_generate_panels: Optional[bool] = Field(
        default=False, repr=True, alias="auto_generate_panels"
    )

    # Internal only
    _internal_name: str = Field("", init=False, repr=False)
    "The name of the workspace in the views table."

    _internal_id: str = Field("", init=False, repr=False)
    "The view ID of the workspace."

    _internal_runset_id: str = Field("", init=False, repr=False)
    "The runset ID of the workspace."

    _internal_updated_at: Optional[str] = Field(None, init=False, repr=False)
    "When the view was last updated, as read from the server. Sent on save to detect conflicts."

    # Wire values stashed on load and replayed on save, so a load -> save
    # round-trip preserves what _to_model would otherwise regenerate or drop.
    _stashed_filters_v2: Optional[dict] = Field(default=None, init=False, repr=False)
    _stashed_filter_string: Optional[str] = Field(default=None, init=False, repr=False)
    _stashed_panel_config_overrides: Optional[dict] = Field(
        default=None, init=False, repr=False
    )
    _stashed_panel_placement_overrides: Optional[dict] = Field(
        default=None, init=False, repr=False
    )
    # Per-custom-panel wire dumps captured on load, keyed by `__custom_panel__:<_id>`.
    # Lets _to_model detect an SDK edit that a preserved config override would shadow.
    _stashed_custom_panel_dumps: Optional[dict] = Field(
        default=None, init=False, repr=False
    )

    # A save starts from the spec as loaded and applies the user's edits onto
    # it (see _spec_edits). `_loaded_spec` is that spec, the node the
    # workspace itself owns; each section and the run set own their node of
    # it, and a panel's node follows the panel object through `_panel_slots`,
    # keyed by the panel's identity: `(panel, node, what the panel described
    # right after loading)`. `_root_baseline` is what the workspace's own
    # part described right after loading. All empty for a workspace made in
    # the SDK until its first save.
    _loaded_spec: Optional[dict] = Field(default=None, init=False, repr=False)
    _root_baseline: Optional[dict] = dataclasses.field(
        default=None, init=False, repr=False, compare=False
    )
    _panel_slots: Any = dataclasses.field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    # The identities of `sections` as loaded or last saved, so a save can
    # tell a section list left alone from one the user rearranged.
    _bound_order: Any = dataclasses.field(
        default=None, init=False, repr=False, compare=False
    )
    # The first `runSets` entry as loaded and what `runset_settings`
    # described right after loading. The workspace owns this node, not the
    # `RunsetSettings` object, so replacing that object is an edit to the
    # same node rather than new content. Other run sets are sent as loaded.
    _runset_node: Optional[dict] = dataclasses.field(
        default=None, init=False, repr=False, compare=False
    )
    _runset_baseline: Optional[dict] = dataclasses.field(
        default=None, init=False, repr=False, compare=False
    )
    # `_loaded_spec` as a tree of the generated read models (see _spec_tree),
    # or None when the read contract rejects the stored spec.
    _loaded_model: Optional[Any] = Field(default=None, init=False, repr=False)
    _assigned: Set[str] = _assignments.tracking_field()
    # The run set's `selections` as loaded. With `root: 0` the tree lists the
    # visible runs, so a save edits that list instead of writing hidden runs.
    _stashed_selections: Optional[dict] = Field(default=None, init=False, repr=False)
    # Which runs were hidden when loaded, so a save knows which the user changed.
    _loaded_run_disabled: Dict[str, Optional[bool]] = Field(
        default_factory=dict, init=False, repr=False
    )
    # The `__id__` of the Hidden Panels section a new workspace gets on save.
    _hidden_panels_id: Optional[str] = Field(default=None, init=False, repr=False)

    @property
    def auto_generate_panels(self) -> Optional[bool]:
        return self._auto_generate_panels

    @property
    def url(self):
        "The URL to the workspace in the W&B app."
        if self._internal_name == "":
            raise AttributeError(
                "save workspace or explicitly pass `_internal_name` to get a url"
            )

        base = urlparse(_api.app_url())

        scheme = base.scheme
        netloc = base.netloc
        # The app URL can carry a path of its own, as in
        # https://forge.coreweave.com/wandb.  Workspaces live under it.
        path = f"{base.path.rstrip('/')}/{self.entity}/{self.project}"
        params = ""
        query = f"nw={_view_names._internal_name_to_url_query_str(self._internal_name)}"
        fragment = ""

        return urlunparse((scheme, netloc, path, params, query, fragment))

    @classmethod
    def _from_model(cls, model: internal.View):
        """The workspace a stored view record describes. `model.raw_spec` is
        the spec as stored; the panel bank and the first run set are read
        through the models shared with reports, the rest from the dict."""
        if model.raw_spec is None:
            raise ValueError("a view needs its spec before it can be loaded")
        raw = model.raw_spec
        raw_section = raw.get("section") or {}
        raw_run_sets = raw_section.get("runSets") or []
        runset_model = internal.Runset.model_validate(
            raw_run_sets[0] if raw_run_sets else {}
        )
        panel_bank_config = internal.PanelBankConfig.model_validate(
            raw_section.get("panelBankConfig") or {"sections": []}
        )

        # construct configs from disjoint parts of settings
        run_settings = {}
        group_colors: Dict[object, object] = {}
        custom_run_colors_passthrough: Dict[str, object] = {}

        # With `root: 1` the tree lists the hidden runs; with `root: 0` it
        # lists the visible ones.
        selections = runset_model.selections
        listed_runs_disabled = selections.root != 0
        for item in selections.tree:
            if isinstance(item, str):
                run_settings[item] = RunSettings(disabled=listed_runs_disabled)
            else:
                for child_id in item.children:
                    run_settings[child_id] = RunSettings(disabled=listed_runs_disabled)

        custom_run_colors = raw_section.get("customRunColors") or {}
        for k, v in custom_run_colors.items():
            if k == "ref":
                continue

            if isinstance(k, str) and k.startswith(RUN_COLOR_GROUP_KEY_PREFIX):
                group_color = _deserialize_group_color(
                    k, v, runset_model.id, runset_model.grouping
                )
                if group_color is None:
                    custom_run_colors_passthrough[k] = v
                else:
                    path_key, color = group_color
                    if path_key not in group_colors:
                        group_colors[path_key] = color
                continue

            id = k
            color = v

            if id not in run_settings:
                run_settings[id] = RunSettings(color=color)
            else:
                run_settings[id].color = color

        regex_query = True if runset_model.search.is_regex else False

        panel_bank_settings = panel_bank_config.settings

        # Workspace settings moved from the legacy `section.settings` to
        # `section.workspaceSettings`. Like the app, read the modern block
        # when it has anything beyond `ref`, else the legacy one.
        workspace_settings_raw = {
            key: value
            for key, value in (raw_section.get("workspaceSettings") or {}).items()
            if key != "ref"
        }
        if workspace_settings_raw:
            legacy = _modern_settings.legacy_from_organized(workspace_settings_raw)
        elif raw_section.get("settings"):
            # The legacy block may hold the app's current keys too.
            legacy = _modern_settings.normalized_legacy(raw_section["settings"])
        else:
            legacy = {}
        # With a guard: the app can store a transient 'pending'.
        raw_auto_generate = legacy.pop("shouldAutoGeneratePanels", None)
        auto_generate_panels = (
            raw_auto_generate if isinstance(raw_auto_generate, bool) else None
        )
        group_by_prefix: Literal["first", "last"] = (
            "last" if panel_bank_settings.auto_organize_prefix == 2 else "first"
        )
        workspace_settings = _workspace_settings_from_legacy(
            legacy,
            sort_panels_alphabetically=panel_bank_settings.sort_alphabetically,
            group_by_prefix=group_by_prefix,
        )

        # Extract column settings from run_feed
        run_feed = runset_model.run_feed
        # Only extract pinned_columns - visible_columns and column_order are derived from it
        pinned_columns = [
            col for col, is_pinned in run_feed.column_pinned.items() if is_pinned
        ]

        if isinstance(runset_model.filters, dict) and expr.is_filter_v2(
            runset_model.filters
        ):
            stashed_v2 = copy.deepcopy(runset_model.filters)
            filter_string = expr.filters_v2_to_string(runset_model.filters)
        else:
            # Legacy filters: the workspace was saved before v2 and hasn't been
            # opened in the UI yet (which does lazy conversion).  Convert the
            # legacy Filters tree to v2.
            stashed_v2 = expr.filters_tree_to_v2(
                cast(expr.Filters, runset_model.filters)
            )
            filter_string = expr.filters_v2_to_string(stashed_v2)

        raw_sections = (raw_section.get("panelBankConfig") or {}).get("sections") or []

        # then construct the Workspace object
        obj = cls(
            entity=model.entity,
            project=model.project,
            name=model.display_name,
            auto_generate_panels=auto_generate_panels,
            sections=[
                Section._from_model(
                    s, raw_sections[i] if i < len(raw_sections) else None
                )
                for i, s in enumerate(panel_bank_config.sections)
            ],
            settings=workspace_settings,
            runset_settings=RunsetSettings(
                query=runset_model.search.query,
                regex_query=regex_query,
                filters=filter_string,
                groupby=[_groupby_from_key(v) for v in runset_model.grouping],
                order=[expr.Ordering.from_key(s) for s in runset_model.sort.keys],
                run_settings=run_settings,
                group_colors=group_colors,
                pinned_columns=pinned_columns,
                baseline_run=_format_decoded_pin(
                    runset_model.baseline_run_id,
                    model.entity,
                    model.project,
                ),
                pinned_runs=[
                    _format_decoded_pin(rid, model.entity, model.project)
                    for rid in (runset_model.pinned_run_ids or [])
                ],
            ),
        )
        obj.runset_settings._custom_run_colors_passthrough = (
            custom_run_colors_passthrough
        )
        obj._internal_name = model.name
        obj._internal_id = model.id
        obj._internal_runset_id = runset_model.id
        obj._internal_updated_at = model.updated_at
        obj._stashed_filters_v2 = stashed_v2
        obj._stashed_filter_string = filter_string
        obj._stashed_panel_config_overrides = panel_bank_config.panel_config_overrides
        obj._stashed_panel_placement_overrides = (
            panel_bank_config.panel_placement_overrides
        )
        obj._stashed_custom_panel_dumps = {
            key: dump for key, (_, dump) in obj._custom_panel_index().items()
        } or None
        obj._stashed_selections = selections.model_dump(by_alias=True)
        obj._loaded_run_disabled = {
            run_id: settings.disabled for run_id, settings in run_settings.items()
        }
        obj._set_loaded_spec(raw)
        obj._bind_loaded()
        return obj

    def _custom_panel_index(self) -> Dict[str, Tuple[Optional[str], dict]]:
        """Map each custom panel's override key to its `(section._id, wire dump)`.

        Only panels marked `isAuto is False` are custom and keyed as
        `__custom_panel__:<_id>` (matching the app's `getOverrideKey`). Auto panels and
        `UnknownPanel`s (which lack `_is_auto`) are skipped.
        """
        index: Dict[str, Tuple[Optional[str], dict]] = {}
        for section in self.sections:
            for panel in section.panels:
                # UnknownPanel has neither attribute; getattr keeps it out safely.
                panel_id = getattr(panel, "_id", None)
                if getattr(panel, "_is_auto", None) is False and panel_id is not None:
                    key = f"__custom_panel__:{panel_id}"
                    index[key] = (
                        section._id,
                        panel._to_model().model_dump(by_alias=True),
                    )
        return index

    def _reconciled_overrides(self) -> Tuple[Optional[dict], Optional[dict]]:
        """Reconcile the stashed override maps against the current (maybe edited) panels.

        Returns `(config_overrides, placement_overrides)` to emit. A placement override
        for a custom panel that moved to a different section is dropped so the SDK move
        takes effect (the panel falls back to its spec-array position); config overrides
        are preserved, but a warning is raised for any customized panel whose config was
        edited, since the override still takes precedence.
        """
        config_overrides = self._stashed_panel_config_overrides
        placement_overrides = self._stashed_panel_placement_overrides
        if not config_overrides and not placement_overrides:
            return config_overrides, placement_overrides

        index = self._custom_panel_index()

        if placement_overrides:
            pruned = dict(placement_overrides)
            for key, (section_id, _) in index.items():
                override = pruned.get(key)
                # Drop only when we're sure this is a genuine cross-section move; leave
                # entries of unexpected shape intact rather than risk corrupting them.
                if (
                    isinstance(override, dict)
                    and "sectionId" in override
                    and override["sectionId"] != section_id
                ):
                    del pruned[key]
            placement_overrides = pruned or None

        if config_overrides:
            baseline = self._stashed_custom_panel_dumps or {}
            edited = [
                key
                for key, (_, dump) in index.items()
                if key in config_overrides and dump != baseline.get(key)
            ]
            if edited:
                wandb.termwarn(
                    f"{len(edited)} customized panel(s) were edited in the SDK, but their "
                    "saved UI customizations are preserved and may take precedence over "
                    "those edits. Editing customized panels is not yet fully supported."
                )

        return config_overrides, placement_overrides

    def _sections_to_model(self) -> LList[internal.PanelBankConfigSectionsItem]:
        """The sections in the order `_ordered_sections` gives, plus the
        Hidden Panels section a workspace made in the SDK gets on its first
        save and keeps on every save after, as the saved spec holds it but
        `sections` does not."""
        ordered, synthesized = self._ordered_sections()
        sections = [s._to_model() for s in ordered]
        if synthesized:
            if not self._hidden_panels_id:
                object.__setattr__(self, "_hidden_panels_id", _generate_name())
            sections.append(
                internal.PanelBankConfigSectionsItem(
                    id=self._hidden_panels_id,
                    name=HIDDEN_PANELS,
                    is_open=False,
                    pinned=False,
                    is_panels_auto=False,
                    panels=[],
                )
            )
        return sections

    def _selections_to_model(self) -> internal.RunsetSelections:
        """The run set's `selections`. With `root: 1`, the default, the tree
        lists the hidden runs. With `root: 0`, loaded from a workspace the app
        saved that way, it lists the visible runs, and a save keeps the loaded
        tree and applies only the visibility changes the user made."""
        run_settings = self.runset_settings.run_settings
        stashed = self._stashed_selections
        if not stashed or stashed.get("root") != 0:
            return internal.RunsetSelections(
                tree=[run_id for run_id, s in run_settings.items() if s.disabled]
            )

        tree = list(stashed.get("tree") or [])
        changed = {
            run_id
            for run_id, s in run_settings.items()
            if s.disabled is not None
            and s.disabled != self._loaded_run_disabled.get(run_id, True)
        }
        if changed and not all(isinstance(item, str) for item in tree):
            wandb.termwarn(
                "This workspace lists its visible runs by group, which the SDK "
                "cannot edit; the run visibility changes were not saved."
            )
        elif changed:
            tree = [run_id for run_id in tree if run_id not in changed]
            tree += sorted(
                run_id for run_id in changed if not run_settings[run_id].disabled
            )
        return internal.RunsetSelections(
            root=0, bounds=stashed.get("bounds") or [], tree=tree
        )

    def _to_model(self) -> internal.View:
        """The view record this workspace describes, with the rebuilt spec as
        its `raw_spec`. A save builds the record itself and sends the spec
        assembled from the owners; this is for round-trip checks."""
        return internal.View(
            entity=self.entity,
            project=self.project,
            display_name=self.name,
            name=self._internal_name,
            id=self._internal_id,
            updated_at=self._internal_updated_at,
            raw_spec=self._rebuilt_spec(),
        )

    def _section_spec(self) -> dict:
        """The spec the SDK's objects describe, in the legacy shape the
        shared internal models write: the panel bank, the run set and the
        settings block as `section.settings`. `_rebuilt_spec` moves it to
        the shape the app writes."""
        sections = self._sections_to_model()
        config_overrides, placement_overrides = self._reconciled_overrides()

        is_regex = True if self.runset_settings.regex_query else None
        auto_organize_prefix = 2 if self.settings.group_by_prefix == "last" else 1

        x_axis = expr._convert_fe_to_be_metric_name(self.settings.x_axis)
        point_viz_method = (
            "bucketing-gorilla"
            if self.settings.point_visualization_method == "bucketing"
            else "sampling"
        )
        suppress_legends = (
            None if not self.settings.remove_legends_from_panels else True
        )
        color_run_names = None if self.settings.tooltip_color_run_names else False
        # The legacy `settings` block, keys the app's migration reads; a
        # None is left out, as an absent flag must stay absent.
        legacy_settings = {
            key: value
            for key, value in {
                "smoothingWeight": self.settings.smoothing_weight,
                "smoothingType": self.settings.smoothing_type,
                "xAxis": x_axis,
                "ignoreOutliers": self.settings.ignore_outliers,
                "useRunsTableGroupingInPanels": True,
                "xAxisMin": self.settings.x_min,
                "xAxisMax": self.settings.x_max,
                "colorRunNames": color_run_names,
                "maxRuns": self.settings.max_runs,
                "pointVisualizationMethod": point_viz_method,
                "suppressLegends": suppress_legends,
                "tooltipNumberOfRuns": self.settings.tooltip_number_of_runs,
                "shouldAutoGeneratePanels": self.auto_generate_panels,
            }.items()
            if value is not None
        }

        # Convert list format (SDK) to dict format (backend) for columns
        # column_visible and column_pinned are the same (pinned columns are the only visible ones. We pass this for consistency but other columns will be visibile in the FE)
        column_pinned_dict = {col: True for col in self.runset_settings.pinned_columns}
        column_visible_dict = column_pinned_dict  # Same as pinned

        # Use internal _column_order if set, otherwise use pinned_columns as order
        column_order = (
            self.runset_settings._column_order
            if self.runset_settings._column_order
            else list(self.runset_settings.pinned_columns)
        )

        if (
            self._stashed_filters_v2 is not None
            and self.runset_settings.filters == self._stashed_filter_string
        ):
            filters_value = self._stashed_filters_v2
        else:
            filters_value = expr.filters_tree_to_v2(
                expr.expr_to_filters(self.runset_settings.filters)  # type: ignore[arg-type] # validator ensures this is always str
            )

        # A run set made in the SDK gets an id on its first save, as one made
        # in the UI has; group colors are keyed by it.
        runset_id = self._internal_runset_id
        if not runset_id:
            runset_id = _generate_name()
            object.__setattr__(self, "_internal_runset_id", runset_id)

        # A run whose color the user cleared leaves the map, as in the app.
        custom_run_colors = {
            **self.runset_settings._custom_run_colors_passthrough,
            **_serialize_group_colors(
                self.runset_settings.group_colors,
                self.runset_settings.groupby,
                runset_id,
            ),
            **{
                id: config.color
                for id, config in self.runset_settings.run_settings.items()
                if config.color
            },
        }

        panel_bank_config = internal.PanelBankConfig(
            state=1,  # TODO: What is this?
            settings=internal.PanelBankConfigSettings(
                sort_alphabetically=self.settings.sort_panels_alphabetically,
                auto_organize_prefix=auto_organize_prefix,
            ),
            sections=sections,
            panel_config_overrides=config_overrides,
            panel_placement_overrides=placement_overrides,
        )
        run_set = internal.Runset(
            id=runset_id,
            run_feed=internal.RunFeed(
                column_pinned=column_pinned_dict,
                column_visible=column_visible_dict,
                column_order=column_order,
                column_widths={},  # No column widths support
            ),
            search=internal.RunsetSearch(
                query=self.runset_settings.query,
                is_regex=is_regex,
            ),
            filters=filters_value,
            grouping=[_groupby_to_key(g) for g in self.runset_settings.groupby],
            sort=internal.Sort(keys=[o.to_key() for o in self.runset_settings.order]),
            selections=self._selections_to_model(),
            baseline_run_id=(
                _encode_pin(
                    self.runset_settings.baseline_run,
                    self.entity,
                    self.project,
                )
                if self.runset_settings.baseline_run
                else None
            ),
            pinned_run_ids=(
                [
                    _encode_pin(s, self.entity, self.project)
                    for s in self.runset_settings.pinned_runs
                ]
                if self.runset_settings.pinned_runs
                else None
            ),
        )
        return {
            "section": {
                "panelBankConfig": panel_bank_config.model_dump(
                    by_alias=True, exclude_none=True
                ),
                "panelBankSectionConfig": internal.PanelBankSectionConfig(
                    pinned=False
                ).model_dump(by_alias=True, exclude_none=True),
                "customRunColors": custom_run_colors,
                "name": "",
                "runSets": [run_set.model_dump(by_alias=True, exclude_none=True)],
                "settings": legacy_settings,
                "openRunSet": 0,
                "openViz": True,
            }
        }

    @classmethod
    def from_url(cls, url: str):
        """Get a workspace from a URL."""

        view_url = parse_view_url(url, app_url=_api.app_url())
        internal_view_name = _view_names._url_query_str_to_internal_name(view_url.nw)

        view = _api.fetch_view(view_url.entity, view_url.project, internal_view_name)
        return cls._from_model(view)

    def save(self):
        """
        Save the current workspace to W&B.

        Returns:
            Workspace: The updated workspace with the saved internal name and ID.

        Raises:
            ViewSpecConflictError: The workspace changed on the server since it
                was loaded. Reload it with `Workspace.from_url`, reapply your
                edits, and save again. The server compares last-update times to
                the second, so a change saved in the same second as the version
                you loaded, or as your own last save, isn't detected.
        """
        self._warn_before_save()
        view = self._view_record()

        # If creating a new view with `ws.Workspace(...)`
        if not view.name:
            view.name = _view_names._generate_view_name()

        view.raw_spec, pieces = self._spec_to_save()
        resp = _api.upsert_view2(view)
        self._set_saved_view(resp["upsertView"]["view"], view.raw_spec, pieces)

        wandb.termlog(f"View saved: {self.url}")
        return self

    def _view_record(self) -> internal.View:
        """The view record a save sends, without its spec."""
        return internal.View(
            entity=self.entity,
            project=self.project,
            display_name=self.name,
            name=self._internal_name,
            id=self._internal_id,
            updated_at=self._internal_updated_at,
        )

    def _warn_before_save(self) -> None:
        if self.settings.sort_panels_alphabetically:
            wandb.termwarn(
                "settings.sort_panels_alphabetically=True; this may change panel order from what is currently defined in sections!"
            )

    def _rebuilt_spec(self) -> dict:
        """The spec the SDK's objects describe, in the shape the app writes
        for hand-made content.

        The shared internal models still write the legacy shapes, so this
        moves the workspace settings into `workspaceSettings` and each
        section's into `sectionSettings`, as the app's load would, and drops
        what the app does not write: the default panel layout, `type` on
        sections, and the layout and settings of the two app-managed
        sections.
        """
        spec = self._section_spec()
        section = spec["section"]

        legacy = section.pop("settings", None) or {}
        auto_generate = legacy.pop("shouldAutoGeneratePanels", None)
        organized = _modern_settings.organized_from_legacy(
            {**section["panelBankConfig"]["settings"], **legacy}
        )
        if auto_generate is not None:
            organized["shouldAutoGeneratePanels"] = auto_generate
        if organized:
            section["workspaceSettings"] = organized

        app_managed = [section["panelBankSectionConfig"]]
        for bank_section in section["panelBankConfig"]["sections"]:
            bank_section.pop("type", None)
            if bank_section.get("__id__") == self._hidden_panels_id:
                app_managed.append(bank_section)
                continue
            legacy = bank_section.pop("localPanelSettings", None)
            if legacy:
                bank_section["sectionSettings"] = (
                    _modern_settings.organized_from_legacy(legacy)
                )
            for panel in bank_section["panels"]:
                if panel.get("layout") == DEFAULT_PANEL_LAYOUT:
                    del panel["layout"]
        for bank_section in app_managed:
            for key in ("type", "flowConfig", "localPanelSettings"):
                bank_section.pop(key, None)
        return spec

    # Owners. The workspace root, each section and the run set apply their
    # own edits onto the node of the loaded spec they own, and a panel's node
    # follows the panel object. The spec to send is assembled from them, so
    # a section or panel keeps everything the SDK does not model wherever it
    # is moved to, and a run set beyond the first is sent as loaded.

    def _ordered_sections(self) -> Tuple[LList["Section"], bool]:
        """The section objects in the order a save writes them, and whether
        a Hidden Panels section the objects do not hold follows them: the one
        a workspace made in the SDK gets.

        The app keeps Hidden Panels last, so that is where it goes whenever
        the user added, removed or reordered sections. A section list left
        as loaded keeps the stored order, Hidden Panels wherever it was, so
        an edit elsewhere does not move sections about."""
        hidden = [s for s in self.sections if s.name == HIDDEN_PANELS]
        shown = [s for s in self.sections if s.name != HIDDEN_PANELS]
        synthesized = not hidden and (
            self._loaded_spec is None or bool(self._hidden_panels_id)
        )
        as_loaded = self._bound_order is not None and self._bound_order == [
            id(s) for s in self.sections
        ]
        return (list(self.sections) if as_loaded else shown + hidden), synthesized

    def _rebuilt_pieces(self) -> _Pieces:
        """The rebuilt spec, sliced into what each owner describes."""
        rebuilt = self._rebuilt_spec()
        section = rebuilt["section"]
        bank_sections = section["panelBankConfig"].pop("sections")
        run_sets = section.pop("runSets")
        ordered, synthesized = self._ordered_sections()
        owners: LList[Optional[Section]] = list(ordered)
        if synthesized:
            owners.append(None)
        if len(owners) != len(bank_sections):
            raise RuntimeError(
                "the rebuilt sections do not line up with the section objects"
            )
        sections = []
        for owner, dump in zip(owners, bank_sections):
            panels = dump.pop("panels", [])
            sections.append((owner, dump, panels))
        return _Pieces(root=rebuilt, sections=sections, run_set=run_sets[0])

    def _spec_to_save(self) -> Tuple[dict, _Pieces]:
        """`(spec, pieces)`: the spec to send, and what each owner described
        when it was built. For a loaded workspace every owner applies its own
        edits onto its own node, so fields the SDK does not model survive; for
        a new one the spec is what the objects describe."""
        pieces = self._rebuilt_pieces()
        if self._loaded_spec is None:
            spec = self._assembled_new(pieces)
        else:
            spec = self._assembled_loaded(pieces)
        self._warn_write_errors(spec)
        return spec, pieces

    @staticmethod
    def _assembled_new(pieces: _Pieces) -> dict:
        spec = pieces.root
        spec["section"]["panelBankConfig"]["sections"] = [
            {**dump, "panels": panels} for _, dump, panels in pieces.sections
        ]
        spec["section"]["runSets"] = [pieces.run_set]
        return spec

    def _assembled_loaded(self, pieces: _Pieces) -> dict:
        loaded = self._loaded_spec or {}
        loaded_section = loaded.get("section") or {}
        loaded_bank = loaded_section.get("panelBankConfig") or {}
        loaded_bank_sections = [
            s for s in loaded_bank.get("sections") or [] if isinstance(s, dict)
        ]

        # The root: everything but the sections and the run sets, which are
        # assembled from their owners below. An edit to a setting must write
        # the whole modern block the app would migrate the stored legacy
        # block to, not the SDK's dump of it: seed that block, apply the
        # edits, and take the seed back out where no edit reached it.
        root = copy.deepcopy(
            {
                **{key: value for key, value in loaded.items() if key != "section"},
                "section": {
                    **{
                        key: value
                        for key, value in loaded_section.items()
                        if key not in ("panelBankConfig", "runSets")
                    },
                    "panelBankConfig": {
                        key: value
                        for key, value in loaded_bank.items()
                        if key != "sections"
                    },
                },
            }
        )
        seed = _modern_settings.seed_workspace_settings(root["section"])
        baseline = (
            self._root_baseline if self._root_baseline is not None else pieces.root
        )
        spec = _spec_edits.apply_edits(root, baseline, pieces.root)
        _spec_edits.force_paths(spec, pieces.root, self._forced_root_paths())
        _modern_settings.unseed(spec["section"], _modern_settings.WORKSPACE_BLOCK, seed)

        # The sections, in the order the save writes them. The Hidden Panels
        # section a workspace made in the SDK got on its first save has no
        # object; it is sent as loaded.
        by_id = {s.get("__id__"): s for s in loaded_bank_sections if s.get("__id__")}
        seen: Set[int] = set()
        emitted: Set[str] = set()
        sections = []
        for owner, dump, panel_dumps in pieces.sections:
            if owner is not None:
                sections.append(
                    self._assembled_section(owner, dump, panel_dumps, seen, emitted)
                )
                continue
            node = by_id.get(self._hidden_panels_id) if self._hidden_panels_id else None
            if node is not None:
                sections.append(copy.deepcopy(node))
            else:
                sections.append({**dump, "panels": panel_dumps})
        spec["section"]["panelBankConfig"]["sections"] = sections

        # The run set: the first entry is owned, the others sent as loaded.
        run_sets = copy.deepcopy(list(loaded_section.get("runSets") or []))
        if self._runset_node is not None and run_sets and isinstance(run_sets[0], dict):
            baseline = (
                self._runset_baseline
                if self._runset_baseline is not None
                else pieces.run_set
            )
            merged = _spec_edits.apply_edits(run_sets[0], baseline, pieces.run_set)
            _spec_edits.force_paths(merged, pieces.run_set, self._forced_runset_paths())
            run_sets[0] = merged
        else:
            run_sets = [pieces.run_set] + run_sets[1:]
        spec["section"]["runSets"] = run_sets
        return spec

    def _assembled_section(
        self,
        owner: "Section",
        dump: dict,
        panel_dumps: LList[dict],
        seen: Set[int],
        emitted: Set[str],
    ) -> dict:
        """`owner`'s node with its edits applied and its panels assembled.
        A section without a node, or the same object listed a second time,
        is new content; a copy of a loaded section keeps its node's content
        under a fresh id."""
        if owner._node is None or id(owner) in seen:
            section = dict(dump)
        else:
            node = copy.deepcopy(owner._node)
            node.pop("panels", None)
            seed = _modern_settings.seed_section_settings(node)
            baseline = owner._baseline if owner._baseline is not None else dump
            section = _spec_edits.apply_edits(node, baseline, dump)
            _spec_edits.force_paths(section, dump, self._forced_section_paths(owner))
            _modern_settings.unseed(section, _modern_settings.SECTION_BLOCK, seed)
        seen.add(id(owner))
        section = _with_unique_id(section, emitted)
        auto = section.get("isPanelsAuto") is True
        section["panels"] = [
            self._assembled_panel(panel, panel_dump, auto, seen, emitted)
            for panel, panel_dump in zip(owner.panels, panel_dumps)
        ]
        return section

    def _assembled_panel(
        self,
        panel: Any,
        dump: dict,
        auto_section: bool,
        seen: Set[int],
        emitted: Set[str],
    ) -> dict:
        """`panel`'s node with its edits applied, wherever the panel is now.
        In a section the app fills itself (`isPanelsAuto: true`) the app's
        own save keeps only panels marked `isAuto: false` and regenerates the
        rest, so an edited panel there is marked custom; one sent as loaded
        is left alone, so saving again changes nothing. A panel without a
        node (one made in the SDK, or a copy), or the same object listed a
        second time, is new content, under a fresh id if its own is taken."""
        slot = self._panel_slots.get(id(panel))
        if slot is None or slot[0] is not panel or id(panel) in seen:
            result = dict(dump)
        else:
            _, node, baseline = slot
            node = copy.deepcopy(node)
            result = _spec_edits.apply_edits(node, baseline, dump)
            if auto_section and result != node and result.get("isAuto") is None:
                result = {**result, "isAuto": False}
        seen.add(id(panel))
        return _with_unique_id(result, emitted)

    def _forced_root_paths(self) -> LList[Tuple[Any, ...]]:
        whole = "settings" in _assignments.assigned(self)
        return _forced(self.settings, _WORKSPACE_SETTING_PATHS, whole=whole)

    @staticmethod
    def _forced_section_paths(section: "Section") -> LList[Tuple[Any, ...]]:
        assigned = _assignments.assigned(section)
        paths = _forced(section, _SECTION_PATHS)
        paths += _forced(
            section.layout_settings,
            _SECTION_LAYOUT_PATHS,
            whole="layout_settings" in assigned,
        )
        paths += _forced(
            section.panel_settings,
            _SECTION_PANEL_SETTING_PATHS,
            whole="panel_settings" in assigned,
        )
        return paths

    def _forced_runset_paths(self) -> LList[Tuple[Any, ...]]:
        whole = "runset_settings" in _assignments.assigned(self)
        return _forced(self.runset_settings, _RUNSET_PATHS, whole=whole)

    def _tracked_objects(self) -> LList[Any]:
        objects: LList[Any] = [self, self.settings, self.runset_settings]
        objects += list(self.runset_settings.run_settings.values())
        for section in self.sections:
            objects += [section, section.layout_settings, section.panel_settings]
        return objects

    def __deepcopy__(self, memo: Dict[int, Any]) -> "Workspace":
        """A copy that still owns its nodes. The panel slots and the bound
        section order are keyed by object identity, so they are rekeyed to
        the copied objects; a plain deep copy would keep the originals' keys
        and save every panel of the copy as new content."""
        cls = self.__class__
        copied = cls.__new__(cls)
        memo[id(self)] = copied
        for name, value in self.__dict__.items():
            object.__setattr__(copied, name, copy.deepcopy(value, memo))
        slots = {
            id(panel): (panel, node, baseline)
            for panel, node, baseline in copied._panel_slots.values()
        }
        object.__setattr__(copied, "_panel_slots", slots)
        if self._bound_order is not None:
            # A section no longer in the list was not copied, so it has no
            # entry in the memo; keep the mismatch the original had.
            order = [
                id(memo[section_id]) if section_id in memo else -1
                for section_id in self._bound_order
            ]
            object.__setattr__(copied, "_bound_order", order)
        return copied

    def _bind_loaded(self) -> None:
        """Give each owner its node of the spec just loaded, and record what
        it describes now, so the next save applies only the edits made since.
        The loaded sections are in the objects' order."""
        pieces = self._rebuilt_pieces()
        dumps = {
            id(owner): (dump, panels)
            for owner, dump, panels in pieces.sections
            if owner is not None
        }
        section = (self._loaded_spec or {}).get("section") or {}
        nodes = (section.get("panelBankConfig") or {}).get("sections") or []
        slots: Dict[int, Tuple[Any, dict, dict]] = {}
        for owner, node in zip(self.sections, nodes):
            if not isinstance(node, dict):
                continue
            dump, panel_dumps = dumps[id(owner)]
            object.__setattr__(owner, "_node", node)
            object.__setattr__(owner, "_baseline", dump)
            panel_nodes = node.get("panels") or []
            for panel, panel_dump, panel_node in zip(
                owner.panels, panel_dumps, panel_nodes
            ):
                slots[id(panel)] = (panel, panel_node, panel_dump)
        self._finish_binding(pieces, slots, section)

    def _bind_saved(self, pieces: _Pieces) -> None:
        """After a save, each owner's node is its entry in the spec just
        sent, in the order it was assembled."""
        section = (self._loaded_spec or {}).get("section") or {}
        nodes = (section.get("panelBankConfig") or {}).get("sections") or []
        slots: Dict[int, Tuple[Any, dict, dict]] = {}
        bound: Set[int] = set()
        for (owner, dump, panel_dumps), node in zip(pieces.sections, nodes):
            if owner is None or id(owner) in bound or not isinstance(node, dict):
                continue
            bound.add(id(owner))
            object.__setattr__(owner, "_node", node)
            object.__setattr__(owner, "_baseline", dump)
            panel_nodes = node.get("panels") or []
            for panel, panel_dump, panel_node in zip(
                owner.panels, panel_dumps, panel_nodes
            ):
                if id(panel) in bound:
                    continue
                bound.add(id(panel))
                slots[id(panel)] = (panel, panel_node, panel_dump)
        self._finish_binding(pieces, slots, section)

    def _finish_binding(
        self, pieces: _Pieces, slots: Dict[int, Tuple[Any, dict, dict]], section: dict
    ) -> None:
        object.__setattr__(self, "_root_baseline", pieces.root)
        object.__setattr__(self, "_panel_slots", slots)
        object.__setattr__(self, "_bound_order", [id(s) for s in self.sections])
        run_sets = section.get("runSets") or []
        node = run_sets[0] if run_sets and isinstance(run_sets[0], dict) else None
        object.__setattr__(self, "_runset_node", node)
        object.__setattr__(self, "_runset_baseline", pieces.run_set)
        _assignments.clear(self._tracked_objects())

    def _warn_write_errors(self, spec: dict) -> None:
        """Check `spec` against the write contract. Keys carried over from
        the loaded spec are sent as they were, as the app does, and the
        server rewrites them; there is nothing for the user to do about
        them, so they are a debug log. A key the SDK produced itself that
        fails the contract is an SDK bug, and is warned about."""
        errors = _contract.write_errors(spec)
        if not errors:
            return
        carried, produced = [], []
        for path, _ in errors:
            found, value = _spec_edits.value_at(spec, path)
            loaded_found, loaded_value = _spec_edits.value_at(
                self._loaded_spec or {}, path
            )
            if found and loaded_found and value == loaded_value:
                carried.append(path)
            else:
                produced.append(path)
        if produced:
            wandb.termwarn(
                f"The saved spec differs from the view spec schema's write contract "
                f"at {len(produced)} place(s): {_spec_edits.format_paths(produced)}."
            )
        if carried:
            logger.debug(
                "%d field(s) loaded with this workspace are outside the view spec "
                "schema's write contract and were sent back as loaded: %s",
                len(carried),
                _spec_edits.format_paths(carried),
            )

    def _set_saved_view(
        self, saved: Dict[str, Any], spec: dict, pieces: _Pieces
    ) -> None:
        # Record what the server returned. After a create, name and id are new and
        # needed for the next save and the URL; after an update they are unchanged.
        self._internal_name = saved["name"]
        self._internal_id = saved["id"]
        # The new timestamp guards the next save, so saving twice in a row
        # does not conflict with itself.
        self._internal_updated_at = saved.get("updatedAt")
        # The next save starts from what was just stored.
        self._set_loaded_spec(spec)
        self._bind_saved(pieces)

    def _set_loaded_spec(self, spec: dict) -> None:
        """Keep `spec` as the spec the next save starts from: as a tree of
        the generated read models (`_loaded_model`) and as the dict that tree
        dumps to (`_loaded_spec`). A spec the read contract rejects has no
        tree and is kept as it is."""
        tree = _spec_tree.parse(spec)
        self._loaded_model = tree
        self._loaded_spec = spec if tree is None else _spec_tree.dump(tree)

    def save_as_new_view(self):
        """
        Save the current workspace as a new view to W&B.

        Returns:
            Workspace: The updated workspace with the saved internal name and ID.
        """
        self._warn_before_save()
        view = self._view_record()

        # Generate a new view name and ID
        view.name = _view_names._generate_view_name()
        view.id = ""

        view.raw_spec, pieces = self._spec_to_save()
        resp = _api.upsert_view2(view)
        self._set_saved_view(resp["upsertView"]["view"], view.raw_spec, pieces)

        wandb.termlog(f"View saved: {self.url}")
        return self
