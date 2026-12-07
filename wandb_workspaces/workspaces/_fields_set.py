"""Which public fields of an object the user set since it was loaded.

A save applies the user's edits onto the spec the workspace was loaded from,
and finds most of them by comparing what the objects describe now with what
they described right after loading. One edit that comparison cannot see is a
field set to the value it already had, which matters when the stored spec
lacks the key: the user asked for the SDK's default to be written, and
nothing changed. So the registered classes record the names of the fields
set since load, and a save writes those whether or not their value moved.

This is pydantic's `model_fields_set` for the SDK's public classes, which are
pydantic dataclasses and have no such record of their own. Only assignments
are recorded, not constructor arguments.

`register` lists a class here with its path table and wraps the class's
`__setattr__`. Pydantic installs its own `__setattr__` on each dataclass with
`validate_assignment`, which shadows one inherited from a base class, so the
wrapping is done on the finished class: `interface.py` registers its classes
after defining them, and the class definitions carry nothing. The record is a
set kept in the instance's `__dict__` under `_fields_set`. It is not a
dataclass field, so it is no part of `__init__`, `__eq__`, `repr`,
`dataclasses.fields()` or `dataclasses.asdict()`. Private attributes are not
recorded; the record is cleared after a load and after a save.
"""

from typing import Any, Dict, Iterable, List, Set, Tuple

RECORD = "_fields_set"
SCALARS = (bool, int, float, str, type(None))

Path = Tuple[Any, ...]
PathTable = Dict[str, Tuple[Path, ...]]

# Each registered class with where its scalar fields land in the spec.
_TABLES: Dict[type, PathTable] = {}


def register(cls: type, table: PathTable) -> None:
    """Record every public attribute set on an instance of `cls`, and write
    the ones in `table` at save. A class with an empty table is registered
    for the objects it holds: assigning one of those sets all its fields."""
    _TABLES[cls] = table
    base_setattr: Any = cls.__setattr__

    def __setattr__(self: Any, name: str, value: Any) -> None:
        # Assigning an object back to itself (`s.layout_settings =
        # s.layout_settings`) is not an edit; assigning a scalar is, even to
        # the value it had, as that is how a default gets written.
        same_object = (
            not name.startswith("_")
            and not isinstance(value, SCALARS)
            and self.__dict__.get(name) is value
        )
        base_setattr(self, name, value)
        if not name.startswith("_") and not same_object:
            self.__dict__.setdefault(RECORD, set()).add(name)

    setattr(cls, "__setattr__", __setattr__)


def fields_set(obj: Any) -> Set[str]:
    """The public fields set on `obj` since its record was last cleared."""
    return set(obj.__dict__.get(RECORD, ()))


def clear(objs: Iterable[Any]) -> None:
    """Forget the fields set on each of `objs`."""
    for obj in objs:
        obj.__dict__.pop(RECORD, None)


def paths_set(obj: Any, whole: bool = False, prefix: Path = ()) -> List[Path]:
    """The paths of the fields set on `obj`, per its class's table, under
    `prefix`; every path in the table when `whole` (the object itself was
    assigned)."""
    table = next((_TABLES[cls] for cls in type(obj).__mro__ if cls in _TABLES), None)
    if table is None:
        raise TypeError(f"{type(obj).__name__} has no table of spec paths")
    names = table.keys() if whole else fields_set(obj)
    return [prefix + path for name in names for path in table.get(name, ())]


# Where each scalar field lands in the spec, for the fields the user set:
# those are written whether or not their value moved. Paths are
# relative to the spec root, a section, or the run set. List and dict fields
# are left to the comparison, as their default is empty.
_WORKSPACE_LINE_PLOT = ("section", "workspaceSettings", "linePlot")
WORKSPACE_SETTING_PATHS: PathTable = {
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
        ("section", "workspaceSettings", "sortAlphabetically"),
        ("section", "panelBankConfig", "settings", "sortAlphabetically"),
    ),
    "group_by_prefix": (
        ("section", "workspaceSettings", "autoOrganizePrefix"),
        ("section", "panelBankConfig", "settings", "autoOrganizePrefix"),
    ),
}
SECTION_PATHS: PathTable = {
    "name": (("name",),),
    "is_open": (("isOpen",),),
    "pinned": (("pinned",),),
}
SECTION_LAYOUT_PATHS: PathTable = {
    "columns": (("flowConfig", "columnsPerPage"),),
    "rows": (("flowConfig", "rowsPerPage"),),
}
_SECTION_LINE_PLOT = ("sectionSettings", "linePlot")
SECTION_PANEL_SETTING_PATHS: PathTable = {
    "x_axis": (_SECTION_LINE_PLOT + ("xAxis",),),
    "x_min": (_SECTION_LINE_PLOT + ("xAxisMin",),),
    "x_max": (_SECTION_LINE_PLOT + ("xAxisMax",),),
    "smoothing_type": (_SECTION_LINE_PLOT + ("smoothingType",),),
    "smoothing_weight": (_SECTION_LINE_PLOT + ("smoothingWeight",),),
}
RUNSET_PATHS: PathTable = {
    "query": (("search", "query"),),
    "regex_query": (("search", "isRegex"),),
    "baseline_run": (("baselineRunId",),),
}
