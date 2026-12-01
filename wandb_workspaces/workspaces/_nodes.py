"""Each public object is bound to a node of the loaded spec; a save is
assembled from the nodes.

A loaded workspace keeps the spec the server stored (`Workspace._loaded_spec`)
and hands its parts out. The `Workspace` is bound to the root, everything but
the sections list and the run sets list, and to the first run set. Each
`Section` is bound to its entry in the sections list, minus its panels. Each
panel object is bound to its entry in a section's panels, found by the
object's identity (`Workspace._panel_nodes`). Next to its node each object
keeps its loaded rebuild: what it described right after loading.

At save, `rebuild_by_node` splits what the objects describe now into the same
nodes, and `edited_spec` applies, node by node, the difference between the
loaded rebuild and the current one onto a deep copy of the node (the overlay
in `_spec_edits`), plus the fields the user assigned since load
(`_assignments`), which are written whether or not their value moved. The
spec to send is reassembled from the nodes: the root, the sections in order
with their panels, the first run set edited and the others as loaded.

Because a node follows its object, a panel moved to another section keeps
everything the SDK does not model, a run set beyond the first is never
touched, and a field set to the SDK's default is written when the stored
spec lacks it. A copy of a section or panel, or the same object listed
twice, is new content under a fresh id.

`bind_loaded` and `bind_saved` hand the nodes out after a load and after a
save.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any, Dict, List, NamedTuple, Optional, Set, Tuple

from wandb_workspaces.reports.v2.internal import _generate_name

from . import _assignments, _modern_settings, _spec_edits

if TYPE_CHECKING:
    from .interface import Section, Workspace

# The app keeps the section that holds hidden panels last in every workspace.
HIDDEN_PANELS = "Hidden Panels"

Path = Tuple[Any, ...]
PathTable = Dict[str, Tuple[Path, ...]]

# Where each scalar field of the public objects lands in its node, for the
# fields the user assigned (see _assignments): those are written whether or
# not their value moved, so a default the stored spec lacks is written when
# asked for. Paths are relative to the node: the root, a section, the run
# set. List and dict fields are left to the comparison, as their default is
# empty.
_WORKSPACE_LINE_PLOT = ("section", _modern_settings.WORKSPACE_BLOCK, "linePlot")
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
        ("section", _modern_settings.WORKSPACE_BLOCK, "sortAlphabetically"),
        ("section", "panelBankConfig", "settings", "sortAlphabetically"),
    ),
    "group_by_prefix": (
        ("section", _modern_settings.WORKSPACE_BLOCK, "autoOrganizePrefix"),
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
_SECTION_LINE_PLOT = (_modern_settings.SECTION_BLOCK, "linePlot")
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


class RebuiltNodes(NamedTuple):
    """What the objects describe now, split into the nodes they are bound to.
    `root` is the spec without its sections and run sets; `sections` pairs
    each section as the save orders them with its object, its dump without
    panels, and its panels' dumps, the object being None for the Hidden
    Panels section a workspace made in the SDK gets; `run_set` is the first
    run set."""

    root: dict
    sections: List[Tuple[Optional[Section], dict, List[dict]]]
    run_set: dict


# A panel's binding: the object, its node, and its loaded rebuild.
PanelNode = Tuple[Any, dict, dict]


def assigned_paths(obj: Any, table: PathTable, whole: bool = False) -> List[Path]:
    """The paths of the fields assigned on `obj`, per `table`; every path in
    the table when `whole` (the object itself was assigned)."""
    names = table.keys() if whole else _assignments.assigned(obj)
    return [path for name in names for path in table.get(name, ())]


def with_unique_id(node: dict, emitted: Set[str]) -> dict:
    """`node` with an `__id__` no other section or panel of this save has:
    a copied section or panel, or one listed twice, would otherwise share
    its original's id, and the app and the overlay key on it."""
    node_id = node.get("__id__")
    if isinstance(node_id, str) and node_id:
        if node_id in emitted:
            node = {**node, "__id__": _generate_name()}
        emitted.add(node["__id__"])
    return node


# Splitting what the objects describe


def ordered_sections(workspace: Workspace) -> Tuple[List[Section], bool]:
    """The section objects in the order a save writes them, and whether a
    Hidden Panels section the objects do not hold follows them: the one a
    workspace made in the SDK gets.

    The app keeps Hidden Panels last, so that is where it goes whenever the
    user added, removed or reordered sections. A section list left as loaded
    keeps the stored order, Hidden Panels wherever it was, so an edit
    elsewhere does not move sections about."""
    sections = workspace.sections
    hidden = [s for s in sections if s.name == HIDDEN_PANELS]
    shown = [s for s in sections if s.name != HIDDEN_PANELS]
    synthesized = not hidden and (
        workspace._loaded_spec is None or bool(workspace._hidden_panels_id)
    )
    loaded_order = workspace._loaded_section_order
    as_loaded = loaded_order is not None and loaded_order == [id(s) for s in sections]
    return (list(sections) if as_loaded else shown + hidden), synthesized


def rebuild_by_node(workspace: Workspace) -> RebuiltNodes:
    """The rebuilt spec, split into the nodes the objects are bound to."""
    rebuilt = workspace._rebuilt_spec()
    section = rebuilt["section"]
    bank_sections = section["panelBankConfig"].pop("sections")
    run_sets = section.pop("runSets")
    ordered, synthesized = ordered_sections(workspace)
    objects: List[Optional[Section]] = list(ordered)
    if synthesized:
        objects.append(None)
    if len(objects) != len(bank_sections):
        raise RuntimeError(
            "the rebuilt sections do not line up with the section objects"
        )
    sections = []
    for obj, dump in zip(objects, bank_sections):
        panels = dump.pop("panels", [])
        sections.append((obj, dump, panels))
    return RebuiltNodes(root=rebuilt, sections=sections, run_set=run_sets[0])


# Assembling the spec to send


def new_spec(rebuilt: RebuiltNodes) -> dict:
    """The spec for a workspace made in the SDK: what the objects describe."""
    spec = rebuilt.root
    spec["section"]["panelBankConfig"]["sections"] = [
        {**dump, "panels": panels} for _, dump, panels in rebuilt.sections
    ]
    spec["section"]["runSets"] = [rebuilt.run_set]
    return spec


def edited_spec(workspace: Workspace, rebuilt: RebuiltNodes) -> dict:
    """The loaded spec with each node's edits applied, reassembled."""
    loaded = workspace._loaded_spec or {}
    loaded_section = loaded.get("section") or {}
    loaded_bank = loaded_section.get("panelBankConfig") or {}
    loaded_bank_sections = [
        s for s in loaded_bank.get("sections") or [] if isinstance(s, dict)
    ]

    # The root: everything but the sections and the run sets, which are
    # assembled from their objects below. An edit to a setting must write
    # the whole modern block the app would migrate the stored legacy block
    # to, not the SDK's dump of it: seed that block, apply the edits, and
    # take the seed back out where no edit reached it.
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
    loaded_rebuild = (
        workspace._root_loaded_rebuild
        if workspace._root_loaded_rebuild is not None
        else rebuilt.root
    )
    spec = _spec_edits.apply_edits(root, loaded_rebuild, rebuilt.root)
    _spec_edits.force_paths(spec, rebuilt.root, root_assigned_paths(workspace))
    _modern_settings.unseed(spec["section"], _modern_settings.WORKSPACE_BLOCK, seed)

    # The sections, in the order the save writes them. The Hidden Panels
    # section a workspace made in the SDK got on its first save has no
    # object; it is sent as loaded.
    by_id = {s.get("__id__"): s for s in loaded_bank_sections if s.get("__id__")}
    seen: Set[int] = set()
    emitted: Set[str] = set()
    sections = []
    for section, dump, panel_dumps in rebuilt.sections:
        if section is not None:
            sections.append(
                edited_section(
                    section, dump, panel_dumps, workspace._panel_nodes, seen, emitted
                )
            )
            continue
        hidden_id = workspace._hidden_panels_id
        node = by_id.get(hidden_id) if hidden_id else None
        if node is not None:
            sections.append(copy.deepcopy(node))
        else:
            sections.append({**dump, "panels": panel_dumps})
    spec["section"]["panelBankConfig"]["sections"] = sections

    # The run sets: the first is bound to the workspace, the others are sent
    # as loaded.
    run_sets = copy.deepcopy(list(loaded_section.get("runSets") or []))
    if (
        workspace._runset_node is not None
        and run_sets
        and isinstance(run_sets[0], dict)
    ):
        loaded_rebuild = (
            workspace._runset_loaded_rebuild
            if workspace._runset_loaded_rebuild is not None
            else rebuilt.run_set
        )
        merged = _spec_edits.apply_edits(run_sets[0], loaded_rebuild, rebuilt.run_set)
        _spec_edits.force_paths(
            merged, rebuilt.run_set, runset_assigned_paths(workspace)
        )
        run_sets[0] = merged
    else:
        run_sets = [rebuilt.run_set] + run_sets[1:]
    spec["section"]["runSets"] = run_sets
    return spec


def edited_section(
    section: Section,
    dump: dict,
    panel_dumps: List[dict],
    panel_nodes: Dict[int, PanelNode],
    seen: Set[int],
    emitted: Set[str],
) -> dict:
    """`section`'s node with its edits applied and its panels assembled. A
    section without a node, or the same object listed a second time, is new
    content; a copy of a loaded section keeps its node's content under a
    fresh id."""
    if section._node is None or id(section) in seen:
        result = dict(dump)
    else:
        node = copy.deepcopy(section._node)
        node.pop("panels", None)
        seed = _modern_settings.seed_section_settings(node)
        loaded_rebuild = (
            section._loaded_rebuild if section._loaded_rebuild is not None else dump
        )
        result = _spec_edits.apply_edits(node, loaded_rebuild, dump)
        _spec_edits.force_paths(result, dump, section_assigned_paths(section))
        _modern_settings.unseed(result, _modern_settings.SECTION_BLOCK, seed)
    seen.add(id(section))
    result = with_unique_id(result, emitted)
    auto = result.get("isPanelsAuto") is True
    result["panels"] = [
        edited_panel(panel_nodes, panel, panel_dump, auto, seen, emitted)
        for panel, panel_dump in zip(section.panels, panel_dumps)
    ]
    return result


def edited_panel(
    panel_nodes: Dict[int, PanelNode],
    panel: Any,
    dump: dict,
    auto_section: bool,
    seen: Set[int],
    emitted: Set[str],
) -> dict:
    """`panel`'s node with its edits applied, wherever the panel is now. In
    a section the app fills itself (`isPanelsAuto: true`) the app's own save
    keeps only panels marked `isAuto: false` and regenerates the rest, so an
    edited panel there is marked custom; one sent as loaded is left alone, so
    saving again changes nothing. A panel without a node (one made in the
    SDK, or a copy), or the same object listed a second time, is new
    content, under a fresh id if its own is taken."""
    bound = panel_nodes.get(id(panel))
    if bound is None or bound[0] is not panel or id(panel) in seen:
        result = dict(dump)
    else:
        _, node, loaded_rebuild = bound
        node = copy.deepcopy(node)
        result = _spec_edits.apply_edits(node, loaded_rebuild, dump)
        if auto_section and result != node and result.get("isAuto") is None:
            result = {**result, "isAuto": False}
    seen.add(id(panel))
    return with_unique_id(result, emitted)


def root_assigned_paths(workspace: Workspace) -> List[Path]:
    whole = "settings" in _assignments.assigned(workspace)
    return assigned_paths(workspace.settings, WORKSPACE_SETTING_PATHS, whole=whole)


def section_assigned_paths(section: Section) -> List[Path]:
    assigned = _assignments.assigned(section)
    paths = assigned_paths(section, SECTION_PATHS)
    paths += assigned_paths(
        section.layout_settings,
        SECTION_LAYOUT_PATHS,
        whole="layout_settings" in assigned,
    )
    paths += assigned_paths(
        section.panel_settings,
        SECTION_PANEL_SETTING_PATHS,
        whole="panel_settings" in assigned,
    )
    return paths


def runset_assigned_paths(workspace: Workspace) -> List[Path]:
    whole = "runset_settings" in _assignments.assigned(workspace)
    return assigned_paths(workspace.runset_settings, RUNSET_PATHS, whole=whole)


# Binding


def tracked_objects(workspace: Workspace) -> List[Any]:
    """Every object whose assignments are recorded, for clearing the record."""
    objects: List[Any] = [workspace, workspace.settings, workspace.runset_settings]
    objects += list(workspace.runset_settings.run_settings.values())
    for section in workspace.sections:
        objects += [section, section.layout_settings, section.panel_settings]
    return objects


def bind_loaded(workspace: Workspace) -> None:
    """Bind each object to its node of the spec just loaded and record what
    it describes now, so the next save applies only the edits made since.
    The loaded sections are in the objects' order."""
    rebuilt = rebuild_by_node(workspace)
    dumps = {
        id(section): (dump, panels)
        for section, dump, panels in rebuilt.sections
        if section is not None
    }
    section_dict = (workspace._loaded_spec or {}).get("section") or {}
    nodes = (section_dict.get("panelBankConfig") or {}).get("sections") or []
    panel_nodes: Dict[int, PanelNode] = {}
    for section, node in zip(workspace.sections, nodes):
        if not isinstance(node, dict):
            continue
        dump, panel_dumps = dumps[id(section)]
        object.__setattr__(section, "_node", node)
        object.__setattr__(section, "_loaded_rebuild", dump)
        for panel, panel_dump, panel_node in zip(
            section.panels, panel_dumps, node.get("panels") or []
        ):
            panel_nodes[id(panel)] = (panel, panel_node, panel_dump)
    _finish_binding(workspace, rebuilt, panel_nodes, section_dict)


def bind_saved(workspace: Workspace, rebuilt: RebuiltNodes) -> None:
    """After a save, bind each object to its entry in the spec just sent, in
    the order it was assembled."""
    section_dict = (workspace._loaded_spec or {}).get("section") or {}
    nodes = (section_dict.get("panelBankConfig") or {}).get("sections") or []
    panel_nodes: Dict[int, PanelNode] = {}
    bound: Set[int] = set()
    for (section, dump, panel_dumps), node in zip(rebuilt.sections, nodes):
        if section is None or id(section) in bound or not isinstance(node, dict):
            continue
        bound.add(id(section))
        object.__setattr__(section, "_node", node)
        object.__setattr__(section, "_loaded_rebuild", dump)
        for panel, panel_dump, panel_node in zip(
            section.panels, panel_dumps, node.get("panels") or []
        ):
            if id(panel) in bound:
                continue
            bound.add(id(panel))
            panel_nodes[id(panel)] = (panel, panel_node, panel_dump)
    _finish_binding(workspace, rebuilt, panel_nodes, section_dict)


def _finish_binding(
    workspace: Workspace,
    rebuilt: RebuiltNodes,
    panel_nodes: Dict[int, PanelNode],
    section_dict: dict,
) -> None:
    # Private fields are set with object.__setattr__ to step around the
    # validated setter, which would copy each node.
    object.__setattr__(workspace, "_root_loaded_rebuild", rebuilt.root)
    object.__setattr__(workspace, "_panel_nodes", panel_nodes)
    object.__setattr__(
        workspace, "_loaded_section_order", [id(s) for s in workspace.sections]
    )
    run_sets = section_dict.get("runSets") or []
    node = run_sets[0] if run_sets and isinstance(run_sets[0], dict) else None
    object.__setattr__(workspace, "_runset_node", node)
    object.__setattr__(workspace, "_runset_loaded_rebuild", rebuilt.run_set)
    _assignments.clear(tracked_objects(workspace))
