"""How the spec a save sends is assembled.

For a workspace made in the SDK that is the rebuilt spec: what its objects
describe, in the shape the app writes. For a loaded workspace it is the spec
as loaded with the user's edits applied (`_spec_edits`), so everything the
SDK does not model is sent back as it was stored. `spec_to_save` is the
entry point; the rest are its steps, in the order it takes them.
"""

from __future__ import annotations

import copy
import importlib.metadata
import logging
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import wandb

from wandb_workspaces import expr
from wandb_workspaces.reports.v2.internal import _generate_name

from . import _contract, _fields_set, _modern_settings, _spec_edits, internal

if TYPE_CHECKING:
    from .interface import Workspace

logger = logging.getLogger(__name__)

# Where a user can report a warning about the spec a save wrote.
ISSUES_URL = "https://github.com/wandb/wandb-workspaces/issues"

# The app keeps the section that holds hidden panels last in every workspace.
HIDDEN_PANELS = "Hidden Panels"

# What a panel's `layout` dumps as when nobody set one. The app strips layout
# from workspace panels on load, so a save does not write this default.
DEFAULT_PANEL_LAYOUT = internal.Layout().model_dump(by_alias=True)


def spec_to_save(workspace: Workspace, view: internal.View) -> Tuple[dict, dict]:
    """`(rebuilt, spec)`: what the SDK's objects describe, and the spec to
    send. For a loaded workspace that is the loaded spec with the user's
    edits applied, so fields the SDK does not model survive; for a new one
    it is the rebuilt spec."""
    rebuilt = rebuilt_spec(workspace, view)
    if workspace._loaded_spec is None or workspace._loaded_rebuild is None:
        spec = rebuilt
    else:
        # An edit to a setting must write the whole modern block the app
        # would migrate the stored legacy block to, not the SDK's dump of
        # it: seed that block, apply the edits, and take the seed back
        # out where no edit reached it.
        loaded = copy.deepcopy(workspace._loaded_spec)
        seeds = _modern_settings.seed_modern_blocks(loaded)
        # The SDK models the first run set only; the others are sent as
        # loaded.
        other_run_sets = loaded["section"]["runSets"][1:]
        del loaded["section"]["runSets"][1:]
        spec = _spec_edits.apply_edits(
            loaded,
            workspace._loaded_rebuild,
            rebuilt,
            moved=loaded_items_by_id(workspace, loaded, rebuilt),
            aliases={
                ("__id__", copy_id): ("__id__", original_id)
                for (original_id, _), copy_id in workspace._copy_ids.items()
            },
        )
        if spec is loaded:
            spec = dict(loaded)
        _spec_edits.force_paths(spec, rebuilt, paths_set(workspace))
        write_edited_legacy_filters(spec, workspace._loaded_rebuild, rebuilt)
        write_run_set_id_for_new_group_colors(spec, workspace._loaded_rebuild, rebuilt)
        spec["section"] = {
            **spec["section"],
            "runSets": list(spec["section"]["runSets"]) + other_run_sets,
        }
        _modern_settings.unseed_untouched(spec, seeds)
        mark_edited_auto_panels(workspace, spec)
    return rebuilt, spec


FILTERS_PATH = ("section", "runSets", 0, "filters")


def write_edited_legacy_filters(spec: dict, before: dict, after: dict) -> None:
    """Write the whole filter when the user changed it and the stored one is
    in the legacy tree format. Both rebuilds hold the filter in the v2
    format, so their difference applied onto the stored legacy tree would
    leave a mix of the two: the legacy root with v2 items in it and no
    format marker. A stored filter the user did not change stays as stored,
    legacy or not; the app converts a legacy one when it next saves."""
    found, stored = _spec_edits.value_at(spec, FILTERS_PATH)
    if not found or expr.is_filter_v2(stored):
        return
    _, filters_before = _spec_edits.value_at(before, FILTERS_PATH)
    found_after, filters_after = _spec_edits.value_at(after, FILTERS_PATH)
    if found_after and filters_after != filters_before:
        _spec_edits.set_at(spec, FILTERS_PATH, copy.deepcopy(filters_after))


RUN_SET_ID_PATH = ("section", "runSets", 0, "id")
RUN_COLORS_PATH = ("section", "customRunColors")


def write_run_set_id_for_new_group_colors(
    spec: dict, before: dict, after: dict
) -> None:
    """A group color is keyed by its run set's id. A stored run set with no
    id gets one in both rebuilds, so the id is not in their difference; when
    this save adds a group color keyed by it, the id is written too, or the
    color would point at a run set the spec does not have."""
    _, stored_id = _spec_edits.value_at(spec, RUN_SET_ID_PATH)
    _, run_set_id = _spec_edits.value_at(after, RUN_SET_ID_PATH)
    if stored_id or not run_set_id:
        return
    _, colors_before = _spec_edits.value_at(before, RUN_COLORS_PATH)
    _, colors_after = _spec_edits.value_at(after, RUN_COLORS_PATH)
    added = set(colors_after or {}) - set(colors_before or {})
    if any(run_set_id in key for key in added):
        _spec_edits.set_at(spec, RUN_SET_ID_PATH, run_set_id)


def rebuilt_spec(workspace: Workspace, view: Optional[internal.View] = None) -> dict:
    """The spec the SDK's objects describe, in the shape the app writes
    for hand-made content.

    The internal models still write the legacy shapes, so this moves the
    workspace settings into `workspaceSettings` and each section's into
    `sectionSettings`, as the app's load would, and drops what the app
    does not write: the default panel layout, `type` on sections, the
    layout and settings of the two app-managed sections, and the root
    keys the app only carries through from older specs.
    """
    if view is None:
        view = workspace._to_model()
    spec = view.spec.model_dump(by_alias=True, exclude_none=True)
    spec.pop("vizExpanded", None)
    spec.pop("libraryExpanded", None)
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
        if bank_section.get("__id__") == workspace._hidden_panels_id:
            app_managed.append(bank_section)
            continue
        legacy = bank_section.pop("localPanelSettings", None)
        if legacy:
            bank_section["sectionSettings"] = _modern_settings.organized_from_legacy(
                legacy
            )
        for panel in bank_section["panels"]:
            if panel.get("layout") == DEFAULT_PANEL_LAYOUT:
                del panel["layout"]
    for bank_section in app_managed:
        for key in ("type", "flowConfig", "localPanelSettings"):
            bank_section.pop(key, None)
    give_copies_their_own_id(workspace, section["panelBankConfig"]["sections"])
    return spec


def section_order(workspace: Workspace) -> List[int]:
    """The order a save writes `sections` in, as indexes into the list.

    The app keeps Hidden Panels last, so that is where it goes whenever
    the user added, removed or reordered sections. A list left as loaded
    keeps the stored order, Hidden Panels wherever it was, so an edit
    elsewhere does not move sections about."""
    sections = workspace.sections
    if [s._ensure_id() for s in sections] == workspace._loaded_section_ids:
        return list(workspace._loaded_section_order)
    indexes = range(len(sections))
    return [i for i in indexes if sections[i].name != HIDDEN_PANELS] + [
        i for i in indexes if sections[i].name == HIDDEN_PANELS
    ]


def give_copies_their_own_id(workspace: Workspace, bank_sections: List[dict]) -> None:
    """A deep-copied section or panel, or the same object listed twice,
    would share its original's `__id__`, which the app and the save key
    on. The first keeps the id; each later one gets its own, kept in
    `_copy_ids` so it is the same on every save."""
    seen: Dict[str, int] = {}
    for bank_section in bank_sections:
        for node in [bank_section, *bank_section.get("panels", [])]:
            node_id = node.get("__id__")
            if not isinstance(node_id, str) or not node_id:
                continue
            earlier = seen.get(node_id, 0)
            seen[node_id] = earlier + 1
            if earlier:
                key = (node_id, earlier)
                if key not in workspace._copy_ids:
                    workspace._copy_ids[key] = _generate_name()
                node["__id__"] = workspace._copy_ids[key]


def loaded_items_by_id(
    workspace: Workspace, loaded: dict, rebuilt: dict
) -> _spec_edits.Moved:
    """Each loaded section and panel by id, so a panel moved to another
    section is still matched to the panel it was loaded as, and a copy
    starts from what it was copied from (see `_spec_edits.moved_items`)."""

    def sections(spec: dict) -> List[dict]:
        return spec["section"]["panelBankConfig"]["sections"]

    loaded_sections = sections(loaded)
    before_sections = sections(workspace._loaded_rebuild or {})
    loaded_lists = [loaded_sections]
    before_lists = [before_sections]
    # Paired as the merge pairs them, not by id alone: the rebuild gives an
    # id to a section stored without one, so its id is not in the loaded spec.
    pairs = _spec_edits.pair_loaded(loaded_sections, before_sections)
    for before, index in zip(before_sections, pairs):
        if index is not None:
            loaded_lists.append(loaded_sections[index].get("panels") or [])
            before_lists.append(before.get("panels") or [])
    after_lists = [sections(rebuilt)]
    after_lists += [s.get("panels") or [] for s in sections(rebuilt)]
    return _spec_edits.moved_items(loaded_lists, before_lists, after_lists)


def paths_set(workspace: Workspace) -> List[Tuple[Any, ...]]:
    """Where the scalar fields the user set since load land in the spec.
    A save writes those whether or not their value moved, so a field set
    to the SDK's default is written when the loaded spec lacks the key."""
    own = _fields_set.fields_set(workspace)
    paths = _fields_set.paths_set(workspace.settings, whole="settings" in own)
    paths += _fields_set.paths_set(
        workspace.runset_settings,
        whole="runset_settings" in own,
        prefix=("section", "runSets", 0),
    )
    # The rebuilt sections are in `section_order`.
    for position, index in enumerate(section_order(workspace)):
        section = workspace.sections[index]
        prefix = ("section", "panelBankConfig", "sections", position)
        own = _fields_set.fields_set(section)
        paths += _fields_set.paths_set(section, prefix=prefix)
        paths += _fields_set.paths_set(
            section.layout_settings,
            whole="layout_settings" in own,
            prefix=prefix,
        )
        paths += _fields_set.paths_set(
            section.panel_settings,
            whole="panel_settings" in own,
            prefix=prefix,
        )
    return paths


def tracked_objects(workspace: Workspace) -> List[Any]:
    """Every object whose set fields are recorded (see _fields_set)."""
    objects: List[Any] = [workspace, workspace.settings, workspace.runset_settings]
    for section in workspace.sections:
        objects += [section, section.layout_settings, section.panel_settings]
    return objects


def mark_edited_auto_panels(workspace: Workspace, spec: dict) -> None:
    """In a section the app fills itself (`isPanelsAuto: true`), the
    app's own save keeps only panels marked `isAuto: false` and
    regenerates the rest, so an edit to a loaded auto panel would be
    lost. Mark such a panel custom in the spec to send. A panel sent as
    loaded is left alone, so saving again changes nothing. (A new panel
    is marked when it is built; see `Section._to_model`.)"""
    loaded_section = (workspace._loaded_spec or {}).get("section") or {}
    loaded_sections = {
        s.get("__id__") or s.get("name"): s
        for s in (loaded_section.get("panelBankConfig") or {}).get("sections") or []
        if isinstance(s, dict)
    }
    for section in spec["section"]["panelBankConfig"]["sections"]:
        if section.get("isPanelsAuto") is not True:
            continue
        loaded = loaded_sections.get(section.get("__id__") or section.get("name"))
        loaded_panels = {
            p.get("__id__"): p
            for p in (loaded or {}).get("panels") or []
            if isinstance(p, dict)
        }
        panels = section.get("panels") or []
        for i, panel in enumerate(panels):
            if not isinstance(panel, dict) or panel.get("isAuto") is not None:
                continue
            if panel != loaded_panels.get(panel.get("__id__")):
                panels[i] = {**panel, "isAuto": False}


def warn_write_errors(spec: dict, loaded: Optional[dict]) -> None:
    """Check `spec`, the spec a save has just sent, against the write
    contract. `loaded` is the spec the workspace had loaded before the save.
    `save()` calls this once the server has accepted the spec and the
    workspace has recorded the save. The check only reports, so if it fails
    itself that goes to the debug log and the save stands."""
    try:
        _warn_write_errors(spec, loaded or {})
    except Exception:
        logger.debug(
            "The check of the saved workspace against the view spec schema failed.",
            exc_info=True,
        )


def _warn_write_errors(spec: dict, loaded: dict) -> None:
    """Keys carried over from the loaded spec are sent as they were, as the
    app does, and the server rewrites them; there is nothing for the user to
    do about them, so they are a debug log. A value this save wrote that
    fails the contract is warned about. The check cannot tell why it fails:
    the SDK may write something the app does not use, the pinned schema
    may be behind the app, or the user may have passed the value in. So
    the warning says what was found and where, and blames nothing."""
    errors = _contract.write_errors(spec)
    if not errors:
        return
    carried, produced = [], []
    for error in errors:
        path = error[0]
        found, value = _spec_edits.value_at(spec, path)
        loaded_found, loaded_value = _spec_edits.value_at(loaded, path)
        if found and loaded_found and value == loaded_value:
            carried.append(path)
        else:
            produced.append(error)
    if produced:
        wandb.termwarn(write_warning(spec, produced))
        logger.debug(
            "The values this save wrote outside the view spec schema's write "
            "contract, by path:\n%s",
            _spec_edits.format_path_lines([path for path, _ in produced], limit=50),
        )
    if carried:
        logger.debug(
            "%d field(s) loaded with this workspace are outside the view spec "
            "schema's write contract and were sent back as loaded:\n%s",
            len(carried),
            _spec_edits.format_path_lines(carried),
        )


def write_warning(spec: dict, produced: List[_contract.ContractError]) -> str:
    """What the user is told about the values a save wrote that the write
    contract rejects. It is shown once the server has accepted the spec,
    just before the SDK's own "View saved" line."""
    one = len(produced) == 1
    return (
        f"{len(produced)} value{'' if one else 's'} in the saved workspace "
        f"{'does' if one else 'do'} not match the view spec schema\n"
        f"this SDK version checks against (wandb-workspaces {_sdk_version()}).\n\n"
        f"{_contract.describe(spec, produced)}\n\n"
        f"If the workspace looks wrong in the app, please report this "
        f"message:\n{ISSUES_URL}"
    )


def _sdk_version() -> str:
    try:
        return importlib.metadata.version("wandb-workspaces")
    except importlib.metadata.PackageNotFoundError:
        return "unknown version"
