"""How the spec a save sends is assembled.

For a workspace made in the SDK that is the rebuilt spec: what its objects
describe, in the shape the app writes. For a loaded workspace it is a
three-way merge (`_spec_edits`): the spec as loaded, with the difference
between the SDK's rebuild at load (the base, kept in `Baseline`) and its
rebuild now applied onto it, so everything the SDK does not model is sent
back as it was stored. `spec_to_save` is the
entry point; the rest are its steps, in the order it takes them.
"""

from __future__ import annotations

import copy
import dataclasses
import importlib.metadata
import logging
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import wandb

from wandb_workspaces import expr
from wandb_workspaces.reports.v2.internal import _generate_name
from wandb_workspaces.utils.colors import is_valid_color

from . import _contract, _fields_set, _modern_settings, _spec_edits, internal
from ._run_color_groups import parse_run_color_group_key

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


@dataclasses.dataclass(frozen=True)
class Baseline:
    """What a workspace was last loaded or saved as: what a save compares
    with to tell what the user changed. One object, replaced whole by
    `record_load` and `record_save`. A workspace made in the SDK has an
    empty one until its first save."""

    # The spec as stored, and what `rebuilt_spec` returned for it then, so
    # a save can tell an edit from a default.
    spec: Optional[dict] = None
    rebuild: Optional[dict] = None
    # The ids of the sections then, and the order the stored spec holds
    # them in, as indexes into `sections` (see `section_order`).
    section_ids: Optional[List[str]] = None
    section_order: List[int] = dataclasses.field(default_factory=list)
    # The run set's `selections` as loaded, and which runs were hidden: with
    # `root: 0` the tree lists the visible runs, and a save edits that list.
    selections: Optional[dict] = None
    run_disabled: Dict[str, bool] = dataclasses.field(default_factory=dict)


def record_load(
    workspace: Workspace,
    spec: dict,
    selections: dict,
    run_disabled: Dict[str, bool],
) -> None:
    """Make the workspace's baseline what was just loaded."""
    baseline = Baseline(
        spec=spec,
        section_ids=[s._ensure_id() for s in workspace.sections],
        section_order=list(range(len(workspace.sections))),
        selections=selections,
        run_disabled=run_disabled,
    )
    # The rebuild reads the section order from the baseline.
    workspace._baseline = baseline
    workspace._baseline = dataclasses.replace(baseline, rebuild=rebuilt_spec(workspace))
    _fields_set.clear(tracked_objects(workspace))


def record_save(workspace: Workspace, spec: dict, rebuilt: dict) -> None:
    """Make the workspace's baseline what was just saved, so the next save
    starts from it. What was loaded about the run selection is kept."""
    workspace._baseline = dataclasses.replace(
        workspace._baseline,
        spec=spec,
        rebuild=rebuilt,
        section_order=section_order(workspace),
        section_ids=[s._ensure_id() for s in workspace.sections],
    )
    _fields_set.clear(tracked_objects(workspace))


def spec_to_save(workspace: Workspace, view: internal.View) -> Tuple[dict, dict]:
    """`(rebuilt, spec)`: what the SDK's objects describe, and the spec to
    send. For a loaded workspace that is the loaded spec with the user's
    edits applied, so fields the SDK does not model survive; for a new one
    it is the rebuilt spec."""
    rebuilt = rebuilt_spec(workspace, view)
    baseline = workspace._baseline
    if baseline.spec is None or baseline.rebuild is None:
        spec = rebuilt
    else:
        # An edit to a setting must write the whole modern block the app
        # would migrate the stored legacy block to, not the SDK's dump of
        # it: seed that block, apply the edits, and take the seed back
        # out where no edit reached it.
        loaded = copy.deepcopy(baseline.spec)
        _modern_settings.seed_modern_blocks(loaded)
        # The SDK models the first run set only; the others are sent as
        # loaded.
        run_sets = _RunSets(loaded, baseline.rebuild)
        spec = _spec_edits.apply_edits(
            loaded,
            baseline.rebuild,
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
        write_edited_legacy_filters(spec, baseline.rebuild, rebuilt)
        write_run_set_id_for_new_group_colors(spec, baseline.rebuild, rebuilt)
        keep_stored_column_order(spec, baseline.spec, baseline.rebuild, rebuilt)
        run_sets.restore(spec)
        _modern_settings.unseed_untouched(spec)
        mark_edited_auto_panels(workspace, spec)
        mark_ready_when_sections_edited(workspace, spec)
    return rebuilt, without_invalid_colors(workspace, spec)


class _RunSets:
    """Leaves only the first run set in `loaded` for the merge, and puts the
    others back afterwards as they were stored.

    A spec stored with no first run set gets the one the SDK rebuilt at
    load, so an edit to the run set has somewhere to land; when no edit
    reached it, the spec gets back what it stored there."""

    _ABSENT = object()

    def __init__(self, loaded: dict, loaded_rebuild: dict) -> None:
        section = loaded["section"]
        stored = section.get("runSets", self._ABSENT)
        self.others: list = []
        self.stored: Any = self._ABSENT
        self.seed: Optional[list] = None
        if isinstance(stored, list) and stored:
            self.others = stored[1:]
            del stored[1:]
        else:
            self.stored = stored
            self.seed = copy.deepcopy(loaded_rebuild["section"]["runSets"][:1])
            section["runSets"] = copy.deepcopy(self.seed)

    def restore(self, spec: dict) -> None:
        section = dict(spec["section"])
        first = list(section["runSets"])
        if self.seed is None or first != self.seed:
            section["runSets"] = first + self.others
        elif self.stored is self._ABSENT:
            del section["runSets"]
        else:
            section["runSets"] = self.stored
        spec["section"] = section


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


COLUMN_ORDER_PATH = ("section", "runSets", 0, "runFeed", "columnOrder")


def keep_stored_column_order(
    spec: dict, stored: dict, before: dict, after: dict
) -> None:
    """The SDK models the pinned columns only, so both rebuilds hold just
    those as the column order. When the user changes them, the pinned
    columns are written first, in the user's order, and the other stored
    columns keep their order after them."""
    _, order_before = _spec_edits.value_at(before, COLUMN_ORDER_PATH)
    _, order_after = _spec_edits.value_at(after, COLUMN_ORDER_PATH)
    _, stored_order = _spec_edits.value_at(stored, COLUMN_ORDER_PATH)
    if order_before == order_after or not isinstance(stored_order, list):
        return
    pinned = list(order_after or [])
    rest = [column for column in stored_order if column not in pinned]
    _spec_edits.set_at(spec, COLUMN_ORDER_PATH, pinned + rest)


def without_invalid_colors(workspace: Workspace, spec: dict) -> dict:
    """`spec` without the run and group colors that are not colors, with
    a warning for each. This is the one place a save refuses one. The
    rebuilds describe what the objects hold, so a stored one the user
    left alone cancels out of their difference, one the user removed is
    removed by it, and one the user set is added by it; whichever way it
    reached the spec to send, it is taken out here.

    Entries the SDK does not read are left as stored: one that is not a
    string (the app keeps a `ref` to the view there), and a group color
    for another run set or grouping."""
    colors = (spec.get("section") or {}).get("customRunColors")
    if not isinstance(colors, dict):
        return spec
    unread = workspace.runset_settings._custom_run_colors_passthrough
    kept = {}
    for key, color in colors.items():
        if (
            isinstance(color, str)
            and color
            and key not in unread
            and not is_valid_color(color)
        ):
            wandb.termwarn(f"Omitting {_color_owner(key)}; {color!r} is not a color.")
        else:
            kept[key] = color
    if len(kept) == len(colors):
        return spec
    return {**spec, "section": {**spec["section"], "customRunColors": kept}}


def _color_owner(key: str) -> str:
    """What a `customRunColors` key colors, for a warning."""
    group = parse_run_color_group_key(key)
    if group is None:
        return f"run color for {key!r}"
    values = tuple(entry.get("value") for entry in group["path"])
    return f"group color for path {values[0] if len(values) == 1 else values!r}"


def bank_sections(spec: dict) -> List[dict]:
    """The sections of `spec`; none when the stored spec has no list."""
    bank = (spec.get("section") or {}).get("panelBankConfig") or {}
    sections = bank.get("sections")
    return sections if isinstance(sections, list) else []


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
    baseline = workspace._baseline
    if [s._ensure_id() for s in sections] == baseline.section_ids:
        return list(baseline.section_order)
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

    sections = bank_sections
    loaded_sections = sections(loaded)
    before_sections = sections(workspace._baseline.rebuild or {})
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


PANEL_BANK_READY = 1


def mark_ready_when_sections_edited(workspace: Workspace, spec: dict) -> None:
    """Mark the panel bank as initialised when the user changed its
    sections. Until it is marked, the app treats the sections as its own
    first draft and sorts them by name on the next open."""
    bank = spec["section"].get("panelBankConfig")
    if not isinstance(bank, dict) or bank.get("state") == PANEL_BANK_READY:
        return
    if bank_sections(spec) != bank_sections(workspace._baseline.spec or {}):
        bank["state"] = PANEL_BANK_READY


def mark_edited_auto_panels(workspace: Workspace, spec: dict) -> None:
    """The app's own save keeps a panel in a section it fills itself only
    when the panel is marked `isAuto: false`; the rest it drops and
    regenerates, so an edit to a loaded auto panel would be lost. The app
    treats a section that way when it is stored `isPanelsAuto: true`, and
    also when it has overrides or auto-generation is on and every panel is
    auto, whatever the stored flag. So in any section, a loaded panel
    stored `isAuto: true` that this save changes is marked custom, and in
    a section stored `isPanelsAuto: true` or with overrides so is a
    changed or new panel with no flag. A panel sent as loaded is left
    alone, so saving again changes nothing.

    Sections and panels pair with their loaded counterparts as the merge
    pairs them: by id, and in order where they have none."""
    loaded_sections = bank_sections(workspace._baseline.spec or {})
    sections = bank_sections(spec)
    section_pairs = _spec_edits.pair_loaded(loaded_sections, sections)
    for section, loaded_index in zip(sections, section_pairs):
        if not isinstance(section, dict):
            continue
        panels = section.get("panels")
        if not isinstance(panels, list):
            continue
        loaded = loaded_sections[loaded_index] if loaded_index is not None else {}
        loaded_panels = loaded.get("panels") if isinstance(loaded, dict) else None
        if not isinstance(loaded_panels, list):
            loaded_panels = []
        panel_pairs = _spec_edits.pair_loaded(loaded_panels, panels)
        in_auto_section = section.get("isPanelsAuto") is True or has_overrides(
            spec, section
        )
        for i, (panel, loaded_panel_index) in enumerate(zip(panels, panel_pairs)):
            if not isinstance(panel, dict):
                continue
            is_auto = panel.get("isAuto")
            if is_auto is False or (is_auto is None and not in_auto_section):
                continue
            if loaded_panel_index is None:
                # Not a loaded panel of this section: a new one with no flag
                # is marked, and one moved here keeps the flag it has.
                changed = is_auto is None
            else:
                changed = panel != loaded_panels[loaded_panel_index]
            if changed:
                panels[i] = {**panel, "isAuto": False}


# The prefix of the key the app gives a custom panel's overrides.
CUSTOM_PANEL_KEY_PREFIX = "__custom_panel__:"


def has_overrides(spec: dict, section: dict) -> bool:
    """Whether the app's save treats `section` as one it fills itself
    because of overrides: a placement override that names the section, or
    a config override for one of its panels (the app's `compress.ts`).
    Panel keys are worked out for line plots and panels that store a
    `key`; other panel types are not matched."""
    bank = (spec.get("section") or {}).get("panelBankConfig") or {}
    placements = bank.get("panelPlacementOverrides") or {}
    section_id = section.get("__id__")
    if section_id is not None and any(
        isinstance(placement, dict) and placement.get("sectionId") == section_id
        for placement in placements.values()
    ):
        return True
    config_overrides = bank.get("panelConfigOverrides") or {}
    if not config_overrides:
        return False
    return any(
        _override_key(panel) in config_overrides
        for panel in section.get("panels") or []
        if isinstance(panel, dict)
    )


def _override_key(panel: dict) -> Optional[str]:
    if panel.get("isAuto") is False and panel.get("__id__"):
        return f"{CUSTOM_PANEL_KEY_PREFIX}{panel['__id__']}"
    if panel.get("key"):
        return panel["key"]
    config = panel.get("config")
    if panel.get("viewType") != "Run History Line Plot" or not isinstance(config, dict):
        return None
    if config.get("metricRegex") is not None and config.get("useMetricRegex"):
        return config["metricRegex"]
    metrics = config.get("metrics")
    if isinstance(metrics, list) and len(metrics) == 1 and isinstance(metrics[0], str):
        return metrics[0]
    return None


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
