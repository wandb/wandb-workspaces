"""How the spec a save sends is assembled, step by step.

For a workspace made in the SDK that is the rebuilt spec (`rebuild`). For a
loaded workspace it is a three-way merge (`merge`): the spec as loaded, with
the difference between the rebuild at load (the base, kept in
`baseline.Baseline`) and the rebuild now applied onto it, so everything the
public objects do not model is sent back as it was stored. `spec_to_save`
is the entry point; the rest are its steps, in the order it takes them.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any, List, Optional, Tuple

import wandb

from wandb_workspaces import expr
from wandb_workspaces.utils.colors import is_valid_color

from .. import internal
from .._run_color_groups import parse_run_color_group_key
from . import fields_set, merge, modern_settings
from .rebuild import bank_sections, rebuilt_spec, section_order

if TYPE_CHECKING:
    from ..interface import Workspace


def spec_to_save(workspace: Workspace, view: internal.View) -> Tuple[dict, dict]:
    """`(rebuilt, spec)`: what the public objects describe, and the spec to
    send. For a loaded workspace that is the loaded spec with the user's
    edits applied, so fields the public objects do not model survive; for a
    new one it is the rebuilt spec."""
    rebuilt = rebuilt_spec(workspace, view)
    baseline = workspace._baseline
    if baseline.spec is None or baseline.rebuild is None:
        spec = rebuilt
    else:
        # An edit to a setting must write the whole modern block the app
        # would migrate the stored legacy block to, not the internal model's dump of
        # it: seed that block, apply the edits, and take the seed back
        # out where no edit reached it.
        loaded = copy.deepcopy(baseline.spec)
        modern_settings.seed_modern_blocks(loaded)
        # The public objects model the first run set only; the others are sent as
        # loaded.
        run_sets = _RunSets(loaded, baseline.rebuild)
        spec = merge.apply_edits(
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
        merge.force_paths(spec, rebuilt, paths_set(workspace))
        write_edited_legacy_filters(spec, baseline.rebuild, rebuilt)
        write_run_set_id_for_new_group_colors(spec, baseline.rebuild, rebuilt)
        keep_stored_column_order(spec, baseline.spec, baseline.rebuild, rebuilt)
        run_sets.restore(spec)
        modern_settings.unseed_untouched(spec)
        mark_edited_auto_panels(workspace, spec)
        mark_ready_when_sections_edited(workspace, spec)
    return rebuilt, without_invalid_colors(workspace, spec)


class _RunSets:
    """Leaves only the first run set in `loaded` for the merge, and puts the
    others back afterwards as they were stored.

    A spec stored with no first run set gets the one rebuilt at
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
    found, stored = merge.value_at(spec, FILTERS_PATH)
    if not found or expr.is_filter_v2(stored):
        return
    _, filters_before = merge.value_at(before, FILTERS_PATH)
    found_after, filters_after = merge.value_at(after, FILTERS_PATH)
    if found_after and filters_after != filters_before:
        merge.set_at(spec, FILTERS_PATH, copy.deepcopy(filters_after))


RUN_SET_ID_PATH = ("section", "runSets", 0, "id")


RUN_COLORS_PATH = ("section", "customRunColors")


def write_run_set_id_for_new_group_colors(
    spec: dict, before: dict, after: dict
) -> None:
    """A group color is keyed by its run set's id. A stored run set with no
    id gets one in both rebuilds, so the id is not in their difference; when
    this save adds a group color keyed by it, the id is written too, or the
    color would point at a run set the spec does not have."""
    _, stored_id = merge.value_at(spec, RUN_SET_ID_PATH)
    _, run_set_id = merge.value_at(after, RUN_SET_ID_PATH)
    if stored_id or not run_set_id:
        return
    _, colors_before = merge.value_at(before, RUN_COLORS_PATH)
    _, colors_after = merge.value_at(after, RUN_COLORS_PATH)
    added = set(colors_after or {}) - set(colors_before or {})
    if any(run_set_id in key for key in added):
        merge.set_at(spec, RUN_SET_ID_PATH, run_set_id)


COLUMN_ORDER_PATH = ("section", "runSets", 0, "runFeed", "columnOrder")


def keep_stored_column_order(
    spec: dict, stored: dict, before: dict, after: dict
) -> None:
    """The public objects hold the pinned columns only, so both rebuilds hold just
    those as the column order. When the user changes them, the pinned
    columns are written first, in the user's order, and the other stored
    columns keep their order after them."""
    _, order_before = merge.value_at(before, COLUMN_ORDER_PATH)
    _, order_after = merge.value_at(after, COLUMN_ORDER_PATH)
    _, stored_order = merge.value_at(stored, COLUMN_ORDER_PATH)
    if order_before == order_after or not isinstance(stored_order, list):
        return
    pinned = list(order_after or [])
    rest = [column for column in stored_order if column not in pinned]
    merge.set_at(spec, COLUMN_ORDER_PATH, pinned + rest)


def without_invalid_colors(workspace: Workspace, spec: dict) -> dict:
    """`spec` without the run and group colors that are not colors, with
    a warning for each. This is the one place a save refuses one. The
    rebuilds describe what the objects hold, so a stored one the user
    left alone cancels out of their difference, one the user removed is
    removed by it, and one the user set is added by it; whichever way it
    reached the spec to send, it is taken out here.

    Entries the public objects do not read are left as stored: one that is not a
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


def loaded_items_by_id(
    workspace: Workspace, loaded: dict, rebuilt: dict
) -> merge.Moved:
    """Each loaded section and panel by id, so a panel moved to another
    section is still matched to the panel it was loaded as, and a copy
    starts from what it was copied from (see `merge.moved_items`)."""

    sections = bank_sections
    loaded_sections = sections(loaded)
    before_sections = sections(workspace._baseline.rebuild or {})
    loaded_lists = [loaded_sections]
    before_lists = [before_sections]
    # Paired as the merge pairs them, not by id alone: the rebuild gives an
    # id to a section stored without one, so its id is not in the loaded spec.
    pairs = merge.pair_loaded(loaded_sections, before_sections)
    for before, index in zip(before_sections, pairs):
        if index is not None:
            loaded_lists.append(loaded_sections[index].get("panels") or [])
            before_lists.append(before.get("panels") or [])
    after_lists = [sections(rebuilt)]
    after_lists += [s.get("panels") or [] for s in sections(rebuilt)]
    return merge.moved_items(loaded_lists, before_lists, after_lists)


def paths_set(workspace: Workspace) -> List[Tuple[Any, ...]]:
    """Where the scalar fields the user set since load land in the spec.
    A save writes those whether or not their value moved, so a field set
    to the SDK's default is written when the loaded spec lacks the key."""
    own = fields_set.fields_set(workspace)
    paths = fields_set.paths_set(workspace.settings, whole="settings" in own)
    paths += fields_set.paths_set(
        workspace.runset_settings,
        whole="runset_settings" in own,
        prefix=("section", "runSets", 0),
    )
    # The rebuilt sections are in `section_order`.
    for position, index in enumerate(section_order(workspace)):
        section = workspace.sections[index]
        prefix = ("section", "panelBankConfig", "sections", position)
        own = fields_set.fields_set(section)
        paths += fields_set.paths_set(section, prefix=prefix)
        paths += fields_set.paths_set(
            section.layout_settings,
            whole="layout_settings" in own,
            prefix=prefix,
        )
        paths += fields_set.paths_set(
            section.panel_settings,
            whole="panel_settings" in own,
            prefix=prefix,
        )
    return paths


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
    section_pairs = merge.pair_loaded(loaded_sections, sections)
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
        panel_pairs = merge.pair_loaded(loaded_panels, panels)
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
