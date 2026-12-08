"""Translate between the legacy `settings` block and the app's current shape.

A workspace's line plot settings used to live in `section.settings` and a
section's in `localPanelSettings`, both as the schema's `Settings`. The app
now keeps them as `OrganizedSettings` in `section.workspaceSettings` and a
section's `sectionSettings`, with the line plot settings under `linePlot`.
On load it migrates the legacy blocks, but only when the modern block is
empty, so a spec that has both is read from the modern one alone.

The SDK's internal models still use the legacy shape. `organized_from_legacy`
is the app's migration (`getMigratedSettings` in wandb/core,
frontends/app/src/components/WorkspaceDrawer/Settings/migrateSettings.ts),
applied when the SDK writes, so what it saves is what the app would have made
of the legacy block. `legacy_from_organized` is its inverse, for reading a
modern spec into the internal models.

A save of a loaded workspace must write the whole modern block or none of
it: the app ignores the legacy block as soon as the modern one has a key.
`seed_modern_blocks` gives the loaded spec the block the app would migrate
to, so the save's edits land on top of it, and `unseed_untouched` takes the
seed back out wherever no edit reached it, so an unedited save sends the
spec as loaded. A seed is a `SeededBlock`, which says what it replaced; an
edit replaces it with a plain dict.
"""

from typing import Any, Dict, FrozenSet

from wandb_workspaces import _viewspec

# The keys of the app's `LinePlotSettings` type (types.ts next to
# migrateSettings.ts in wandb/core). The app's migration moves a shorter
# list under `linePlot` and leaves the rest at the top level of
# `OrganizedSettings`, where the write contract rejects them; the type says
# where they belong.
LINE_PLOT_KEYS = frozenset(
    {
        "colorRunNames",
        "coordinateZooming",
        "displayFullRunName",
        "excludeOutliers",
        "fullFidelityMode",
        "groupAgg",
        "groupingDepth",
        "highlightedCompanionRunOnly",
        "limit",
        "maxRuns",
        "pointVisualizationMethod",
        "showLegend",
        "showOriginalAfterSmoothing",
        "showXRange",
        "singlePointRenderMode",
        "smoothingType",
        "smoothingWeight",
        "stabilizeRunGroups",
        "tooltipNumberOfRuns",
        "useRunsTableGroupingInPanels",
        "windowing",
        "xAxis",
        "xAxisFormat",
        "xAxisMax",
        "xAxisMin",
        "xLogScale",
        "yAxisMax",
        "yAxisMin",
        "yLogScale",
    }
)
# Derived from other settings; the app recomputes them.
DERIVED_KEYS = frozenset(
    {
        "localSmoothingSettingsActive",
        "localxAxisSettingsActive",
        "smoothingActive",
        "xAxisActive",
    }
)
# Deprecated in the app's types with no replacement key to carry a value to.
DEAD_KEYS = frozenset({"showMinMaxOnHover"})

MISSING = object()


def organized_from_legacy(legacy: Dict[str, Any]) -> Dict[str, Any]:
    """`legacy`, a `Settings` block, as `OrganizedSettings`. The two keys the
    write contract no longer accepts are replaced: `ignoreOutliers` by
    `linePlot.excludeOutliers`, `suppressLegends` by `linePlot.showLegend`.
    A block that has both the old and the new key is read from the new."""
    organized: Dict[str, Any] = {}
    line_plot: Dict[str, Any] = {}
    for key, value in legacy.items():
        if key in DERIVED_KEYS or key in DEAD_KEYS or key == "ref" or value is None:
            continue
        if key == "ignoreOutliers":
            if "excludeOutliers" not in legacy:
                line_plot["excludeOutliers"] = (
                    "exclude-outliers" if value else "include-outliers"
                )
        elif key == "suppressLegends":
            if "showLegend" not in legacy:
                line_plot["showLegend"] = not value
        elif key in LINE_PLOT_KEYS:
            line_plot[key] = value
        else:
            organized[key] = value
    if line_plot:
        organized["linePlot"] = line_plot
    return organized


def legacy_from_organized(organized: Dict[str, Any]) -> Dict[str, Any]:
    """`organized`, an `OrganizedSettings` block, as a `Settings` block the
    SDK's internal models read."""
    legacy = {k: v for k, v in organized.items() if k not in ("linePlot", "ref")}
    for key, value in (organized.get("linePlot") or {}).items():
        if key == "excludeOutliers":
            legacy["ignoreOutliers"] = value == "exclude-outliers"
        elif key == "showLegend":
            if value is False:
                legacy["suppressLegends"] = True
        elif key == "pointVisualizationMethod" and value == "sampling-by-default":
            legacy[key] = "sampling"
        else:
            legacy[key] = value
    return legacy


def normalized_legacy(legacy: Dict[str, Any]) -> Dict[str, Any]:
    """`legacy` with the keys the internal models read in place of the ones
    the app writes today: `excludeOutliers` becomes `ignoreOutliers`,
    `showLegend` becomes `suppressLegends`."""
    return legacy_from_organized(organized_from_legacy(legacy))


def has_settings(modern: Any) -> bool:
    """Whether the app reads `modern`, a `workspaceSettings` value, rather
    than migrating the legacy block: it has a key other than `ref`."""
    return isinstance(modern, dict) and any(key != "ref" for key in modern)


class SeededBlock(dict):
    """A modern settings block put into a loaded spec by `seed_modern_blocks`,
    with what it replaced. It stays a `SeededBlock` for as long as nothing
    was written into it: the merge and `_spec_edits.set_at` both write into
    a plain-dict copy of a block, never into the block itself. So a block
    that is still one after the edits were applied is one no edit reached,
    however the spec around it was copied in between."""

    def __init__(self, block: Dict[str, Any], container: Dict[str, Any], key: str):
        super().__init__(block)
        self.was_stored = key in container
        self.replaced = container.get(key)

    def put_back(self, container: Dict[str, Any], key: str) -> None:
        if self.was_stored:
            container[key] = self.replaced
        else:
            del container[key]


def _modern_keys() -> FrozenSet[str]:
    """The keys the write contract has at the top level of a modern block."""
    schema = _viewspec.load_schema(_viewspec.WRITE_SCHEMA)
    return frozenset(schema["definitions"]["OrganizedSettings"]["properties"])


def _seed_from(legacy: Dict[str, Any]) -> Dict[str, Any]:
    """The modern block to seed for the stored block `legacy`. A stored key
    with no place in a modern block is left out, not moved: the old
    `toggleRunAggregation` of the panel bank's settings, say. It stays in
    the block it was stored in, which the save sends back as loaded."""
    modern_keys = _modern_keys()
    return {
        key: value
        for key, value in organized_from_legacy(legacy).items()
        if key in modern_keys
    }


def seed_modern_blocks(spec: Dict[str, Any]) -> None:
    """Give `spec`, a loaded spec, the modern settings blocks the app would
    migrate its legacy ones to, wherever the app would do that migration.
    `unseed_untouched` takes them back out."""
    section = spec.get("section")
    if not isinstance(section, dict):
        return
    panel_bank_config = section.get("panelBankConfig") or {}
    modern = section.get("workspaceSettings")
    if not has_settings(modern):
        # The app migrates the panel bank's settings and the legacy block
        # together (parseWorkspaceSpec.ts).
        seed = _seed_from(
            {
                **(panel_bank_config.get("settings") or {}),
                **(section.get("settings") or {}),
            }
        )
        if isinstance(modern, dict) and "ref" in modern:
            seed = {"ref": modern["ref"], **seed}
        section["workspaceSettings"] = SeededBlock(seed, section, "workspaceSettings")
    for bank_section in panel_bank_config.get("sections") or []:
        if not isinstance(bank_section, dict):
            continue
        # As for the workspace: a block holding only `ref` is migrated into.
        modern = bank_section.get("sectionSettings")
        if has_settings(modern):
            continue
        seed = _seed_from(bank_section.get("localPanelSettings") or {})
        if isinstance(modern, dict) and "ref" in modern:
            seed = {"ref": modern["ref"], **seed}
        bank_section["sectionSettings"] = SeededBlock(
            seed, bank_section, "sectionSettings"
        )


def unseed_untouched(spec: Dict[str, Any]) -> None:
    """Put back what `seed_modern_blocks` replaced wherever `spec`, the spec
    after the edits were applied, still holds a `SeededBlock`: no edit
    reached that block."""
    section = spec.get("section")
    if not isinstance(section, dict):
        return
    containers = [section] + [
        s
        for s in (section.get("panelBankConfig") or {}).get("sections") or []
        if isinstance(s, dict)
    ]
    for container in containers:
        for key in ("workspaceSettings", "sectionSettings"):
            block = container.get(key)
            if isinstance(block, SeededBlock):
                block.put_back(container, key)
