"""The spec the public objects describe: one side of the three-way merge a
save does, and its base when taken right after loading.

The save finds the user's edits as the difference between the rebuild right
after loading and the rebuild at save time, so `rebuilt_spec` must be a pure
function of the public objects' state. It may not branch on whether the
workspace has been loaded or saved before, apart from the section order, and
every id it generates must be kept on the object (a section's `_id`, the run
set id, `_hidden_panels_id`, `_copy_ids`), or the difference shows an edit
the user did not make.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional

from wandb_workspaces.reports.v2.internal import _generate_name

from .. import internal
from . import modern_settings

if TYPE_CHECKING:
    from ..interface import Workspace


# The app keeps the section that holds hidden panels last in every workspace.
HIDDEN_PANELS = "Hidden Panels"


# What a panel's `layout` dumps as when nobody set one. The app strips layout
# from workspace panels on load, so a save does not write this default.
DEFAULT_PANEL_LAYOUT = internal.Layout().model_dump(by_alias=True)


def bank_sections(spec: dict) -> List[dict]:
    """The sections of `spec`; none when the stored spec has no list."""
    bank = (spec.get("section") or {}).get("panelBankConfig") or {}
    sections = bank.get("sections")
    return sections if isinstance(sections, list) else []


def rebuilt_spec(workspace: Workspace, view: Optional[internal.View] = None) -> dict:
    """The spec the public objects describe, in the shape the app writes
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
    organized = modern_settings.organized_from_legacy(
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
            bank_section["sectionSettings"] = modern_settings.organized_from_legacy(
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


def tracked_objects(workspace: Workspace) -> List[Any]:
    """Every object whose set fields are recorded (see `fields_set`)."""
    objects: List[Any] = [workspace, workspace.settings, workspace.runset_settings]
    for section in workspace.sections:
        objects += [section, section.layout_settings, section.panel_settings]
    return objects
