"""What a workspace was last loaded or saved as: the base of the three-way
merge a save does (see `merge`)."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Dict, List, Optional

from . import fields_set
from .rebuild import rebuilt_spec, section_order, tracked_objects

if TYPE_CHECKING:
    from ..interface import Workspace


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
    fields_set.clear(tracked_objects(workspace))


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
    fields_set.clear(tracked_objects(workspace))
