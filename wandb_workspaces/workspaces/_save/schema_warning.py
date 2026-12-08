"""The warning a save gives for values it wrote that the view spec schema's
write contract rejects."""

from __future__ import annotations

import importlib.metadata
import logging
from typing import TYPE_CHECKING, List, Optional

import wandb

from .. import _contract
from . import merge

if TYPE_CHECKING:
    pass


logger = logging.getLogger(__name__)


# Where a user can report a warning about the spec a save wrote.
ISSUES_URL = "https://github.com/wandb/wandb-workspaces/issues"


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
        found, value = merge.value_at(spec, path)
        loaded_found, loaded_value = merge.value_at(loaded, path)
        if found and loaded_found and value == loaded_value:
            carried.append(path)
        else:
            produced.append(error)
    if produced:
        wandb.termwarn(write_warning(spec, produced))
        logger.debug(
            "The values this save wrote outside the view spec schema's write "
            "contract, by path:\n%s",
            merge.format_path_lines([path for path, _ in produced], limit=50),
        )
    if carried:
        logger.debug(
            "%d field(s) loaded with this workspace are outside the view spec "
            "schema's write contract and were sent back as loaded:\n%s",
            len(carried),
            merge.format_path_lines(carried),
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
