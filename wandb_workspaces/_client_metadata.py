from __future__ import annotations

import importlib.metadata
import re
from typing import Optional

from wandb_workspaces import _viewspec

CLIENT_NAME = "wandb-workspaces"


def package_version() -> Optional[str]:
    """The installed version of this package, or None when it has no
    metadata, as in a source checkout that was never installed."""
    try:
        return importlib.metadata.version(CLIENT_NAME)
    except importlib.metadata.PackageNotFoundError:
        return None


def client_name() -> str:
    """`wandb-workspaces/<version>`, the form the app sends, or the name
    alone when the version cannot be read."""
    version = package_version()
    return f"{CLIENT_NAME}/{version}" if version else CLIENT_NAME


def schema_version() -> Optional[str]:
    """The version of the pinned write schema, the contract a save is
    checked against, from its `$id`
    (`https://wandb.ai/schemas/viewspec/<version>/<file>`). None when the
    schema does not carry one or cannot be read."""
    try:
        schema_id = _viewspec.load_schema(_viewspec.WRITE_SCHEMA).get("$id") or ""
    except (OSError, ValueError):
        return None
    match = re.search(r"/viewspec/([^/]+)/", schema_id)
    return match.group(1) if match else None
