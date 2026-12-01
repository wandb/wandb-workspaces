"""The view record a workspace is stored in, and the spec version check.

A workspace's spec itself is not modelled here. On load it is kept as the
dict the server stored and as a tree of the models generated from the view
spec schema (`wandb_workspaces._viewspec.read`); the public objects own
their nodes of it (see `interface.py`). The parts the SDK reads with a
typed model, the panel bank and the run set, use the models shared with
reports in `wandb_workspaces.reports.v2.internal`.
"""

from typing import Any, Dict, Optional

from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel

# Re-exported: ARIA's skill docs import `execute_graphql` from this module.
from wandb_workspaces._graphql import execute_graphql  # noqa: F401

# The panel bank, section, panel and run set models are shared with reports.
from wandb_workspaces.reports.v2.internal import *  # noqa: F403

CLIENT_SPEC_VERSION = -1
SPEC_VERSION_KEY = "version"


class WorkspaceAPIBaseModel(BaseModel):
    model_config = ConfigDict(
        alias_generator=to_camel,
        use_enum_values=True,
        validate_assignment=True,
        populate_by_name=True,
        arbitrary_types_allowed=True,
    )


class View(WorkspaceAPIBaseModel):
    entity: str
    project: str
    display_name: str
    name: str
    id: str
    updated_at: Optional[str] = None
    # The spec as JSON: what the server stored, on load, and what to send, on
    # save.
    raw_spec: Optional[Dict[str, Any]] = None
