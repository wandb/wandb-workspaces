"""The server calls a workspace makes: load a view and save a view."""

import json
import logging
import math
from typing import Any, Dict, Optional

import wandb

from wandb_workspaces import _client_metadata
from wandb_workspaces._graphql import execute_graphql, get_app_url
from wandb_workspaces._server_features import server_supports
from wandb_workspaces.utils.validators import validate_spec_version
from wandb_workspaces.workspaces.errors import ViewSpecConflictError

from . import _contract
from ._save import merge
from ._view_names import (
    _internal_name_to_url_query_str,
    _url_query_str_to_internal_name,
)
from .internal import CLIENT_SPEC_VERSION, View, WorkspaceViewspec

logger = logging.getLogger(__name__)

VIEW_TYPE = "project-view"


def app_url() -> str:
    """The base URL of the W&B app the current credentials point at."""
    return get_app_url(wandb.Api())


# ============================================================================
# Load a view
# ============================================================================


# This query takes the view's name, where the others take its id.
_VIEW_QUERY = """
    query View($entityName: String, $name: String, $viewType: String = "runs", $userName: String, $viewName: String) {
        project(name: $name, entityName: $entityName) {
            allViews(viewType: $viewType, viewName: $viewName, userName: $userName) {
                edges {
                    node {
                        id
                        displayName
                        spec
                        updatedAt
                    }
                }
            }
        }
    }
    """


def fetch_view(entity: str, project: str, view_name: str) -> View:
    """Load the view `view_name` of `entity/project` from the server."""
    stored = get_view_dict(entity, project, view_name)

    raw_spec = json.loads(stored["spec"])
    validate_spec_version(raw_spec, expected_version=CLIENT_SPEC_VERSION)
    _log_read_contract_differences(stored["displayName"], raw_spec)

    return View(
        entity=entity,
        project=project,
        display_name=stored["displayName"],
        name=view_name,
        id=stored["id"],
        spec=WorkspaceViewspec.model_validate(raw_spec),
        updated_at=stored.get("updatedAt"),
        raw_spec=raw_spec,
    )


def get_view_dict(entity: str, project: str, view_name: str) -> Dict[str, Any]:
    """The view as the server returns it: its `id`, `displayName`,
    `updatedAt` and `spec`, the spec still a JSON string."""
    # A view's name is passed around as `nw-{id}-v` or as the bare `{id}`;
    # the server stores the first form.
    view_id = _internal_name_to_url_query_str(view_name)

    response = execute_graphql(
        wandb.Api(),
        _VIEW_QUERY,
        {
            "viewType": VIEW_TYPE,
            "entityName": entity,
            "name": project,
            "viewName": _url_query_str_to_internal_name(view_id),
        },
    )

    found_project = response.get("project")
    if found_project is None:
        raise ValueError(
            f"Project `{entity}/{project}` not found.  Do you have access to this project?"
        )

    edges = found_project.get("allViews", {}).get("edges", [])
    if not edges:
        raise ValueError(f"Workspace `{view_id}` not found in project `{project}`")
    return edges[0]["node"]


def _log_read_contract_differences(display_name: str, raw_spec: Dict[str, Any]) -> None:
    """Write to the debug log where a loaded spec differs from the view spec
    schema's read contract.

    A stored spec outside the read contract still loads, as it does in the
    app; the SDK shows defaults for what it cannot read and sends the rest
    back as stored. There is nothing for the user to act on, so this is a
    debug log, and the check, which visits every value in the spec, only
    runs when that log is on."""
    if not logger.isEnabledFor(logging.DEBUG):
        return
    errors = _contract.read_errors(raw_spec)
    if errors:
        logger.debug(
            "Workspace %r differs from the view spec schema's read contract at "
            "%d place(s). Loading it anyway:\n%s",
            display_name,
            len(errors),
            merge.format_path_lines([path for path, _ in errors]),
        )


# ============================================================================
# Save a view
# ============================================================================


# `%` formatting, so the GraphQL braces need no escaping.
_UPSERT_VIEW_MUTATION = """
    mutation UpsertView2($id: ID, $entityName: String, $projectName: String, $type: String, $name: String, $displayName: String, $description: String, $spec: String%(optional_vars)s) {
    upsertView(
        input: {id: $id, entityName: $entityName, projectName: $projectName, name: $name, displayName: $displayName, description: $description, type: $type, spec: $spec, createdUsing: WANDB_SDK%(optional_inputs)s}
    ) {
        view {
            id
            name
            updatedAt
        }
        inserted
    }
    }
    """

# Input fields that not every server has, with their GraphQL types. The
# mutation names one only when the save sends it, since a server without the
# field rejects a mutation that names it.
_OPTIONAL_INPUT_TYPES = {
    "lastUpdatedAt": "DateTime",
    "clientName": "String",
    "schemaVersion": "String",
}

# The server feature that says `UpsertViewInput` has `clientName` and
# `schemaVersion` (server 0.87 and later).
CLIENT_FIELDS_FEATURE = "VIEW_SAVE_CLIENT_FIELDS"

VIEW_SPEC_CONFLICT_STATUS = 409
VIEW_SPEC_CONFLICT_MESSAGE = "workspace changed since you loaded it"


def upsert_view2(view: View) -> Dict[str, Any]:
    """Save `view`, as a new view when it has no `id` yet.

    A view that was loaded is saved with the time it was last updated, so
    the server refuses the save if the view has changed since
    (`ViewSpecConflictError`)."""
    api = wandb.Api()
    variables = _upsert_variables(api, view)

    if view.id and view.updated_at is not None:
        try:
            return _send_upsert(api, {**variables, "lastUpdatedAt": view.updated_at})
        except Exception as e:
            if _is_view_spec_conflict(e):
                raise ViewSpecConflictError(
                    f"Workspace `{view.display_name}` changed since it was loaded, "
                    "so the save was refused to avoid overwriting those changes. "
                    "Reload it with `Workspace.from_url`, reapply your edits, and "
                    "save again, or use `save_as_new_view()` to keep your version "
                    "as a separate view."
                ) from e
            # TODO: Remove this fallback once 0.83 is out of support (2027-07-22);
            # every supported server will then accept `lastUpdatedAt` (added in 0.84).
            if not _is_unknown_last_updated_at_field(e):
                raise
            wandb.termwarn(
                "This W&B server does not support conflict checks on workspace saves. "
                "Saving without one, so this save may overwrite changes made since the "
                "workspace was loaded."
            )

    return _send_upsert(api, variables)


def _upsert_variables(api: Any, view: View) -> Dict[str, Any]:
    """What every attempt at saving `view` sends."""
    if view.raw_spec is not None:
        spec = spec_json(view.raw_spec)
    else:
        spec = view.spec.model_dump_json(by_alias=True, exclude_none=True)

    variables = {
        "entityName": view.entity,
        "projectName": view.project,
        "name": view.name,
        "displayName": view.display_name,
        "type": VIEW_TYPE,
        "description": "",
        "spec": spec,
        **_client_fields(api),
    }
    if view.id:
        variables["id"] = view.id
    return variables


def _client_fields(api: Any) -> Dict[str, str]:
    """The client fields to send on a save, by input field name; none for a
    server that does not take them."""
    if not server_supports(api, CLIENT_FIELDS_FEATURE):
        return {}
    fields = {"clientName": _client_metadata.client_name()}
    schema_version = _client_metadata.schema_version()
    if schema_version:
        fields["schemaVersion"] = schema_version
    return fields


def _send_upsert(api: Any, variables: Dict[str, Any]) -> Dict[str, Any]:
    return execute_graphql(api, _upsert_mutation(variables), variables)


def _upsert_mutation(variables: Dict[str, Any]) -> str:
    """The mutation for a save that sends `variables`."""
    sent = [name for name in _OPTIONAL_INPUT_TYPES if name in variables]
    return _UPSERT_VIEW_MUTATION % {
        "optional_vars": "".join(
            f", ${name}: {_OPTIONAL_INPUT_TYPES[name]}" for name in sent
        ),
        "optional_inputs": "".join(f", {name}: ${name}" for name in sent),
    }


def _is_view_spec_conflict(error: Exception) -> bool:
    return (
        _http_status(error) == VIEW_SPEC_CONFLICT_STATUS
        or VIEW_SPEC_CONFLICT_MESSAGE in str(error).lower()
    )


def _http_status(error: Exception) -> Optional[int]:
    # The service transport attaches the response; 0 means no status was recorded.
    response = getattr(error, "response", None)
    return getattr(response, "http_status", None) or None


def _is_unknown_last_updated_at_field(error: Exception) -> bool:
    # For backward compatibility: servers before 0.84 lack `lastUpdatedAt` and
    # reject it during validation, before anything is written.
    return 'In field "lastUpdatedAt": Unknown field' in str(error)


def spec_json(spec: Dict[str, Any]) -> str:
    """`spec` as the JSON a save sends: compact and in UTF-8, as the app
    and pydantic write it, with `null` for a number JSON cannot hold
    (infinity, NaN), as pydantic writes those."""
    return json.dumps(
        _finite(spec), separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def _finite(node: Any) -> Any:
    if isinstance(node, float):
        return node if math.isfinite(node) else None
    if isinstance(node, dict):
        return {key: _finite(value) for key, value in node.items()}
    if isinstance(node, (list, tuple)):
        return [_finite(value) for value in node]
    return node
