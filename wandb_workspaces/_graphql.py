"""GraphQL helpers compatible across W&B SDK GraphQL transports."""

from __future__ import annotations

import importlib
from typing import Any, Mapping


def execute_graphql(
    api: Any,
    query: str,
    variables: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute a GraphQL document with the current or legacy W&B SDK transport."""
    service_api = getattr(api, "__dict__", {}).get("_service_api")
    if service_api is not None and hasattr(service_api, "execute_graphql"):
        return service_api.execute_graphql(query, variables=dict(variables or {}))

    gql = importlib.import_module("wandb_gql").gql
    return api.client.execute(gql(query), variable_values=dict(variables or {}))


def get_base_url(api: Any) -> str:
    """Return the URL requests are sent to, from the current or legacy SDK API object."""
    service_api = getattr(api, "__dict__", {}).get("_service_api")
    if service_api is not None and hasattr(service_api, "base_url"):
        return service_api.base_url

    return api.settings["base_url"]


def get_app_url(api: Any) -> str:
    """Return the W&B app URL from the current or legacy SDK API object."""
    service_api = getattr(api, "__dict__", {}).get("_service_api")
    if service_api is not None and hasattr(service_api, "app_url"):
        return service_api.app_url

    return api.client.app_url
