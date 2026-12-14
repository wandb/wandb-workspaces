"""Ask a W&B server which features it has, so a request can leave out a
field an older server would reject."""

from __future__ import annotations

import logging
from typing import Any, Dict

from wandb_workspaces._graphql import execute_graphql, get_base_url

logger = logging.getLogger(__name__)

_SERVER_FEATURES_QUERY = """
    query ServerFeatures {
        serverInfo {
            features {
                name
                isEnabled
            }
        }
    }
    """

# Each server's features, by its API URL, so a process asks a server once.
# Not by its app URL, which `WANDB_APP_URL` can make the same for two servers.
# A server that could not be asked is kept as having none, so a server too
# old to list its features does not get a failed request on every save.
_features_by_server: Dict[str, Dict[str, bool]] = {}


def server_supports(api: Any, feature: str) -> bool:
    """Whether the server `api` points at reports `feature` as enabled.
    False whenever the server cannot be asked, so a caller falls back to
    the request an older server accepts."""
    server = get_base_url(api)
    if server not in _features_by_server:
        _features_by_server[server] = _ask_for_features(api)
    return _features_by_server[server].get(feature, False)


def _ask_for_features(api: Any) -> Dict[str, bool]:
    try:
        response = execute_graphql(api, _SERVER_FEATURES_QUERY)
        return {
            f["name"]: f["isEnabled"] is True
            for f in response["serverInfo"]["features"]
        }
    except Exception:
        logger.debug(
            "Could not ask the server for its features; treating it as having none.",
            exc_info=True,
        )
        return {}
