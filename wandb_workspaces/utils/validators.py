import unicodedata
from typing import Any, Dict, List, NamedTuple, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse

from wandb_workspaces.workspaces.errors import SpecVersionError, UnsupportedViewError


def validate_no_emoji(s: str) -> str:
    for char in s:
        if unicodedata.category(char).startswith(("So", "Sk", "Sm", "Sc", "Cs")):
            raise ValueError("Emojis are not allowed :(")
    return s


def validate_spec_version(
    spec: Dict[str, Any], *, expected_version: int
) -> Dict[str, Any]:
    actual_version = spec.get("version", -1)

    if actual_version < expected_version:
        raise SpecVersionError(
            f"Workspace {actual_version=} < {expected_version=}, please visit the workspace in the web app to upgrade the workspace spec."
        )

    if actual_version > expected_version:
        raise SpecVersionError(
            f"Workspace {actual_version=} > {expected_version=}, please upgrade the `wandb-workspace` package to the latest version."
        )

    return spec


class ViewUrl(NamedTuple):
    """The parts of a saved view URL that identify the view."""

    entity: str
    project: str
    nw: str
    """The `nw` query value, which is the id of the saved view. Never empty."""


# Pages of a project that show a saved view when the URL carries `nw`.
_VIEW_PAGES = {"workspace", "table"}


def _path_segments(path: str) -> List[str]:
    return [segment for segment in path.split("/") if segment]


def _same_path(segments: List[str], other: List[str]) -> bool:
    """Compare path segments, ignoring case and percent-encoding."""

    def normalize(path: List[str]) -> List[str]:
        return [unquote(segment).casefold() for segment in path]

    return normalize(segments) == normalize(other)


def _entity_and_project(segments: List[str]) -> Optional[Tuple[str, str]]:
    """Read `{entity}/{project}`, optionally followed by a view page."""
    if len(segments) == 3 and segments[2] in _VIEW_PAGES:
        segments = segments[:2]
    if len(segments) != 2:
        return None
    return segments[0], segments[1]


def parse_view_url(url: str, app_url: str) -> ViewUrl:
    """Check that `url` points at a saved view and return its parts.

    `app_url` is the URL of the W&B app, which can carry a path of its own,
    as in https://forge.coreweave.com/wandb. A view URL may include that path
    or leave it out.
    """
    example = f"{app_url.rstrip('/')}/{{entity}}/{{project}}?nw=a0b1c2d3"
    parsed_url = urlparse(url)

    segments = _path_segments(parsed_url.path)
    app_segments = _path_segments(urlparse(app_url).path)

    # Read the path with the app's own path removed first. If what is left is
    # not {entity}/{project}, read the path as written: it may be a URL
    # without the app path whose entity has the same name as that path.
    found = None
    if app_segments and _same_path(segments[: len(app_segments)], app_segments):
        found = _entity_and_project(segments[len(app_segments) :])
    if found is None:
        found = _entity_and_project(segments)
    if found is None:
        raise UnsupportedViewError(f"Please use a saved view that looks like {example}")
    entity, project = found

    nw = parse_qs(parsed_url.query).get("nw", [""])[0]
    if not nw:
        raise UnsupportedViewError(
            f"The URL has no saved view id.  Please use a saved view that looks like {example}"
        )
    if nw.startswith("nwuser"):
        raise UnsupportedViewError(
            f"Workspace API does not currently support user views.  Please use a saved view that looks like {example}"
        )

    return ViewUrl(entity=entity, project=project, nw=nw)
