"""Check a workspace spec against the view spec schema's contracts.

The models in `wandb_workspaces._viewspec` are generated from the schema. The
read contract is what the app loads, legacy shapes included; the write
contract is the only shape a client may save. The generated modules take a
moment to import, so they are imported on first use.
"""

from collections import Counter
from typing import Any, Dict, List, Tuple

from pydantic import ValidationError

Path = Tuple[Any, ...]
ContractError = Tuple[Path, str]


def read_errors(spec: Dict[str, Any]) -> List[ContractError]:
    """Where `spec` breaks the read contract, as (path, message) pairs."""
    from wandb_workspaces._viewspec import read

    return _errors(read.ProjectPageViewSpec, spec)


def write_errors(spec: Dict[str, Any]) -> List[ContractError]:
    """Where `spec` breaks the write contract, as (path, message) pairs."""
    from wandb_workspaces._viewspec import write

    return _errors(write.MultiRunWorkspaceViewSpec, spec)


class _Error:
    """A pydantic error located in the spec: `path` is its location with the
    parts that are not keys or indexes removed, `tags` the positions in the
    original location of those parts, which name the union member pydantic
    was trying (`RootFilter`, `int`)."""

    def __init__(self, spec: Any, loc: Tuple[Any, ...], missing: bool, message: str):
        self.loc = loc
        self.message = message
        self.tags: List[int] = []
        node = spec
        path: List[Any] = []
        for i, part in enumerate(loc):
            if _has(node, part):
                node = node[part]
                path.append(part)
            elif missing and i == len(loc) - 1:
                path.append(part)  # the error's subject, though absent
            else:
                self.tags.append(i)
        self.path: Path = tuple(path)


def _errors(model: Any, spec: Dict[str, Any]) -> List[ContractError]:
    """One error per offending value, at that value's path in `spec`, so a
    caller can tell a carried-over key from an edited one.

    Pydantic validates a value against every member of a union and reports
    the failures of each. Those are reduced to the member that came closest,
    the one with the fewest errors, as jsonschema's `best_match` does, and
    the member names are dropped from the paths."""
    try:
        model.model_validate(spec)
    except ValidationError as e:
        errors = [
            _Error(spec, err["loc"], err["type"] == "missing", err["msg"])
            for err in e.errors()
        ]
        found: Dict[Path, str] = {}
        for error in _closest_branches(errors, 0):
            found.setdefault(error.path, error.message)
        return sorted(found.items(), key=lambda item: [str(p) for p in item[0]])
    return []


def _closest_branches(errors: List[_Error], depth: int) -> List[_Error]:
    """`errors` with, at each union `depth` tags deep, only the member that
    produced the fewest errors kept; outer unions are settled first."""
    settled = [e for e in errors if len(e.tags) <= depth]
    pending = [e for e in errors if len(e.tags) > depth]
    if not pending:
        return settled
    by_union: Dict[Tuple[Any, ...], List[_Error]] = {}
    for error in pending:
        root = error.loc[: error.tags[depth]]
        by_union.setdefault(root, []).append(error)
    kept: List[_Error] = []
    for members in by_union.values():
        counts = Counter(e.loc[e.tags[depth]] for e in members)
        closest = min(counts, key=lambda tag: counts[tag])
        kept.extend(e for e in members if e.loc[e.tags[depth]] == closest)
    return settled + _closest_branches(kept, depth + 1)


def _has(node: Any, part: Any) -> bool:
    if isinstance(node, dict):
        return part in node
    if isinstance(node, list):
        return isinstance(part, int) and 0 <= part < len(node)
    return False
