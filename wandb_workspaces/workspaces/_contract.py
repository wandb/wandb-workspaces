"""Check a workspace spec against the view spec schema's contracts.

The schema is the copy pinned in `wandb_workspaces/_viewspec/schema/`. The
read contract is what the app loads, legacy shapes included; the write
contract is the only shape a client may save. Each schema names its root for
a project workspace under `x-view-types`.
"""

import functools
import json
import re
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Tuple

from wandb_workspaces import _viewspec

if TYPE_CHECKING:
    import jsonschema
    from jsonschema.exceptions import ValidationError

Path = Tuple[Any, ...]
ContractError = Tuple[Path, str]

VIEW_TYPE = "project-view"


def read_errors(spec: Dict[str, Any]) -> List[ContractError]:
    """Where `spec` breaks the read contract, as (path, message) pairs."""
    return _errors(_viewspec.READ_SCHEMA, spec)


def write_errors(spec: Dict[str, Any]) -> List[ContractError]:
    """Where `spec` breaks the write contract, as (path, message) pairs."""
    return _errors(_viewspec.WRITE_SCHEMA, spec)


@functools.lru_cache(maxsize=None)
def _validator(schema_name: str) -> "jsonschema.Draft7Validator":
    # jsonschema is imported on first use, so importing the package does not
    # pay for it.
    import jsonschema

    schema = _viewspec.load_schema(schema_name)
    root = schema["x-view-types"][VIEW_TYPE]
    return jsonschema.Draft7Validator(
        {"$ref": f"#/definitions/{root}", "definitions": schema["definitions"]}
    )


def _errors(schema_name: str, spec: Dict[str, Any]) -> List[ContractError]:
    """One error per offending value, at that value's path, so a caller can
    tell a carried-over key from an edited one."""
    found: Dict[Path, str] = {}
    for error in _validator(schema_name).iter_errors(spec):
        for leaf in _closest_branch(error):
            for path, message in _split(leaf):
                found.setdefault(path, message)
    return sorted(found.items(), key=lambda item: _in_spec_order(item[0]))


def _in_spec_order(path: Path) -> List[Tuple[int, int, str]]:
    """A sort key for `path`: list positions in number order (2 before 10),
    keys in alphabetical order."""
    return [(0, p, "") if isinstance(p, int) else (1, 0, str(p)) for p in path]


def _closest_branch(error: "ValidationError") -> List["ValidationError"]:
    """The errors to report for `error`. A value that matches no branch of a
    union (`anyOf`, `oneOf`) fails each branch in its own way; report only
    the branch that came closest, the one with the fewest errors, so a legacy
    filter with one stray key is reported at that key and not as every way
    it differs from the other filter shape.

    A branch that wants another JSON type altogether is the furthest, however
    few errors it has: a list of two bad items is reported at the items, not
    as "should be null" because the union also allows null."""
    if not error.context:
        return [error]
    branches: Dict[Any, List["ValidationError"]] = {}
    for child in error.context:
        branch = child.relative_schema_path[0]
        branches.setdefault(branch, []).extend(_closest_branch(child))
    here = tuple(error.absolute_path)

    def distance(found: List["ValidationError"]) -> Tuple[bool, bool, int]:
        other_type = any(
            e.validator == "type" and tuple(e.absolute_path) == here for e in found
        )
        wants_null = other_type and all(e.validator_value == "null" for e in found)
        return other_type, wants_null, len(found)

    return min(branches.values(), key=distance)


def _split(error: "ValidationError") -> Iterator[ContractError]:
    """jsonschema reports an unknown or missing key at the object that holds
    it; report it at the key, as the per-key message says less."""
    path = tuple(error.absolute_path)
    instance, schema, required = error.instance, error.schema, error.validator_value
    if error.validator == "additionalProperties" and isinstance(instance, dict):
        for key in _extra_keys(instance, schema if isinstance(schema, dict) else {}):
            yield path + (key,), "not in the schema"
    elif error.validator == "required" and isinstance(instance, dict):
        for key in required if isinstance(required, list) else []:
            if key not in instance:
                yield path + (key,), "required by the schema, but missing"
    else:
        yield path, _reason(error)


# Each JSON type the schema can ask for, as a noun.
_TYPE_NAMES = {
    "null": "null",
    "boolean": "boolean",
    "number": "number",
    "integer": "whole number",
    "string": "string",
    "array": "list",
    "object": "object",
}


def _reason(error: "ValidationError") -> str:
    """Why the value at `error` fails, in a line. jsonschema's own message
    prints the whole value and every allowed value, which can run to
    thousands of characters."""
    value = _short(error.instance)
    if error.validator == "type":
        expected = error.validator_value
        names = [
            _TYPE_NAMES.get(name, name)
            for name in (expected if isinstance(expected, list) else [expected])
        ]
        got = (
            "null"
            if error.instance is None
            else f"the {_TYPE_NAMES[_json_type(error.instance)]} {value}"
        )
        wanted = " or ".join(
            n if n == "null" else f"{'an' if n[0] in 'aeiou' else 'a'} {n}"
            for n in names
        )
        return f"the schema expects {wanted}; got {got}"
    if error.validator == "enum" and isinstance(error.validator_value, list):
        allowed = error.validator_value
        shown = ", ".join(_short(v) for v in allowed[:4])
        more = f", and {len(allowed) - 4} more" if len(allowed) > 4 else ""
        return f"{value} is not a value the schema allows ({shown}{more})"
    if error.validator == "const":
        return f"{value} is not {_short(error.validator_value)}, the only value the schema allows"
    message = error.message
    return message if len(message) <= 120 else message[:117] + "..."


def _json_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    return "object"


def _short(value: Any, limit: int = 40) -> str:
    """`value` as JSON, cut to `limit` characters."""
    try:
        text = json.dumps(value)
    except (TypeError, ValueError):
        text = repr(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _extra_keys(instance: Dict[str, Any], schema: Dict[str, Any]) -> List[str]:
    declared = schema.get("properties", {})
    patterns = list(schema.get("patternProperties", {}))
    return [
        key
        for key in instance
        if key not in declared and not any(re.search(p, key) for p in patterns)
    ]


def describe(spec: Dict[str, Any], errors: List[ContractError], limit: int = 10) -> str:
    """`errors` as lines for a person to read: grouped under the section and
    panel, run set or settings block each belongs to, named as the user
    knows them, with the reason next to each value. At most `limit` values
    are listed."""
    # A section's own values come before those of its panels, and sections
    # before the run sets, the workspace settings and the rest.
    placed = sorted(
        ((_place(spec, path), reason) for path, reason in errors),
        key=lambda item: item[0][0],
    )
    groups: Dict[str, List[str]] = {}
    for (_, place, rest), reason in placed[:limit]:
        where = "".join(
            f"[{p}]" if isinstance(p, int) else f".{p}" for p in rest
        ).lstrip(".")
        groups.setdefault(place, []).append(
            f"  {where}: {reason}" if where else f"  {reason}"
        )
    lines: List[str] = []
    for place, items in groups.items():
        lines.append(f"{place}:")
        lines.extend(items)
    if len(errors) > limit:
        lines.append(f"and {len(errors) - limit} more")
    return "\n".join(lines)


def _place(spec: Dict[str, Any], path: Path) -> Tuple[Tuple[int, ...], str, Path]:
    """The part of the workspace `path` is in: where it comes in the
    listing, what the user would call it, and the rest of the path inside
    that part."""
    if path[:3] == ("section", "panelBankConfig", "sections") and len(path) > 3:
        index = path[3]
        section = _at(spec, path[:4])
        name = section.get("name") if isinstance(section, dict) else None
        place = f"Section {json.dumps(name)}" if name else f"Section {index + 1}"
        if path[4:5] == ("panels",) and len(path) > 5:
            panel = _at(spec, path[:6])
            view_type = panel.get("viewType") if isinstance(panel, dict) else None
            kind = f" ({view_type})" if isinstance(view_type, str) else ""
            return (
                (0, index, 1, path[5]),
                f"{place}, panel {path[5] + 1}{kind}",
                path[6:],
            )
        return (0, index, 0, 0), place, path[4:]
    if path[:2] == ("section", "runSets") and len(path) > 2:
        return (1, path[2]), f"Run set {path[2] + 1}", path[3:]
    if path[:2] == ("section", "workspaceSettings"):
        return (2,), "Workspace settings", path[2:]
    return (3,), "Workspace", path


def _at(spec: Any, path: Path) -> Any:
    for part in path:
        try:
            spec = spec[part]
        except (KeyError, IndexError, TypeError):
            return None
    return spec
