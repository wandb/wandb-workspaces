"""Check a workspace spec against the view spec schema's contracts.

The schema is the copy pinned in `wandb_workspaces/_viewspec/schema/`. The
read contract is what the app loads, legacy shapes included; the write
contract is the only shape a client may save. Each schema names its root for
a project workspace under `x-view-types`.
"""

import functools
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
    return sorted(found.items(), key=lambda item: [str(p) for p in item[0]])


def _closest_branch(error: "ValidationError") -> List["ValidationError"]:
    """The errors to report for `error`. A value that matches no branch of a
    union (`anyOf`, `oneOf`) fails each branch in its own way; report only
    the branch that came closest, the one with the fewest errors, so a legacy
    filter with one stray key is reported at that key and not as every way
    it differs from the other filter shape."""
    if not error.context:
        return [error]
    branches: Dict[Any, List["ValidationError"]] = {}
    for child in error.context:
        branch = child.relative_schema_path[0]
        branches.setdefault(branch, []).extend(_closest_branch(child))
    return min(branches.values(), key=len)


def _split(error: "ValidationError") -> Iterator[ContractError]:
    """jsonschema reports an unknown or missing key at the object that holds
    it; report it at the key, as the per-key message says less."""
    path = tuple(error.absolute_path)
    instance, schema, required = error.instance, error.schema, error.validator_value
    if error.validator == "additionalProperties" and isinstance(instance, dict):
        for key in _extra_keys(instance, schema if isinstance(schema, dict) else {}):
            yield path + (key,), f"{key!r} is not in the contract"
    elif error.validator == "required" and isinstance(instance, dict):
        for key in required if isinstance(required, list) else []:
            if key not in instance:
                yield path + (key,), f"{key!r} is required"
    else:
        yield path, error.message


def _extra_keys(instance: Dict[str, Any], schema: Dict[str, Any]) -> List[str]:
    declared = schema.get("properties", {})
    patterns = list(schema.get("patternProperties", {}))
    return [
        key
        for key in instance
        if key not in declared and not any(re.search(p, key) for p in patterns)
    ]
