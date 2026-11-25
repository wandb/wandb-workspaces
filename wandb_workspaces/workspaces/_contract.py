"""Check a workspace spec against the view spec schema's contracts.

The schema is the copy pinned in `wandb_workspaces/_viewspec/schema/`. The
read contract is what the app loads, legacy shapes included; the write
contract is the only shape a client may save. Each schema names its root for
a project workspace under `x-view-types`.
"""

import functools
import re
from typing import Any, Dict, Iterator, List, Tuple

import jsonschema
from jsonschema.exceptions import ValidationError, best_match

from wandb_workspaces import _viewspec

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
def _validator(schema_name: str) -> jsonschema.Draft7Validator:
    schema = _viewspec.load_schema(schema_name)
    root = schema["x-view-types"][VIEW_TYPE]
    return jsonschema.Draft7Validator(
        {"$ref": f"#/definitions/{root}", "definitions": schema["definitions"]}
    )


def _errors(schema_name: str, spec: Dict[str, Any]) -> List[ContractError]:
    """One error per offending value, at that value's path, so a caller can
    tell a carried-over key from an edited one. A value that matches no
    branch of a union is reported where the closest branch fails, or at the
    value itself when no branch comes closer than the others."""
    errors: List[ContractError] = []
    for error in _validator(schema_name).iter_errors(spec):
        errors.extend(_split(best_match([error]) or error))
    return sorted(errors, key=lambda e: [str(p) for p in e[0]])


def _split(error: ValidationError) -> Iterator[ContractError]:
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
