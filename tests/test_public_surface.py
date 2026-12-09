"""The public interface of `wandb_workspaces.workspaces` does not grow by accident.

`public_surface.json` records every public name of the package, and for each
class its constructor parameters (with their simple defaults), its public
fields and its public attributes. A change that adds or removes one fails
here. If the change is intended, rerun with `UPDATE_PUBLIC_SURFACE=1` and
commit the new listing, so the difference shows up in review.
"""

import dataclasses
import inspect
import json
import os
import pathlib
import pkgutil
from typing import Any, Dict, List

import wandb_workspaces
import wandb_workspaces.workspaces as ws

LISTING = pathlib.Path(__file__).parent / "public_surface.json"
SIMPLE = (bool, int, float, str, type(None))


def _parameters(obj: Any) -> List[str]:
    """Each parameter of `obj`, with its default when that is a plain value."""
    try:
        signature = inspect.signature(obj)
    except (TypeError, ValueError):
        return []
    parameters = []
    for parameter in signature.parameters.values():
        default = parameter.default
        if default is not inspect.Parameter.empty and isinstance(default, SIMPLE):
            parameters.append(f"{parameter.name}={default!r}")
        else:
            parameters.append(parameter.name)
    return parameters


def _is_public(name: str) -> bool:
    return not name.startswith("_")


def _attributes(cls: type) -> List[str]:
    """The public attributes of `cls`, leaving out those it only inherits
    from a builtin such as `Exception`: those belong to the Python version
    (`add_note` arrived in 3.11), not to this package."""
    names = {
        name
        for klass in cls.__mro__
        if klass.__module__ != "builtins"
        for name in vars(klass)
    }
    return sorted(filter(_is_public, names))


def public_surface() -> Dict[str, Any]:
    modules = [
        module.name
        for module in pkgutil.walk_packages(
            wandb_workspaces.__path__, "wandb_workspaces."
        )
        if all(_is_public(part) for part in module.name.split("."))
    ]
    surface: Dict[str, Any] = {"modules": sorted(modules)}
    for name in sorted(filter(_is_public, dir(ws))):
        obj = getattr(ws, name)
        if inspect.ismodule(obj):
            continue
        if inspect.isclass(obj):
            entry: Dict[str, Any] = {
                "parameters": _parameters(obj),
                "attributes": _attributes(obj),
            }
            if dataclasses.is_dataclass(obj):
                entry["fields"] = [
                    field.name
                    for field in dataclasses.fields(obj)
                    if _is_public(field.name)
                ]
            surface[name] = entry
        elif callable(obj):
            surface[name] = {"parameters": _parameters(obj)}
        else:
            surface[name] = type(obj).__name__
    return surface


def test_the_public_surface_is_the_recorded_one():
    surface = public_surface()
    if os.environ.get("UPDATE_PUBLIC_SURFACE"):
        LISTING.write_text(json.dumps(surface, indent=2, sort_keys=True) + "\n")
    recorded = json.loads(LISTING.read_text())
    assert surface == recorded, (
        "The public interface of wandb_workspaces.workspaces changed. If that is "
        "intended, rerun with UPDATE_PUBLIC_SURFACE=1 and commit the listing."
    )
