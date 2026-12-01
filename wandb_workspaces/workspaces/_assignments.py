"""Record which public fields of an object were assigned after it was built.

A save applies an object's edits onto the node it was loaded from, and finds
most of them by comparing what the object describes now with what it
described right after loading. One edit that comparison cannot see is a field
set to the value it already had, which matters when the stored spec lacks the
key: the user asked for the SDK's default to be written, and nothing changed.
So each tracked class also records the names of the fields assigned since it
was loaded, and a save writes those whether or not their value moved.

`tracked` wraps a class's `__setattr__`, which pydantic installs on each
dataclass with `validate_assignment`, so it is applied after the dataclass
decorator, outermost. The record lives in a `_assigned` field declared with
`tracking_field()`, excluded from comparison and repr. Private attributes are
not recorded; the record is cleared after a load and after a save.
"""

import dataclasses
from typing import Any, Iterable, Set

FIELD = "_assigned"
SCALARS = (bool, int, float, str, type(None))


def tracking_field() -> Any:
    """The `_assigned` field for a tracked class: an empty set per instance,
    not part of `__init__`, `__eq__` or `__repr__`."""
    return dataclasses.field(default_factory=set, init=False, repr=False, compare=False)


def tracked(cls: Any) -> Any:
    """Class decorator: record every public attribute assigned on an instance."""
    base_setattr = cls.__setattr__

    def __setattr__(self: Any, name: str, value: Any) -> None:
        # Assigning an object back to itself (`s.layout_settings =
        # s.layout_settings`) is not an edit; assigning a scalar is, even to
        # the value it had, as that is how a default gets written.
        same_object = (
            not name.startswith("_")
            and not isinstance(value, SCALARS)
            and self.__dict__.get(name) is value
        )
        base_setattr(self, name, value)
        if not name.startswith("_") and not same_object:
            assigned = self.__dict__.get(FIELD)
            if assigned is not None:
                assigned.add(name)

    cls.__setattr__ = __setattr__
    return cls


def assigned(obj: Any) -> Set[str]:
    """The public fields assigned on `obj` since its record was last cleared."""
    record = getattr(obj, FIELD, None)
    return set(record) if record else set()


def clear(objs: Iterable[Any]) -> None:
    """Forget the assignments recorded on each of `objs`."""
    for obj in objs:
        record = getattr(obj, FIELD, None)
        if record:
            record.clear()
