"""Apply the edits made to a loaded workspace onto the spec it was loaded from.

The SDK's public objects cover a fraction of a workspace spec. Rebuilding the
spec from them on save, as the SDK did, drops every field they do not model
and resets every field they fill with a default. Instead, a save starts from
the spec as loaded and changes only what the user changed.

`apply_edits(loaded, before, after)` takes a node of the spec as loaded, what
the object that owns it described right after loading (`before`), and what it
describes at save time (`after`). Where `before` and `after` agree, the loaded
value is kept, whatever it is. Where they differ, the user made an edit, and
`after` wins at that path. Keys the SDK does not model are never in `before`
or `after`, so they pass through. `force_paths` then writes the fields the
user assigned whether or not they changed.

Each owner (the workspace root, a section, the run set) applies its own
edits onto its own node, and a panel's node follows the panel object, so the
lists of sections and panels are assembled from their owners rather than
paired. Lists inside an owner's node (pinned columns, group keys, sort keys)
are matched by `__id__` or `id`, falling back to equality and then to
position.
"""

from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

ID_KEYS = ("__id__", "id")


def apply_edits(loaded: Any, before: Any, after: Any) -> Any:
    """`loaded` with the changes between `before` and `after` applied."""
    if before == after:
        return loaded
    if (
        isinstance(loaded, dict)
        and isinstance(before, dict)
        and isinstance(after, dict)
    ):
        merged = dict(loaded)
        for key, value in after.items():
            if key not in before:
                merged[key] = value
            elif key in loaded:
                merged[key] = apply_edits(loaded[key], before[key], value)
            elif before[key] != value:
                merged[key] = value
        for key in before:
            if key not in after:
                merged.pop(key, None)
        return merged
    if (
        isinstance(loaded, list)
        and isinstance(before, list)
        and isinstance(after, list)
    ):
        return _apply_list_edits(loaded, before, after)
    return after


def _apply_list_edits(loaded: list, before: list, after: list) -> list:
    pairs = _pair_loaded(loaded, before)
    positional = len(loaded) == len(before) == len(after)
    used: Set[int] = set()
    merged = []
    for index, item in enumerate(after):
        j = _match(item, before, used)
        if j is None and positional and index not in used:
            j = index
        if j is None:
            merged.append(item)
            continue
        used.add(j)
        k = pairs[j]
        merged.append(
            apply_edits(loaded[k], before[j], item) if k is not None else item
        )
    return merged


def _pair_loaded(loaded: list, before: list) -> List[Optional[int]]:
    """For each item of `before`, the index of the item of `loaded` it was
    rebuilt from, or None. Items with the same id pair whatever their
    positions, as the rebuild may reorder a list (Hidden Panels goes last).
    When the lists have the same length, the items left over pair in order:
    the rebuild gives an id to an item that had none, so they cannot pair by
    id, and the reorder may have moved them off their index."""
    by_id: Dict[Tuple[str, str], int] = {}
    for index, item in enumerate(loaded):
        item_id = _item_id(item)
        if item_id is not None and item_id not in by_id:
            by_id[item_id] = index
    pairs: List[Optional[int]] = []
    taken: Set[int] = set()
    for item in before:
        item_id = _item_id(item)
        match: Optional[int] = by_id.get(item_id) if item_id is not None else None
        if match is not None and match in taken:
            match = None
        pairs.append(match)
        if match is not None:
            taken.add(match)
    if len(loaded) == len(before):
        free = [index for index in range(len(loaded)) if index not in taken]
        for j, match in enumerate(pairs):
            if match is None:
                pairs[j] = free.pop(0)
    return pairs


def _match(item: Any, before: list, used: Set[int]) -> Optional[int]:
    item_id = _item_id(item)
    if item_id is not None:
        for j, candidate in enumerate(before):
            if j not in used and _item_id(candidate) == item_id:
                return j
        # An id with no counterpart is new content.
        return None
    for j, candidate in enumerate(before):
        if j not in used and candidate == item:
            return j
    return None


def _item_id(item: Any) -> Optional[Tuple[str, str]]:
    if isinstance(item, dict):
        for key in ID_KEYS:
            value = item.get(key)
            if isinstance(value, str) and value:
                return (key, value)
    return None


def force_paths(merged: Any, after: Any, paths: Iterable[Tuple[Any, ...]]) -> None:
    """Write `after`'s value at each of `paths` into `merged`, whether or not
    `apply_edits` saw a change there: a field the user assigned is written
    even when it already held that value, so a default the stored spec lacks
    is written when asked for. A path `after` does not have is removed."""
    for path in paths:
        found, value = value_at(after, path)
        if found:
            set_at(merged, path, value)
        else:
            delete_at(merged, path)


def set_at(spec: Any, path: Tuple[Any, ...], value: Any) -> None:
    """Set `path` in `spec` to `value`, creating the dicts on the way. The
    dicts along the path are replaced by copies, so a node the overlay kept
    as loaded is no longer the same object once something under it is
    written: that is how a seeded settings block is told apart from one no
    edit reached (see _modern_settings.unseed)."""
    node = _detached(spec, path[:-1])
    if node is None:
        return
    if isinstance(node, dict) or (isinstance(node, list) and _has(node, path[-1])):
        node[path[-1]] = value


def delete_at(spec: Any, path: Tuple[Any, ...]) -> None:
    """Remove `path` from `spec` if it is there, copying the dicts on the way
    as `set_at` does."""
    if not path:
        return
    found, _ = value_at(spec, path)
    if not found:
        return
    parent = _detached(spec, path[:-1])
    if isinstance(parent, dict):
        parent.pop(path[-1], None)


def _detached(spec: Any, path: Tuple[Any, ...]) -> Any:
    """The node at `path`, with every dict on the way replaced by a copy of
    itself in its parent; a missing dict is created. None when the path
    runs through a list index that is not there or through a scalar."""
    node = spec
    for part in path:
        if isinstance(node, dict):
            child = node.get(part)
            if child is None:
                child = {}
            elif isinstance(child, dict):
                child = dict(child)
            node[part] = child
            node = child
        elif _has(node, part):
            child = node[part]
            if isinstance(child, dict):
                child = dict(child)
                node[part] = child
            node = child
        else:
            return None
    return node


def value_at(spec: Any, path: Tuple[Any, ...]) -> Tuple[bool, Any]:
    """`(found, value)` for `path` in `spec`."""
    node = spec
    for part in path:
        if not _has(node, part):
            return False, None
        node = node[part]
    return True, node


def _has(node: Any, part: Any) -> bool:
    if isinstance(node, dict):
        return part in node
    if isinstance(node, list):
        return isinstance(part, int) and 0 <= part < len(node)
    return False


def json_path(path: Tuple[Any, ...]) -> str:
    return "".join(f"[{p}]" if isinstance(p, int) else f".{p}" for p in path) or "$"


def format_paths(paths: List[Tuple[Any, ...]], limit: int = 5) -> str:
    shown = ", ".join(json_path(p) for p in paths[:limit])
    if len(paths) > limit:
        shown += f" and {len(paths) - limit} more"
    return shown
