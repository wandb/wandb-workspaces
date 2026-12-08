"""Apply the edits made to a loaded workspace onto the spec it was loaded from.

The SDK's public objects cover a fraction of a workspace spec. Rebuilding the
spec from them on save, as the SDK did, drops every field they do not model
and resets every field they fill with a default. Instead, a save starts from
the spec as loaded and changes only what the user changed.

This is a three-way merge. `apply_edits(loaded, before, after)` takes the
spec as loaded, what the SDK rebuilds from the public objects right after
loading (`before`, the base), and what it rebuilds at save time (`after`).
Where `before` and `after` agree, the loaded value is kept, whatever it is.
Where they differ, the user made an edit, and `after` wins at that path.
Keys the SDK does not model are never in `before` or `after`, so they pass
through. It differs from a merge of three versions of one document in two
ways: the base is the SDK's partial view of the loaded spec, not the spec
itself, and only one side is ever edited, so there are no conflicts to
resolve. (A change made on the server since the load is refused by the
server, not merged.)

Lists are merged by keyed reconciliation: the items of `before` and `after`
are matched by a key, not by position, and each matched pair is merged. The
key of a section, panel or run set is its `__id__` or `id`, and a scalar is
its own key. An item with no key falls back to equality and then to
position. So a panel the user reordered or a section they renamed keeps the
fields the SDK does not model, and an item whose key is new is new content.
An item that left its list for another one (a panel moved to another section)
is found through `moved` (see `moved_items`), so it keeps them too. A copy,
which the rebuild gives an id of its own, is found through `aliases`: it
starts from the item it was copied from, under its own id.

`force_paths` covers the one edit the comparison cannot see: a field assigned
the value the SDK already showed for it, when the loaded spec lacks the key.
"""

from collections import deque
from typing import Any, Deque, Dict, Iterable, List, NamedTuple, Optional, Set, Tuple

ID_KEYS = ("__id__", "id")

ItemId = Tuple[str, str]
# For an item's id: the item as loaded, and as rebuilt right after loading.
Moved = Dict[ItemId, Tuple[Any, Any]]
# For the id the rebuild gave a copy: the id of the item it was copied from.
Aliases = Dict[ItemId, ItemId]


def apply_edits(
    loaded: Any,
    before: Any,
    after: Any,
    moved: Optional[Moved] = None,
    aliases: Optional[Aliases] = None,
) -> Any:
    """`loaded` with the changes between `before` and `after` applied: the
    three-way merge of the module docstring, with `before` as the base."""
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
                merged[key] = apply_edits(
                    loaded[key], before[key], value, moved, aliases
                )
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
        return _apply_list_edits(loaded, before, after, moved, aliases)
    return after


class _Source(NamedTuple):
    """Where an item of a saved list comes from: the item as loaded and its
    rebuild right after loading. For a copy, `copy_of` is the id of the item
    it was copied from, which `loaded` and `before` then describe."""

    loaded: Any
    before: Any
    copy_of: Optional[ItemId] = None


def _apply_list_edits(
    loaded: list,
    before: list,
    after: list,
    moved: Optional[Moved],
    aliases: Optional[Aliases],
) -> list:
    sources = _sources(loaded, before, after, moved, aliases)
    return [
        _merge_item(item, source, moved, aliases)
        for item, source in zip(after, sources)
    ]


def _sources(
    loaded: list,
    before: list,
    after: list,
    moved: Optional[Moved],
    aliases: Optional[Aliases],
) -> List[Optional[_Source]]:
    """The plan for a list: for each item of `after`, the loaded item it
    starts from, or None for new content. An item is found in its own list
    by its key, and otherwise among the items of the other lists (`moved`)
    or as a copy (`aliases`). Decided for the whole list before anything is
    merged, and
    without changing `moved`, so the result does not depend on the order
    the lists of a spec are visited in."""
    pairs = pair_loaded(loaded, before)
    matches = _match_before(before, after, positional=len(loaded) == len(before))
    sources: List[Optional[_Source]] = []
    for item, j in zip(after, matches):
        if j is None:
            sources.append(_source_elsewhere(item, moved, aliases))
            continue
        k = pairs[j]
        sources.append(_Source(loaded[k], before[j]) if k is not None else None)
    return sources


def _match_before(before: list, after: list, positional: bool) -> List[Optional[int]]:
    """Keyed reconciliation of two lists: for each item of `after`, the
    index of the item of `before` it is, or None. An item with an id matches the item with that id; one without
    matches an equal item, each item of `before` matching once. With
    `positional`, when the lists have the same length, an item with no id
    that is still unmatched takes the item at its own index if nothing else
    matched it. An item with an id that matched nothing is new content, and
    takes nothing from the item it replaced."""
    by_key: Dict[Any, Deque[int]] = {}
    unkeyed: List[int] = []
    for j, candidate in enumerate(before):
        found, key = _match_key(candidate)
        if found:
            by_key.setdefault(key, deque()).append(j)
        else:
            unkeyed.append(j)
    matches: List[Optional[int]] = []
    for item in after:
        found, key = _match_key(item)
        match: Optional[int] = None
        if found:
            queue = by_key.get(key)
            if queue:
                match = queue.popleft()
        else:
            # A dict or list with no id: compared with the others like it.
            for position, j in enumerate(unkeyed):
                if before[j] == item:
                    match = unkeyed.pop(position)
                    break
        matches.append(match)
    if positional and len(before) == len(after):
        taken = {j for j in matches if j is not None}
        for index, item in enumerate(after):
            if matches[index] is None and index not in taken and _item_id(item) is None:
                matches[index] = index
                taken.add(index)
    return matches


def _match_key(item: Any) -> Tuple[bool, Any]:
    """`(found, key)`: the key an item is reconciled by, which two items
    share exactly when they match. An item with an id or a scalar has one."""
    item_id = _item_id(item)
    if item_id is not None:
        return True, ("id", item_id)
    if isinstance(item, (dict, list)):
        return False, None
    return True, ("value", item)


def _source_elsewhere(
    item: Any, moved: Optional[Moved], aliases: Optional[Aliases]
) -> Optional[_Source]:
    """The source of an item that is not from its own list: one that came
    from another list, or a copy of one, wherever the original now is."""
    item_id = _item_id(item)
    if item_id is None or not moved:
        return None
    if item_id in moved:
        return _Source(*moved[item_id])
    original = aliases.get(item_id) if aliases else None
    if original is not None and original in moved:
        return _Source(*moved[original], copy_of=original)
    return None


def _merge_item(
    item: Any,
    source: Optional[_Source],
    moved: Optional[Moved],
    aliases: Optional[Aliases],
) -> Any:
    if source is None:
        return _new_item(item, moved, aliases)
    if source.copy_of is None:
        return apply_edits(source.loaded, source.before, item, moved, aliases)
    # A copy: the item it was copied from with the copy's edits, under the
    # copy's own id.
    key, own_id = source.copy_of[0], item[source.copy_of[0]]
    copied = apply_edits(
        source.loaded,
        source.before,
        {**item, key: source.copy_of[1]},
        moved,
        aliases,
    )
    return {**copied, key: own_id}


def _new_item(item: Any, moved: Optional[Moved], aliases: Optional[Aliases]) -> Any:
    """`item`, which is new to its list, with the items in its own lists
    resolved: a new section may hold a panel moved or copied out of a loaded
    one, and that panel still starts from what it was loaded as."""
    if not isinstance(item, dict) or not (moved or aliases):
        return item
    return {
        key: _apply_list_edits([], [], value, moved, aliases)
        if isinstance(value, list)
        else value
        for key, value in item.items()
    }


def moved_items(
    loaded_lists: List[list], before_lists: List[list], after_lists: List[list]
) -> Moved:
    """For `apply_edits`: each item of `before_lists` by id, with the item it
    was loaded as and its rebuild right after loading, so an item that
    turns up in another list is still matched. `loaded_lists[i]` is the list
    `before_lists[i]` was rebuilt from. An id found more than once in
    `after_lists` (the same object listed twice) is left out: the extra one
    is new content."""
    origin: Moved = {}
    for loaded, before in zip(loaded_lists, before_lists):
        for j, k in enumerate(pair_loaded(loaded, before)):
            item_id = _item_id(before[j])
            if item_id is not None and k is not None:
                origin[item_id] = (loaded[k], before[j])
    count: Dict[ItemId, int] = {}
    for after in after_lists:
        for item in after:
            item_id = _item_id(item)
            if item_id is not None:
                count[item_id] = count.get(item_id, 0) + 1
    return {
        item_id: pair for item_id, pair in origin.items() if count.get(item_id) == 1
    }


def pair_loaded(loaded: list, before: list) -> List[Optional[int]]:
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
        free = (index for index in range(len(loaded)) if index not in taken)
        for j, match in enumerate(pairs):
            if match is None:
                pairs[j] = next(free)
    return pairs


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
    as loaded is not written into: a copy and its original may share
    it, and a seeded settings block must stop being one once something
    under it is written (see _modern_settings.SeededBlock)."""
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


def format_path_lines(paths: List[Tuple[Any, ...]], limit: int = 5) -> str:
    """`paths` one per line, indented, to follow a line that ends in a colon."""
    lines = [f"  {json_path(p)}" for p in paths[:limit]]
    if len(paths) > limit:
        lines.append(f"  and {len(paths) - limit} more")
    return "\n".join(lines)
