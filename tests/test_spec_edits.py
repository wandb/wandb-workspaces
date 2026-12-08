"""Applying a workspace's edits onto the spec it was loaded from."""

from wandb_workspaces.workspaces import _spec_edits
from wandb_workspaces.workspaces._spec_edits import (
    apply_edits,
    format_path_lines,
    value_at,
)

LOADED = {
    "section": {
        "version": 7,
        "runSets": [{"id": "rs1", "pageSize": 50, "search": {"query": ""}}],
        "customRunColors": {"run-a": "#f00", "run-b": "#0f0"},
    }
}


def test_no_edit_returns_the_loaded_spec_as_is():
    before = {"section": {"runSets": [{"id": "rs1", "search": {"query": ""}}]}}
    assert apply_edits(LOADED, before, before) is LOADED


def test_an_edited_scalar_changes_only_its_path():
    before = {"section": {"runSets": [{"id": "rs1", "search": {"query": ""}}]}}
    after = {"section": {"runSets": [{"id": "rs1", "search": {"query": "loss"}}]}}

    merged = apply_edits(LOADED, before, after)

    assert merged["section"]["runSets"][0]["search"] == {"query": "loss"}
    assert merged["section"]["runSets"][0]["pageSize"] == 50
    assert merged["section"]["version"] == 7


def test_a_default_the_sdk_fills_in_is_not_added_unless_changed():
    """The SDK rebuilds `pageSize: 10` for a spec that has none. Unchanged,
    it stays absent; changed, it is written."""
    loaded = {"runFeed": {"columnOrder": []}}
    before = {"runFeed": {"columnOrder": [], "pageSize": 10}}

    same = apply_edits(
        loaded, before, {"runFeed": {"columnOrder": ["a"], "pageSize": 10}}
    )
    assert same == {"runFeed": {"columnOrder": ["a"]}}

    changed = apply_edits(
        loaded, before, {"runFeed": {"columnOrder": [], "pageSize": 20}}
    )
    assert changed == {"runFeed": {"columnOrder": [], "pageSize": 20}}


def test_a_key_the_edit_removes_is_removed():
    before = {"customRunColors": {"run-a": "#f00", "run-b": "#0f0"}}
    after = {"customRunColors": {"run-b": "#0f0"}}

    merged = apply_edits(LOADED["section"], before, after)

    assert merged["customRunColors"] == {"run-b": "#0f0"}


def test_a_key_the_edit_adds_is_added():
    before = {"customRunColors": {"run-a": "#f00", "run-b": "#0f0"}}
    after = {"customRunColors": {"run-a": "#f00", "run-b": "#0f0", "run-c": "#00f"}}

    merged = apply_edits(LOADED["section"], before, after)

    assert merged["customRunColors"]["run-c"] == "#00f"


def test_list_items_are_matched_by_id_so_a_move_keeps_unmodeled_fields():
    loaded = [
        {"__id__": "a", "name": "A", "sorted": 1, "unknown": True},
        {"__id__": "b", "name": "B", "sorted": 0},
    ]
    before = [{"__id__": "a", "name": "A"}, {"__id__": "b", "name": "B"}]
    after = [{"__id__": "b", "name": "B"}, {"__id__": "a", "name": "A renamed"}]

    merged = apply_edits(loaded, before, after)

    assert merged == [
        {"__id__": "b", "name": "B", "sorted": 0},
        {"__id__": "a", "name": "A renamed", "sorted": 1, "unknown": True},
    ]


def test_loaded_items_pair_with_rebuilt_items_by_id_when_the_rebuild_reordered_them():
    """The rebuild moves Hidden Panels last, so `before` can be a permutation
    of `loaded`: an edit must still land on the item with the same id."""
    loaded = [
        {"__id__": "hp", "name": "Hidden Panels", "isOpen": False, "sorted": 0},
        {"__id__": "a", "name": "A", "isOpen": True, "extra": 1},
    ]
    before = [
        {"__id__": "a", "name": "A", "isOpen": True},
        {"__id__": "hp", "name": "Hidden Panels", "isOpen": False},
    ]
    after = [
        {"__id__": "a", "name": "A", "isOpen": False},
        {"__id__": "hp", "name": "Hidden Panels", "isOpen": False},
    ]

    merged = apply_edits(loaded, before, after)

    assert merged == [
        {"__id__": "a", "name": "A", "isOpen": False, "extra": 1},
        {"__id__": "hp", "name": "Hidden Panels", "isOpen": False, "sorted": 0},
    ]


def test_items_the_rebuild_gave_an_id_pair_in_order_after_a_reorder():
    """A stored section without `__id__` gets one in the rebuild, so it cannot
    pair by id; with Hidden Panels moved last it is no longer at its index
    either. It pairs with the loaded item left over."""
    loaded = [
        {"__id__": "a", "name": "A"},
        {"__id__": "hp", "name": "Hidden Panels", "sorted": 0},
        {"name": "C", "isOpen": False, "unmodeled": True},
    ]
    before = [
        {"__id__": "a", "name": "A"},
        {"__id__": "gen", "name": "C", "isOpen": False},
        {"__id__": "hp", "name": "Hidden Panels"},
    ]
    after = [
        {"__id__": "a", "name": "A"},
        {"__id__": "gen", "name": "C", "isOpen": True},
        {"__id__": "hp", "name": "Hidden Panels"},
    ]

    merged = apply_edits(loaded, before, after)

    assert merged == [
        {"__id__": "a", "name": "A"},
        {"name": "C", "isOpen": True, "unmodeled": True},
        {"__id__": "hp", "name": "Hidden Panels", "sorted": 0},
    ]


def test_a_new_list_item_is_added_and_a_removed_one_dropped():
    loaded = [{"__id__": "a", "extra": 1}, {"__id__": "b", "extra": 2}]
    before = [{"__id__": "a"}, {"__id__": "b"}]
    after = [{"__id__": "b"}, {"__id__": "c", "name": "new"}]

    merged = apply_edits(loaded, before, after)

    assert merged == [{"__id__": "b", "extra": 2}, {"__id__": "c", "name": "new"}]


def test_items_without_ids_match_by_equality_then_position():
    loaded = [{"key": "x", "extra": 1}, {"key": "y", "extra": 2}]
    before = [{"key": "x"}, {"key": "y"}]
    after = [{"key": "x"}, {"key": "z"}]

    merged = apply_edits(loaded, before, after)

    assert merged == [{"key": "x", "extra": 1}, {"key": "z", "extra": 2}]


def test_an_item_with_a_new_id_takes_nothing_from_the_item_it_replaced():
    loaded = [{"__id__": "a", "key": "loss", "config": {"extra": 1}}]
    before = [{"__id__": "a", "config": {}}]
    after = [{"__id__": "b", "config": {"metrics": ["val_acc"]}}]

    merged = apply_edits(loaded, before, after)

    assert merged == [{"__id__": "b", "config": {"metrics": ["val_acc"]}}]


def test_a_type_change_takes_the_edit():
    assert apply_edits({"a": [1]}, {"a": [1]}, {"a": 1}) == {"a": 1}
    assert apply_edits({"a": 1}, {"a": 1}, {"a": {"b": 2}}) == {"a": {"b": 2}}


def test_value_at_finds_a_path_or_reports_it_missing():
    spec = {"panels": [{"viewType": "Media Browser", "config": {"x": 1}}]}

    assert value_at(spec, ("panels", 0, "config", "x")) == (True, 1)
    assert value_at(spec, ("panels", 0, "config", "missing")) == (False, None)
    assert value_at(spec, ("panels", 3)) == (False, None)


def test_format_path_lines_puts_each_path_on_its_own_line():
    paths = [("section", "runSets", 0, "id"), ("vizExpanded",), ("a",)]

    assert format_path_lines(paths, limit=2) == (
        "  .section.runSets[0].id\n  .vizExpanded\n  and 1 more"
    )


def test_an_item_matched_by_equality_is_not_also_taken_by_position():
    loaded = [{"name": "a", "extra": 1}, {"name": "b", "extra": 2}]
    before = [{"name": "a"}, {"name": "b"}]
    after = [{"name": "c"}, {"name": "a"}]

    assert apply_edits(loaded, before, after) == [
        {"name": "c"},
        {"name": "a", "extra": 1},
    ]


def test_a_copy_listed_before_the_item_it_copies_leaves_that_item_its_fields():
    """The copy takes the original's id and the original the alias, when the
    copy comes first: both still start from the loaded item."""
    stored = {"__id__": "p1", "title": "t", "extra": 1}
    rebuilt = {"__id__": "p1", "title": "t"}
    loaded = [{"__id__": "a", "panels": [stored]}]
    before = [{"__id__": "a", "panels": [rebuilt]}]
    after = [
        {"__id__": "new", "panels": [{"__id__": "p1", "title": "t"}]},
        {"__id__": "a", "panels": [{"__id__": "copy", "title": "t"}]},
    ]
    moved = {("__id__", "p1"): (stored, rebuilt)}

    merged = apply_edits(
        loaded,
        before,
        after,
        moved=moved,
        aliases={("__id__", "copy"): ("__id__", "p1")},
    )

    assert merged == [
        {"__id__": "new", "panels": [stored]},
        {"__id__": "a", "panels": [{**stored, "__id__": "copy"}]},
    ]
    assert moved == {("__id__", "p1"): (stored, rebuilt)}


def test_a_long_list_merges_without_comparing_every_pair(monkeypatch):
    count = 5_000
    loaded = [{"__id__": f"p{i}", "title": i, "extra": 1} for i in range(count)]
    before = [{"__id__": f"p{i}", "title": i} for i in range(count)]
    after = [dict(item) for item in reversed(before)]
    after[0]["title"] = "new"
    lookups = 0
    item_id = _spec_edits._item_id

    def counted(item):
        nonlocal lookups
        lookups += 1
        return item_id(item)

    monkeypatch.setattr(_spec_edits, "_item_id", counted)

    merged = apply_edits(loaded, before, after)

    assert merged[0] == {**loaded[-1], "title": "new"}
    assert merged[1:] == loaded[-2::-1]
    assert lookups < 20 * count
