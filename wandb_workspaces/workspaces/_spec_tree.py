"""The stored spec as a tree of the models generated from the read contract.

A loaded workspace keeps the spec the server stored as `Workspace._loaded_spec`,
the dict a save applies the user's edits onto (see _spec_edits). This module
gives that spec a typed form: `parse` reads it into `read.ProjectPageViewSpec`,
which keeps every key it does not declare, and `dump` writes it back as the
same dict. The public objects will take references into this tree and edit it
in place, each owning its slice of the loaded spec, which retires the diff of
rebuilds; until then the tree only backs `_loaded_spec`, and the corpus tests
check that its dump is the stored spec.

`parse` returns None for a spec the read contract rejects (one stored before a
field became required, say); such a workspace loads and saves from the dict.

The generated models take a moment to import, so they are imported on first
use rather than with the package.
"""

from typing import Any, Dict, Optional

from pydantic import ValidationError

# A `read.ProjectPageViewSpec`. Typed loosely so that importing this module
# does not import the generated models.
Tree = Any


def parse(spec: Dict[str, Any]) -> Optional[Tree]:
    """The spec as a tree of read models, or None when the read contract
    rejects it."""
    from wandb_workspaces._viewspec import read

    try:
        return read.ProjectPageViewSpec.model_validate(spec)
    except ValidationError:
        return None


def dump(tree: Tree) -> Dict[str, Any]:
    """The tree as the spec dict it was parsed from: declared and undeclared
    keys alike, and only the keys that were present."""
    return tree.model_dump(mode="json", by_alias=True, exclude_unset=True)
