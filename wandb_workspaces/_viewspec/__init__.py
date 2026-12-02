"""The view spec schema, pinned from wandb/core.

`schema/viewspec.schema.json` is the read contract: every shape the app
loads, legacy ones included. `schema/viewspec.lean.schema.json` is the write
contract: the only shape a client may save. `schema/SOURCE.json` records the
wandb/core commit they were copied from; `scripts/sync_schema.py` moves them
to a newer one.
"""

import functools
import json
import pathlib
from typing import Any, Dict

SCHEMA_DIR = pathlib.Path(__file__).resolve().parent / "schema"
READ_SCHEMA = "viewspec.schema.json"
WRITE_SCHEMA = "viewspec.lean.schema.json"


@functools.lru_cache(maxsize=None)
def load_schema(name: str) -> Dict[str, Any]:
    """The pinned schema file `name`, parsed once."""
    return json.loads((SCHEMA_DIR / name).read_text())
