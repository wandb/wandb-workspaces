"""The save layer: what `Workspace.save()` sends, and what a load records
for it.

A save of a loaded workspace is a three-way merge. The stored spec holds far
more than the public objects (`Workspace`, `Section`, the panels and the
settings) model, so a spec built from them alone would drop the rest. The
spec they describe is built right after loading (the base) and again at save
time; the difference between the two is what the user changed, and it is
applied onto the stored spec.

- `baseline`: what the workspace was last loaded or saved as, the base.
- `rebuild`: the spec the public objects describe.
- `merge`: the three-way merge itself, with lists merged by keyed
  reconciliation. It knows nothing about workspaces.
- `pipeline`: `spec_to_save`, which runs the merge and then the steps the
  merge cannot do on its own.
- `fields_set`: which fields the user assigned, so one set to the value it
  already showed is still written.
- `modern_settings`: the translation between the legacy and the current
  settings blocks, on load and on save.
- `schema_warning`: the warning for values a save wrote outside the schema.
"""

from .baseline import Baseline, record_load, record_save
from .pipeline import spec_to_save
from .rebuild import HIDDEN_PANELS, rebuilt_spec, section_order
from .schema_warning import ISSUES_URL, warn_write_errors, write_warning

__all__ = [
    "HIDDEN_PANELS",
    "ISSUES_URL",
    "Baseline",
    "rebuilt_spec",
    "record_load",
    "record_save",
    "section_order",
    "spec_to_save",
    "warn_write_errors",
    "write_warning",
]
