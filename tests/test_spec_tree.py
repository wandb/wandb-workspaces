"""The stored spec kept as a tree of the generated read models
(`wandb_workspaces/workspaces/_spec_tree.py`): a loaded workspace holds the
tree, the dict a save starts from is its dump, and a spec the read contract
rejects loads and saves from the dict alone."""

import copy

import wandb_workspaces.workspaces as ws
from wandb_workspaces._viewspec import read
from wandb_workspaces.workspaces import _spec_tree

from .fake_view_server import FakeViewServer, load_workspace, save_workspace
from .spec_harness import SPECS_DIR, diff_specs, load_spec, minimal_spec, run_set

APP_SPEC = load_spec(SPECS_DIR / "app-panel-sandbox.json")


def test_a_loaded_workspace_keeps_the_stored_spec_as_a_tree():
    workspace = load_workspace(FakeViewServer(spec=copy.deepcopy(APP_SPEC)))

    assert isinstance(workspace._loaded_model, read.ProjectPageViewSpec)
    assert workspace._loaded_spec == _spec_tree.dump(workspace._loaded_model)
    diff = diff_specs(APP_SPEC, workspace._loaded_spec)
    assert diff.is_lossless and not diff.added, diff.summary()


def test_the_tree_keeps_keys_the_schema_does_not_declare():
    spec = copy.deepcopy(APP_SPEC)
    spec["section"]["notInTheSchema"] = {"kept": [1, 2]}
    workspace = load_workspace(FakeViewServer(spec=spec))

    assert workspace._loaded_spec["section"]["notInTheSchema"] == {"kept": [1, 2]}


def test_a_spec_the_read_contract_rejects_loads_and_saves_from_the_dict():
    """`selections.bounds` is required; a spec stored without it has no
    tree, and an unedited save still sends it back as stored."""
    spec = minimal_spec(runSets=[run_set(selections={"root": 1, "tree": []})])
    server = FakeViewServer(spec=copy.deepcopy(spec))
    workspace = load_workspace(server)

    assert workspace._loaded_model is None
    assert workspace._loaded_spec == spec

    save_workspace(server, workspace)
    [saved] = server.saved_specs()
    assert saved == spec


def test_the_tree_follows_a_save():
    server = FakeViewServer(spec=copy.deepcopy(APP_SPEC))
    workspace = load_workspace(server)
    workspace.sections[0].is_open = not workspace.sections[0].is_open
    save_workspace(server, workspace)
    [saved] = server.saved_specs()

    assert workspace._loaded_spec == saved
    assert _spec_tree.dump(workspace._loaded_model) == saved


def test_a_new_workspace_gets_its_tree_on_the_first_save():
    workspace = ws.Workspace(entity="ent", project="proj", name="probe")
    assert workspace._loaded_model is None

    server = FakeViewServer()
    save_workspace(server, workspace)
    [saved] = server.saved_specs()

    assert isinstance(workspace._loaded_model, read.ProjectPageViewSpec)
    assert _spec_tree.dump(workspace._loaded_model) == saved
