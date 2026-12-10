import pytest

from wandb_workspaces import _server_features


@pytest.fixture(autouse=True)
def forget_server_features():
    # Clear the cache of server features before each test.
    _server_features._features_by_server.clear()
