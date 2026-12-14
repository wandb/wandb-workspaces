"""The client name and schema version a workspace save sends."""

import importlib.metadata
from unittest.mock import Mock

import pytest

from wandb_workspaces import _client_metadata, _viewspec


def test_client_name_is_the_package_name_and_version():
    version = importlib.metadata.version("wandb-workspaces")
    assert _client_metadata.client_name() == f"wandb-workspaces/{version}"


def test_client_name_is_the_name_alone_without_package_metadata(monkeypatch):
    def not_found(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", not_found)
    assert _client_metadata.client_name() == "wandb-workspaces"


def test_schema_version_is_the_version_both_pinned_schemas_carry():
    version = _client_metadata.schema_version()
    assert version
    for name in (_viewspec.WRITE_SCHEMA, _viewspec.READ_SCHEMA):
        assert f"/viewspec/{version}/" in _viewspec.load_schema(name)["$id"]


@pytest.mark.parametrize(
    "load_schema",
    [
        Mock(return_value={}),
        Mock(return_value={"$id": "https://wandb.ai/schemas/viewspec.schema.json"}),
        Mock(side_effect=FileNotFoundError),
    ],
    ids=["no-id", "no-version", "unreadable"],
)
def test_no_schema_version_when_the_pinned_schema_has_none(monkeypatch, load_schema):
    monkeypatch.setattr(_viewspec, "load_schema", load_schema)
    assert _client_metadata.schema_version() is None
