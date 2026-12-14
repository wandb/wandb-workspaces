"""A save tells the server which client sent it and which view spec schema
that client checks against, when the server takes those fields."""

import copy
import json
from unittest.mock import patch

import wandb_workspaces.workspaces as ws
from wandb_workspaces import _client_metadata

from .fake_view_server import (
    UNKNOWN_FIELD_MESSAGE,
    FakeViewServer,
    capture_termwarns,
    load_workspace,
    save_workspace,
    sends_client_fields,
    sends_last_updated_at,
)


def client_fields(upsert):
    _, variables = upsert
    return {k: variables[k] for k in ("clientName", "schemaVersion") if k in variables}


def expected_fields():
    return {
        "clientName": _client_metadata.client_name(),
        "schemaVersion": _client_metadata.schema_version(),
    }


def test_every_kind_of_save_sends_the_client_name_and_schema_version():
    server = FakeViewServer()

    with patch("wandb.Api", return_value=server.api):
        workspace = ws.Workspace(entity="ent", project="proj")
        workspace.save()  # a new view
        workspace.save()  # an existing view
        workspace.save_as_new_view()

    upserts = server.upserts()
    assert [client_fields(u) for u in upserts] == [expected_fields()] * 3
    assert expected_fields()["clientName"].startswith("wandb-workspaces/")
    assert expected_fields()["schemaVersion"]
    query, _ = upserts[0]
    assert "$clientName: String" in query
    assert "clientName: $clientName" in query
    assert "$schemaVersion: String" in query
    assert "schemaVersion: $schemaVersion" in query
    # The server is asked for its features once, not once a save.
    assert len(server.feature_queries()) == 1


def test_a_server_without_the_fields_gets_the_same_save_without_them(monkeypatch):
    warnings = capture_termwarns(monkeypatch)
    stored = json.loads(
        ws.Workspace(entity="ent", project="proj")
        ._to_model()
        .spec.model_dump_json(by_alias=True, exclude_none=True)
    )
    new_server = FakeViewServer(spec=copy.deepcopy(stored))
    old_server = FakeViewServer(spec=copy.deepcopy(stored), client_fields=False)
    old_server.client.base_url = "https://api.old.wandb.test"

    for server in (new_server, old_server):
        workspace = load_workspace(server)
        workspace.name = "Renamed"
        save_workspace(server, workspace)

    # One request to the old server, not a refused one followed by a retry.
    [old_upsert] = old_server.upserts()
    assert not sends_client_fields(old_upsert)
    assert sends_client_fields(new_server.upserts()[0])
    assert old_server.saved_specs() == new_server.saved_specs()
    assert warnings == []


def test_the_retry_without_the_conflict_check_keeps_the_client_fields(monkeypatch):
    capture_termwarns(monkeypatch)
    server = FakeViewServer(unknown_field_message=UNKNOWN_FIELD_MESSAGE)
    workspace = load_workspace(server)

    save_workspace(server, workspace)

    checked, unchecked = server.upserts()
    assert sends_last_updated_at(checked)
    assert not sends_last_updated_at(unchecked)
    assert client_fields(checked) == expected_fields()
    assert client_fields(unchecked) == expected_fields()
    assert len(server.feature_queries()) == 1


def test_no_schema_version_is_sent_when_the_pinned_schema_has_none(monkeypatch):
    monkeypatch.setattr(_client_metadata, "schema_version", lambda: None)
    server = FakeViewServer()
    workspace = load_workspace(server)

    save_workspace(server, workspace)

    [(query, variables)] = server.upserts()
    assert "schemaVersion" not in query
    assert "schemaVersion" not in variables
    assert variables["clientName"] == _client_metadata.client_name()
