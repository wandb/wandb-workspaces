"""Asking a server which features it has."""

import types

import pytest

from wandb_workspaces._server_features import server_supports

FEATURE = "VIEW_SAVE_CLIENT_FIELDS"


def features_answer(*features):
    return {"serverInfo": {"features": list(features)}}


ENABLED = features_answer({"name": FEATURE, "isEnabled": True})


class FakeApi:
    """A `wandb.Api()`. Each features query takes the next of `answers`; an
    exception among them is raised."""

    def __init__(self, *answers, base_url="https://api.wandb.test"):
        self.answers = list(answers)
        self.calls = []
        self._service_api = types.SimpleNamespace(
            base_url=base_url, execute_graphql=self._execute
        )

    def _execute(self, query, variables=None):
        self.calls.append(query)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def test_each_server_is_asked_once_for_its_features():
    new_server = FakeApi(ENABLED, base_url="https://api.new.wandb.test")
    old_server = FakeApi(features_answer(), base_url="https://api.old.wandb.test")

    assert server_supports(new_server, FEATURE)
    assert server_supports(new_server, FEATURE)
    assert not server_supports(old_server, FEATURE)

    [query] = new_server.calls
    assert "serverInfo" in query
    assert len(old_server.calls) == 1


@pytest.mark.parametrize(
    "answer",
    [
        features_answer({"name": FEATURE, "isEnabled": False}),
        features_answer({"name": "ARTIFACT_TAGS", "isEnabled": True}),
        {"serverInfo": {"features": None}},
        Exception("connection reset"),
    ],
    ids=["disabled", "not-listed", "no-feature-list", "request-failed"],
)
def test_a_feature_the_server_does_not_report_is_unsupported(answer):
    assert not server_supports(FakeApi(answer), FEATURE)


def test_a_server_that_could_not_be_asked_is_not_asked_again():
    api = FakeApi(Exception("Cannot query field 'features'"), ENABLED)

    assert not server_supports(api, FEATURE)
    assert not server_supports(api, FEATURE)
    assert len(api.calls) == 1
