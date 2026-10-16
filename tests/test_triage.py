import json
from unittest.mock import Mock

from fastapi.testclient import TestClient
import pytest

from triage.adapters import classifiers
from triage.adapters.classifiers import LocalVllmClassifier
from triage.adapters.http import create_app
from triage.application import ClassifierUnavailable, ScreenRequest
from triage.bootstrap import create_screen, load_cases
from triage.domain import Classification, Route


@pytest.mark.parametrize("case", load_cases())
def test_fixture_routing(case, monkeypatch):
    monkeypatch.setenv("TRIAGE_BACKEND", "fixture")
    assert create_screen().run(case["text"]).route == case["expected_route"]


def test_recognized_identifier_stays_local():
    classifier = Mock()
    result = ScreenRequest(classifier).run(
        "A synthetic test card is 4242 4242 4242 4242."
    )
    assert result.route is Route.HOLD
    classifier.classify.assert_not_called()


def test_unavailable_classifier_holds():
    classifier = Mock()
    classifier.classify.side_effect = ClassifierUnavailable
    assert ScreenRequest(classifier).run("Example").reason == "classifier_unavailable"


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ('{"classification":"clear"}', Classification.CLEAR),
        ('{"classification":"other"}', None),
        ('{"classification":"clear","extra":true}', None),
        ("invalid response", None),
    ],
)
def test_loopback_adapter_parses_only_valid_results(content, expected, monkeypatch):
    connection = Mock()
    response = connection.getresponse.return_value
    response.status = 200
    response.read.return_value = json.dumps(
        {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}
    ).encode()
    connector = Mock(return_value=connection)
    monkeypatch.setattr(classifiers, "HTTPConnection", connector)
    adapter = LocalVllmClassifier(8108)
    if expected is None:
        with pytest.raises(ClassifierUnavailable):
            adapter.classify("Example")
    else:
        assert adapter.classify("Example") is expected
    connector.assert_called_once_with("127.0.0.1", 8108, timeout=8)
    connection.close.assert_called_once()


def test_http_validation_and_response_never_echo_input(monkeypatch):
    monkeypatch.setenv("TRIAGE_BACKEND", "fixture")
    client = TestClient(create_app(create_screen()))
    valid = client.post(
        "/triage", json={"text": "Please contact me at alex@example.test."}
    )
    assert valid.json() == {"route": "hold", "reason": "sensitive"}
    assert valid.headers["cache-control"] == "no-store"
    invalid = client.post("/triage", json={"text": "private-test-marker" * 800})
    assert invalid.status_code == 422
    assert invalid.json() == {"route": "hold", "reason": "invalid_input"}
