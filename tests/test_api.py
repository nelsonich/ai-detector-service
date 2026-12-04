import pytest
from fastapi.testclient import TestClient
from samples import AI_JS, HUMAN_JS

from detector.api import MAX_CODE_CHARS, app


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)
    with TestClient(app) as test_client:
        yield test_client


def test_health_names_the_model(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and "javascript" in body["languages"]
    assert set(body["thresholds"]) == set(body["languages"])


def test_analyze_returns_a_verdict(client):
    response = client.post("/v1/analyze", json={
        "language": "JavaScript", "code": AI_JS, "task_id": "lesson:1",
        "task_text": "Sum the even numbers"})
    body = response.json()
    assert response.status_code == 200 and body["supported"]
    assert 0 <= body["probability"] <= 1
    assert body["flagged"] == (body["probability"] >= body["threshold"])
    assert len(body["reasons"]) <= 3


def test_markup_and_short_code_get_no_verdict(client):
    html = client.post("/v1/analyze", json={"language": "html", "code": "<p>text</p>" * 10})
    assert html.json()["supported"] is False and html.json()["probability"] is None
    short = client.post("/v1/analyze", json={"language": "javascript", "code": "let a = 1"})
    assert short.json()["unsupported_reason"] == "too_short"


def test_invalid_requests_are_rejected(client):
    assert client.post("/v1/analyze", json={"language": "javascript"}).status_code == 422
    assert client.post("/v1/analyze", json={"language": "javascript", "code": HUMAN_JS,
                                            "references": [AI_JS]}).status_code == 422
    too_long = "x" * (MAX_CODE_CHARS + 1)
    assert client.post("/v1/analyze", json={"language": "javascript",
                                            "code": too_long}).status_code == 422


def test_api_key_is_required_when_configured(client, monkeypatch):
    monkeypatch.setenv("API_KEY", "secret")
    request = {"language": "javascript", "code": HUMAN_JS}
    assert client.post("/v1/analyze", json=request).status_code == 401
    assert client.post("/v1/analyze", json=request,
                       headers={"X-API-Key": "secret"}).status_code == 200


def test_demo_page_is_served(client):
    assert "AI code detector" in client.get("/").text
