import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.recommendation.strategy_map import EMOTION_CLASSES, INTENTS

client = TestClient(app)


@pytest.mark.parametrize("emotion", EMOTION_CLASSES)
@pytest.mark.parametrize("intent", INTENTS)
def test_recommendation_valid_combinations(emotion, intent):
    response = client.post("/recommendation", json={"emotion": emotion, "intent": intent})
    assert response.status_code == 200

    body = response.json()
    assert body["descriptor"]["emotion"] == emotion
    assert body["descriptor"]["intent"] == intent
    assert len(body["descriptor"]["tags"]) > 0
    assert body["track"]["url"].startswith("https://open.spotify.com/")
    assert len(body["track"]["title"]) > 0
    assert len(body["track"]["artist"]) > 0


def test_recommendation_accepts_optional_confidence():
    response = client.post("/recommendation", json={"emotion": "happy", "intent": "cheer-me-up", "confidence": 0.82})
    assert response.status_code == 200


def test_recommendation_rejects_confidence_out_of_range():
    response = client.post("/recommendation", json={"emotion": "happy", "intent": "cheer-me-up", "confidence": 1.5})
    assert response.status_code == 422
    body = response.json()
    assert "error" in body
    assert body["error"]["code"] == "validation_error"


def test_recommendation_rejects_invalid_emotion():
    response = client.post("/recommendation", json={"emotion": "excited", "intent": "cheer-me-up"})
    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "validation_error"
    assert "emotion" in body["error"]["message"]


def test_recommendation_rejects_invalid_intent():
    response = client.post("/recommendation", json={"emotion": "happy", "intent": "do-a-backflip"})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_recommendation_rejects_missing_field():
    response = client.post("/recommendation", json={"emotion": "happy"})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_recommendation_cors_allows_local_frontend():
    response = client.post(
        "/recommendation",
        json={"emotion": "neutral", "intent": "sit-with-it"},
        headers={"Origin": "http://localhost:3000"},
    )
    assert response.headers.get("access-control-allow-origin") == "http://localhost:3000"


def test_health_still_works():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
