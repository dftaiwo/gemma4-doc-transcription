import json
from unittest.mock import patch
from fastapi.testclient import TestClient
from app.main import app
from app.schemas import TranscriptionResult

client = TestClient(app)

_MOCK_RESULT = TranscriptionResult(
    transcription="Sample text",
    document_type="printed",
    confidence="high",
    processing_time_ms=120,
)


def test_health_returns_ok():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_transcribe_returns_result():
    with patch("app.main.transcribe_image", return_value=_MOCK_RESULT):
        with open("samples/printed_invoice.jpg", "rb") as f:
            response = client.post(
                "/transcribe",
                files={"file": ("invoice.jpg", f, "image/jpeg")},
            )

    assert response.status_code == 200
    data = response.json()
    assert data["transcription"] == "Sample text"
    assert data["document_type"] == "printed"
    assert data["confidence"] == "high"
    assert "processing_time_ms" in data


def test_transcribe_rejects_non_image():
    response = client.post(
        "/transcribe",
        files={"file": ("doc.pdf", b"not-an-image", "application/pdf")},
    )
    assert response.status_code == 400
    assert "image" in response.json()["detail"].lower()


def test_root_serves_html():
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
