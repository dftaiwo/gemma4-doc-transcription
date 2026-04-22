import io
import json
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from app.transcriber import transcribe_image, _extract_json


def _make_jpeg_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (10, 10), color="white").save(buf, format="JPEG")
    return buf.getvalue()


def _make_mock_client(response_text: str):
    mock_response = MagicMock()
    mock_response.text = response_text
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = mock_response
    return mock_client


def test_transcribe_image_returns_transcription_result():
    payload = json.dumps({
        "transcription": "Invoice #1234\nDate: 2026-01-01\nTotal: $99.00",
        "document_type": "printed",
        "confidence": "high",
    })
    mock_client = _make_mock_client(payload)

    with patch("app.transcriber.genai.Client", return_value=mock_client):
        with patch.dict("os.environ", {"GOOGLE_API_KEY": "test-key"}):
            result = transcribe_image(_make_jpeg_bytes())

    assert result.transcription == "Invoice #1234\nDate: 2026-01-01\nTotal: $99.00"
    assert result.document_type == "printed"
    assert result.confidence == "high"
    assert isinstance(result.processing_time_ms, int)
    assert result.processing_time_ms >= 0


def test_transcribe_image_handles_handwritten():
    payload = json.dumps({
        "transcription": "Dear John, hope you are well.",
        "document_type": "handwritten",
        "confidence": "medium",
    })
    mock_client = _make_mock_client(payload)

    with patch("app.transcriber.genai.Client", return_value=mock_client):
        with patch.dict("os.environ", {"GOOGLE_API_KEY": "test-key"}):
            result = transcribe_image(_make_jpeg_bytes())

    assert result.document_type == "handwritten"
    assert result.confidence == "medium"


def test_transcribe_image_passes_image_to_model():
    payload = json.dumps({
        "transcription": "text",
        "document_type": "printed",
        "confidence": "high",
    })
    mock_client = _make_mock_client(payload)

    with patch("app.transcriber.genai.Client", return_value=mock_client) as mock_cls:
        with patch.dict("os.environ", {"GOOGLE_API_KEY": "test-key"}):
            transcribe_image(_make_jpeg_bytes())

    mock_cls.assert_called_once_with(api_key="test-key")
    mock_client.models.generate_content.assert_called_once()
    call_kwargs = mock_client.models.generate_content.call_args
    assert call_kwargs.kwargs["model"] == "gemma-4-31b-it"


def test_extract_json_handles_reasoning_preamble():
    text = 'Some reasoning text\n{"transcription": "hello", "document_type": "printed", "confidence": "high"}'
    result = _extract_json(text)
    assert result["transcription"] == "hello"


def test_extract_json_uses_last_json_block():
    text = '{"wrong": true}\nMore text\n{"transcription": "correct", "document_type": "printed", "confidence": "high"}'
    result = _extract_json(text)
    assert result["transcription"] == "correct"
