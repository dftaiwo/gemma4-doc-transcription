import io
import json
import os
import time

from google import genai
from google.genai import types
from PIL import Image

from .schemas import TranscriptionResult

_PROMPT = """You are a document transcription assistant.
Transcribe all text in this image exactly as it appears.
Return a JSON object with:
- "transcription": the full text
- "document_type": one of ["printed", "handwritten", "mixed"]
- "confidence": "high", "medium", or "low"

Return only valid JSON with no markdown code blocks."""

_FORMAT_TO_MIME = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
    "GIF": "image/gif",
}


def _extract_json(text: str) -> dict:
    last_brace = text.rfind("}")
    if last_brace == -1:
        raise ValueError(f"No JSON found in model response: {text[:200]}")
    count = 0
    for i in range(last_brace, -1, -1):
        if text[i] == "}":
            count += 1
        elif text[i] == "{":
            count -= 1
            if count == 0:
                return json.loads(text[i : last_brace + 1])
    raise ValueError(f"No valid JSON object found in model response: {text[:200]}")


def transcribe_image(image_bytes: bytes) -> TranscriptionResult:
    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])

    fmt = Image.open(io.BytesIO(image_bytes)).format
    mime_type = _FORMAT_TO_MIME.get(fmt, "image/jpeg")
    image_part = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)

    start = time.time()
    response = client.models.generate_content(
        model="gemma-4-31b-it",
        contents=[_PROMPT, image_part],
    )
    elapsed_ms = int((time.time() - start) * 1000)

    data = _extract_json(response.text)
    return TranscriptionResult(
        transcription=data["transcription"],
        document_type=data["document_type"],
        confidence=data["confidence"],
        processing_time_ms=elapsed_ms,
    )
