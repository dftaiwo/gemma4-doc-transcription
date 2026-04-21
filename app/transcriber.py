import io
import json
import os
import time

import google.generativeai as genai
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
    """Extract the last complete JSON object from text, handling model reasoning preamble."""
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
    genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
    model = genai.GenerativeModel("gemma-4-31b-it")

    fmt = Image.open(io.BytesIO(image_bytes)).format
    mime_type = _FORMAT_TO_MIME.get(fmt, "image/jpeg")
    image_part = {"mime_type": mime_type, "data": image_bytes}

    start = time.time()
    response = model.generate_content([_PROMPT, image_part])
    elapsed_ms = int((time.time() - start) * 1000)

    data = _extract_json(response.text)
    return TranscriptionResult(
        transcription=data["transcription"],
        document_type=data["document_type"],
        confidence=data["confidence"],
        processing_time_ms=elapsed_ms,
    )
