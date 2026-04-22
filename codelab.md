# Build a Document Image Transcription Service with Gemma 4

> **GitHub repo:** [gemma4-doc-transcription](https://github.com/dftaiwo/gemma4-doc-transcription)  
> **Try it in Colab:** [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dftaiwo/gemma4-doc-transcription/blob/main/notebook/gemma4_doc_transcription.ipynb)

---

## Introduction

[Gemma 4](https://ai.google.dev/gemma) is Google's latest family of open-weight language models, and it represents a significant step forward for developers who want to build with state-of-the-art AI without relying on closed, proprietary APIs. Unlike earlier Gemma releases that handled text alone, Gemma 4 is **multimodal** — it understands both text and images in the same request. You can hand it a photo of a document alongside a text instruction, and it will read the image, understand its content, and reply with structured information. That multimodal capability is what this tutorial is all about.

Document transcription is one of the most immediately practical applications of multimodal AI. Every organization generates paper documents — invoices, receipts, purchase orders, handwritten meeting notes, patient intake forms, signed contracts. Today, turning those images into machine-readable text typically means custom OCR pipelines, expensive third-party APIs, or manual data entry. With Gemma 4 you can replace all of that with a simple prompt: tell the model what you want, pass it the image, and parse the JSON it returns. The model handles printed text, cursive handwriting, mixed-layout forms, and varying image quality without any domain-specific fine-tuning.

In this tutorial you will build a complete document transcription service from first principles. You will start with an interactive Colab notebook to understand how the Gemma 4 API works, then graduate to a production-ready FastAPI backend with a drag-and-drop web UI, unit tests, and Docker packaging. By the end you will have a running service you can deploy anywhere in a single command.

---

## Why Gemma 4? When to Use It and When Not To

Before writing a line of code it is worth being honest about where Gemma 4 fits — and where it does not.

### What makes Gemma 4 different

Gemma 4 is an **open-weight multimodal model**. Both of those words matter.

**Open-weight** means the model weights are publicly available. You are not calling a black-box API owned by a single vendor — you can run Gemma 4 yourself on your own infrastructure, inspect its behaviour, and switch providers without rewriting your application. For document processing this matters because documents often contain sensitive data: financial records, patient information, legal agreements. With an open-weight model you can keep that data entirely within your network perimeter.

**Multimodal** means the model understands images and text together in a single forward pass. Earlier approaches to document digitisation required a pipeline: an OCR engine to extract text, then an NLP model to parse that text into structure. Gemma 4 collapses the pipeline to a single step — it reads the image directly and returns structured output in one call. There is no OCR preprocessing, no intermediate text format to maintain, and no error propagation between pipeline stages.

### Gemma 4 vs smaller Gemma models

The Gemma family includes models ranging from 1B to 31B parameters. Why use the 31B model rather than, say, `gemma-3-4b-it`?

| Capability | Gemma 3 4B | Gemma 3 27B | Gemma 4 31B |
|------------|-----------|-------------|-------------|
| Multimodal (image input) | ✅ | ✅ | ✅ |
| Context window | 128k tokens | 128k tokens | 262k tokens |
| Instruction following (JSON schema) | Good | Very good | Excellent |
| Handwriting recognition | Inconsistent | Good | Very good |
| Complex / dense layouts | Struggles | Good | Very good |
| Free AI Studio tier | ✅ | ✅ | ✅ |

For simple printed documents with clean typography, a smaller model like `gemma-3-4b-it` often works fine and is significantly faster. The 31B model earns its size on harder cases: degraded scans, handwritten cursive, multi-column layouts, mixed-language documents, and prompts that require precise JSON schema adherence. If your use case is high-volume and low-complexity (think: digitising machine-printed receipts with consistent formatting), start with a smaller model and only step up if accuracy is insufficient.

### The elephant in the room: 31B parameters is too big for most laptops

Let's be direct. `gemma-4-31b-it` requires roughly **20 GB of VRAM in float16** — which rules out most consumer GPUs. Even with aggressive 4-bit quantisation you still need around 12 GB, and inference is slow enough to make interactive use frustrating.

| Runtime environment | Gemma 4 31B | Gemma 3 12B | Gemma 3 4B |
|--------------------|------------|-------------|------------|
| M2 MacBook Pro 16 GB unified memory | ❌ Too slow | ⚠️ Marginal | ✅ Comfortable |
| RTX 3090 (24 GB VRAM) | ⚠️ Tight fit | ✅ Good | ✅ Fast |
| RTX 3060 (12 GB VRAM) | ❌ Out of memory | ⚠️ Quantised only | ✅ Good |
| Cloud T4 GPU (16 GB) | ❌ OOM | ✅ Good | ✅ Fast |
| Google AI Studio API | ✅ Google hosts it | ✅ Google hosts it | ✅ Google hosts it |

**This is exactly why the tutorial uses the AI Studio API.** When Google hosts the model, your hardware requirements drop to zero — a Raspberry Pi with a stable internet connection can drive a 31B parameter model through the API. The free tier is generous enough to prototype, validate accuracy, and build an entire production service before you spend a penny.

If you need **fully local inference** (air-gapped environment, strict data residency, or offline use):

- `gemma-3-4b-it` via [Ollama](https://ollama.com) runs comfortably on any Mac with 8 GB+ unified memory or a GPU with 6 GB+ VRAM
- `gemma-3-12b-it` via Ollama fits a 16 GB Mac or a mid-range GPU with 12–16 GB VRAM
- For production local deployment, look at [llama.cpp](https://github.com/ggerganov/llama.cpp) with GGUF quantisation — it makes even the 27B models tractable on commodity hardware

The code in this tutorial is model-agnostic at the API level. Swapping to Ollama locally is a one-line change:

```python
# Ollama local inference (no API key needed)
import ollama
response = ollama.chat(
    model="gemma3:4b",
    messages=[{"role": "user", "content": [
        {"type": "text",    "text": PROMPT},
        {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64_image}"}},
    ]}]
)
```

Start with the API for accuracy validation, then drop down to a smaller local model when you know what accuracy floor your use case can accept.

### Gemma 4 vs proprietary vision APIs

| Factor | Gemma 4 (AI Studio) | GPT-4o | Claude 3.5 Sonnet | Google Cloud Vision OCR |
|--------|-------------------|--------|------------------|------------------------|
| Open weights | ✅ | ❌ | ❌ | ❌ |
| Free tier | ✅ generous | Limited | Limited | 1000 units/month |
| Data stays on-prem | ✅ (self-hosted) | ❌ | ❌ | ❌ |
| Semantic understanding | ✅ | ✅ | ✅ | ❌ (text only) |
| Structured JSON output | ✅ | ✅ | ✅ | Requires post-processing |
| Handwriting | Very good | Excellent | Excellent | Limited |
| Cost at scale | Predictable | Per-token | Per-token | Per-page |

**When Gemma 4 wins:** You need data sovereignty, vendor independence, or a generous free tier for prototyping. You want a single model that handles both transcription and semantic extraction without a separate NLP step. You are already on Google Cloud and want a seamless path to Vertex AI for production.

**When proprietary APIs win:** You need maximum accuracy on the most challenging documents (handwriting recognition at GPT-4o quality is still slightly ahead in edge cases). You have a small volume of high-stakes documents where per-call cost is irrelevant compared to accuracy. You need guaranteed SLAs and 24/7 support contracts.

**When Cloud Vision OCR wins:** You need raw character extraction at very high volume with no semantic understanding — think digitising a library archive where you just want text, not structure. Cloud Vision OCR is faster and cheaper for pure OCR at scale, but it cannot tell you that an invoice is overdue or that a form field was left blank.

### When to use this exact approach

This tutorial's pattern — Gemma 4 + a structured JSON prompt — is the right choice when:

- **The document schema varies.** If you have fifty different form layouts and do not want to maintain fifty OCR templates, a single prompt handles all of them.
- **Handwriting is involved.** Classical OCR degrades significantly on handwritten text. Gemma 4 handles it natively.
- **You need semantics, not just text.** You want to know whether a date is in the past, whether a total matches the line items, or what type of document you are looking at — not just what characters appear.
- **Data privacy matters.** Running Gemma 4 locally or on your own Vertex AI endpoint means document data never leaves your infrastructure.
- **You are prototyping.** The free AI Studio tier means you can validate the entire approach before spending anything.

If your documents are always machine-printed, always follow a fixed template, and you need sub-second response times at high volume, a dedicated OCR service will outperform this approach on cost and speed. Use the right tool for the job — and now you know what that job looks like.

---

## Prerequisites

Before we start, you will need:

- **Python 3.10+** installed locally
- **Docker & Docker Compose** (for the final deployment step)
- A **Google AI Studio API key** — [get one for free at aistudio.google.com](https://aistudio.google.com/). No credit card required; the free tier is sufficient for everything in this tutorial.

---

## Part 1 — Understanding Gemma 4: The Notebook Walkthrough

The fastest way to understand what Gemma 4 can do is to run the Colab notebook. It requires zero local setup — just a browser and a Google account.

**[Open the notebook in Google Colab](https://colab.research.google.com/github/dftaiwo/gemma4-doc-transcription/blob/main/notebook/gemma4_doc_transcription.ipynb)**

Here is what each section teaches you, and why each design decision was made.

### Installing dependencies

The notebook's first cell installs everything needed with a single pip command:

```python
!pip install -q google-genai Pillow requests
```

Only three packages are required. `google-genai` is the official Python SDK that handles authentication, request serialization, and response parsing for all of Google's generative models including Gemma 4. `Pillow` (imported as `PIL`) gives us image loading and format detection. `requests` is used only for fetching sample images from the GitHub repo so the notebook works without any local files. That is the complete dependency surface.

### Configuring the API key securely

Hardcoding an API key into a notebook is a security risk — one accidental share and your key is compromised. The notebook uses Colab's built-in Secrets manager instead:

```python
from google import genai
try:
    from google.colab import userdata
    api_key = userdata.get('GOOGLE_API_KEY')
except ImportError:
    import os
    api_key = os.environ['GOOGLE_API_KEY']

client = genai.Client(api_key=api_key)
print("Gemma 4 ready!")
```

In Colab, click the key icon in the left sidebar, add a secret named `GOOGLE_API_KEY`, and paste your key. The `try/except ImportError` block makes the same notebook work in a local Jupyter environment too — it falls back to reading from an environment variable. `genai.Client(api_key=...)` creates an authenticated client using the new `google-genai` SDK — note the import is `from google import genai`, not `import google.generativeai as genai`. The model name is passed per-request rather than at client construction time.

### Loading and displaying an image

```python
import requests
from PIL import Image
from io import BytesIO
from IPython.display import display

REPO_RAW = "https://raw.githubusercontent.com/dftaiwo/gemma4-doc-transcription/main/samples"

response = requests.get(f"{REPO_RAW}/printed_invoice.jpg")
response.raise_for_status()
image = Image.open(BytesIO(response.content))

print(f"Image size: {image.size}, mode: {image.mode}")
display(image)
```

One thing that surprises many developers new to the `google-genai` SDK is that you do **not** need to manually base64-encode images before sending them. You can pass a PIL `Image` object directly into `generate_content`, and the SDK handles serialization for you. The notebook fetches images from GitHub raw URLs so everything runs in Colab without uploading any local files.

### Sending an image to Gemma 4

The core API call is elegantly simple:

```python
PROMPT = """You are a document transcription assistant.
Transcribe all text in this image exactly as it appears.
Return a JSON object with:
- "transcription": the full text
- "document_type": one of ["printed", "handwritten", "mixed"]
- "confidence": "high", "medium", or "low"

Return only valid JSON with no markdown code blocks."""

response = client.models.generate_content(
    model="gemma-4-31b-it",
    contents=[PROMPT, image],
)
print(response.text)
```

`client.models.generate_content` accepts a `contents` list — your multimodal prompt: a text instruction followed by a PIL Image. Gemma 4 processes them together — it reads the text instruction and looks at the image simultaneously when generating its response.

The prompt design here is deliberate. By asking for JSON output with a fixed schema, we get a response that is always machine-parseable. The `document_type` field tells us whether the document is printed, handwritten, or a mix of both. The `confidence` field gives us a signal-to-noise ratio that downstream logic can use to decide whether to flag a transcription for human review. The final instruction — "Return only valid JSON with no markdown code blocks" — prevents the model from wrapping its output in a ```json ... ``` fence, which would break `json.loads`.

### Parsing the structured response

One practical detail to know about Gemma 4: even when instructed to return only JSON, it sometimes prefixes the output with a brief reasoning trace — bullet points where it works through the task before producing the final answer. That reasoning is useful for understanding the model's behaviour, but it means a plain `json.loads(response.text)` can fail if the response starts with non-JSON text.

The fix is to extract the **last** complete JSON object from the response, which is always the model's final answer:

```python
import json

def extract_json(text):
    """Extract the last complete JSON object from the model's response."""
    last_brace = text.rfind("}")
    if last_brace == -1:
        raise ValueError("No JSON found in response")
    count = 0
    for i in range(last_brace, -1, -1):
        if text[i] == "}":
            count += 1
        elif text[i] == "{":
            count -= 1
            if count == 0:
                return json.loads(text[i : last_brace + 1])
    raise ValueError("No valid JSON found")

result = extract_json(response.text)

print("=== Transcription Result ===")
print(f"Document type : {result['document_type']}")
print(f"Confidence    : {result['confidence']}")
print()
print("Transcribed text:")
print("-" * 40)
print(result['transcription'])
```

Walking backwards from the last `}` to find its matching `{` gives us the final JSON block regardless of how much reasoning text precedes it. This `extract_json` pattern is the production-safe way to parse structured output from Gemma 4.

### Comparing printed vs handwritten documents

The notebook's final cell runs both sample images through the model and plots them side by side using matplotlib:

```python
def transcribe(url):
    img_bytes = requests.get(url).content
    img = Image.open(BytesIO(img_bytes))
    resp = model.generate_content([PROMPT, img])
    data = extract_json(resp.text)
    return img, data

img_printed, result_printed = transcribe(f"{REPO_RAW}/printed_invoice.jpg")
img_handwritten, result_handwritten = transcribe(f"{REPO_RAW}/handwritten_note.jpg")
```

You will typically see `"high"` confidence on clean printed documents and `"medium"` on handwritten notes — which matches intuition. Handwriting varies enormously across individuals, so the model is appropriately more cautious. The `document_type` field accurately reflects what it sees: `"printed"` for the invoice, `"handwritten"` for the note.

---

## Part 2 — Building the API

Now that we understand how Gemma 4 works, let us wrap it in a production-ready service.

### Project structure

```
gemma4-doc-transcription/
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI routes and static file serving
│   ├── transcriber.py   # Gemma 4 integration — the only file that calls the model
│   ├── schemas.py       # Pydantic request/response models
│   └── static/
│       └── index.html   # Drag-and-drop web UI (single file, no build step)
├── notebook/
│   └── gemma4_doc_transcription.ipynb  # Colab-ready walkthrough
├── samples/
│   ├── printed_invoice.jpg
│   └── handwritten_note.jpg
├── tests/
│   ├── __init__.py
│   ├── test_transcriber.py
│   └── test_api.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

The key architectural decision is **isolation**: `transcriber.py` is the only file that ever calls the Gemma 4 API. Every other module — the FastAPI routes, the tests — imports from `transcriber.py` rather than touching `google.generativeai` directly. This makes the AI layer easy to swap (for example, switching to Vertex AI) without touching the rest of the codebase.

### The Pydantic schema

Before looking at the transcriber, it helps to see the response schema it returns:

```python
# app/schemas.py
from pydantic import BaseModel


class TranscriptionResult(BaseModel):
    transcription: str
    document_type: str   # "printed" | "handwritten" | "mixed"
    confidence: str      # "high" | "medium" | "low"
    processing_time_ms: int
```

`TranscriptionResult` is a Pydantic model, which means FastAPI will automatically validate it, serialize it to JSON, and include it in the auto-generated OpenAPI docs. The `processing_time_ms` field is included for observability — it makes it easy to spot slow requests in logs or dashboards.

### The transcriber module

```python
# app/transcriber.py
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
```

A few things are worth noting here compared to the notebook version.

**Model reasoning preamble.** As described in Part 1, Gemma 4 sometimes outputs a reasoning trace before the final JSON. The private `_extract_json` helper walks backwards from the last `}` to extract only the model's final answer. Using a private function (prefixed with `_`) keeps this implementation detail out of the public API while still making it testable.

**MIME type detection.** In the API context we receive raw image bytes from an HTTP upload, not a PIL Image object. Rather than passing a PIL Image to `generate_content`, we pass an `image_part` dict with explicit `mime_type` and `data` fields. Pillow detects the actual format from the bytes (`Image.open(...).format` returns `"JPEG"`, `"PNG"`, etc.), which we map to the correct MIME string. This handles JPEG, PNG, WebP, and GIF uploads correctly — a hardcoded `"image/jpeg"` would mislead the model for other formats.

**Single-responsibility.** The function does exactly one thing: accept bytes, call Gemma 4, return a `TranscriptionResult`. It does not know about HTTP, routing, or file uploads. That separation makes it straightforward to test with mocks (no real API calls needed in the test suite) and easy to reuse in other contexts like a batch processing script.

**Timing.** Wrapping the `generate_content` call with `time.time()` before and after gives us accurate API latency in milliseconds. This number ends up in every response, making it trivial to monitor from logs.

### FastAPI routes

```python
# app/main.py
from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path

load_dotenv()

from .transcriber import transcribe_image
from .schemas import TranscriptionResult

app = FastAPI(title="Gemma 4 Document Transcription")

_STATIC = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(_STATIC)), name="static")

_ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp", "image/gif"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/")
def root():
    return FileResponse(str(_STATIC / "index.html"))


@app.post("/transcribe", response_model=TranscriptionResult)
async def transcribe(file: UploadFile = File(...)):
    if file.content_type not in _ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=400, detail="File must be an image (JPEG, PNG, WebP, GIF)")
    image_bytes = await file.read()
    return transcribe_image(image_bytes)
```

The app exposes three endpoints:

- **`GET /health`** — a simple liveness probe. Load balancers and container orchestrators use this to verify the service is up. It never touches the AI model, so it is always fast.
- **`GET /`** — serves `index.html` directly via `FileResponse`. This is how the web UI is delivered with no separate web server.
- **`POST /transcribe`** — the main endpoint. It accepts a multipart file upload, validates the content type against an allowlist (rejecting PDFs, text files, and other non-image uploads with a `400`), reads the bytes, and delegates to `transcribe_image`.

The `response_model=TranscriptionResult` annotation on `/transcribe` does double duty: FastAPI validates the returned object against the schema and automatically documents the response shape in the OpenAPI UI at `/docs`.

### Testing the API

With the service running (`uvicorn app.main:app --reload`), you can test it from the command line:

```bash
curl -X POST http://localhost:8000/transcribe \
  -F "file=@samples/printed_invoice.jpg"
```

You should see a response like:

```json
{
  "transcription": "Invoice #1234\nDate: 2026-01-01\nTotal: $99.00\nBill to: Acme Corp",
  "document_type": "printed",
  "confidence": "high",
  "processing_time_ms": 1842
}
```

The test suite covers the transcriber and API routes with mocked model calls, so you can verify the logic without spending API quota:

```bash
pytest tests/ -v
```

The tests mock `genai.Client` with `unittest.mock.patch`, meaning they run instantly and require no API key. The test for `test_transcribe_image_passes_image_to_model` explicitly asserts the client is initialised with the right key and that `generate_content` is called with `model="gemma-4-31b-it"` — a regression guard against accidentally pointing at the wrong model. Two additional tests verify `_extract_json` handles a reasoning preamble and correctly selects the last JSON block when multiple objects appear in the response.

---

## Part 3 — The Web UI

The entire web UI lives in a single file: `app/static/index.html`. There is no build step, no JavaScript framework, no bundler. FastAPI serves it directly via the `/` route. For a tutorial project this is ideal — readers can understand the complete UI by reading one file.

The UX flow has four stages:

1. **Drop or browse** — the drop zone accepts dragged images or a file picker click. The `dragover` / `drop` / `change` event handlers feed into a single `handleFile` function.
2. **Preview** — once a file is selected, a `FileReader` reads it as a data URL and shows a preview image below the drop zone. The "Transcribe Document" button appears.
3. **Transcribe** — clicking the button POSTs the file to `/transcribe` via `FormData` and `fetch`. The button is disabled and a spinner appears while the request is in-flight.
4. **Result** — on success, the transcription text is shown in a monospace block along with two color-coded badges: one for `document_type` (blue for printed, red for handwritten, green for mixed) and one for `confidence` level (green for high, amber for medium, red for low). A "Copy to clipboard" button rounds out the result card.

Error states are handled gracefully: a `400` from the API (non-image upload) surfaces as a red error message without crashing the page, and the button re-enables for a retry.

---

## Running with Docker

Clone the repo and you are one command away from a running service:

```bash
git clone https://github.com/dftaiwo/gemma4-doc-transcription.git
cd gemma4-doc-transcription

cp .env.example .env
# Open .env and add your GOOGLE_API_KEY

docker compose up
```

Open `http://localhost:8000` in your browser.

The `docker-compose.yml` passes environment variables from `.env` into the container via `env_file`:

```yaml
services:
  api:
    build: .
    ports:
      - "8000:8000"
    env_file:
      - .env
```

The `Dockerfile` itself contains no secrets:

```dockerfile
FROM python:3.11-slim

WORKDIR /service

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY samples/ ./samples/

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

This separation is an important security practice. When you bake a secret into a Docker image, it becomes part of every layer of that image — visible to anyone who can pull or inspect the image, including via `docker history`. Keeping the API key in `.env` (which is in `.gitignore` and never pushed to the registry) means your image is safe to share, push to Docker Hub, or deploy to any cloud environment that injects secrets through environment variables at runtime.

---

## Self-Hosting Gemma 4

The API approach in this tutorial is the fastest way to get started, but there are good reasons to host the model yourself: data sovereignty, offline operation, no rate limits, or simply not wanting to depend on an external service. Here are the three realistic paths.

---

### Option 1 — Ollama (smaller Gemma models, local machine)

[Ollama](https://ollama.com) is the easiest way to run open-weight models locally. It handles model download, quantisation, and an OpenAI-compatible HTTP interface. The catch: Gemma 4 31B is too large for most laptops (see the hardware table earlier). You will use a smaller Gemma 3 model instead.

**Install Ollama and pull a model:**

```bash
# macOS
brew install ollama

# Pull Gemma 3 4B (fits in 8 GB unified memory)
ollama pull gemma3:4b

# Or Gemma 3 12B (needs 16 GB+)
ollama pull gemma3:12b
```

**Update `app/transcriber.py` to use Ollama:**

```python
import base64
import io
import json
import time

import ollama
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
    "JPEG": "image/jpeg", "PNG": "image/png",
    "WEBP": "image/webp", "GIF": "image/gif",
}

def _extract_json(text: str) -> dict:
    last_brace = text.rfind("}")
    if last_brace == -1:
        raise ValueError(f"No JSON found: {text[:200]}")
    count = 0
    for i in range(last_brace, -1, -1):
        if text[i] == "}":   count += 1
        elif text[i] == "{":
            count -= 1
            if count == 0:
                return json.loads(text[i : last_brace + 1])
    raise ValueError(f"No valid JSON found: {text[:200]}")

def transcribe_image(image_bytes: bytes) -> TranscriptionResult:
    fmt = Image.open(io.BytesIO(image_bytes)).format
    mime_type = _FORMAT_TO_MIME.get(fmt, "image/jpeg")
    b64 = base64.b64encode(image_bytes).decode()

    start = time.time()
    response = ollama.chat(
        model="gemma3:4b",   # change to gemma3:12b for better accuracy
        messages=[{
            "role": "user",
            "content": [
                {"type": "text",      "text": _PROMPT},
                {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}},
            ],
        }],
    )
    elapsed_ms = int((time.time() - start) * 1000)
    data = _extract_json(response["message"]["content"])
    return TranscriptionResult(
        transcription=data["transcription"],
        document_type=data["document_type"],
        confidence=data["confidence"],
        processing_time_ms=elapsed_ms,
    )
```

No API key. No internet connection required after the model pull. Every other file — `main.py`, the tests, the web UI — stays the same.

---

### Option 2 — Vertex AI Model Garden (managed, production-grade)

Vertex AI Model Garden lets you deploy Gemma 4 as a managed endpoint with enterprise SLAs, VPC isolation, and IAM-based access control. Google handles the infrastructure; you pay per token or per hour of GPU time.

**Deploy via the console:**

1. Open [console.cloud.google.com/vertex-ai/model-garden](https://console.cloud.google.com/vertex-ai/model-garden) and search for **Gemma 4**.
2. Click **Deploy** → choose a region → select a machine type (e.g. `g2-standard-48` with 4× L4 GPUs for the 31B model).
3. Note the **endpoint ID** after deployment completes (takes ~10 minutes).

**Update `app/transcriber.py`:**

```python
import io
import json
import os
import time

import vertexai
from vertexai.generative_models import GenerativeModel, Part, Image as VertexImage
from PIL import Image

from .schemas import TranscriptionResult

_PROMPT = """..."""  # same prompt as before

def transcribe_image(image_bytes: bytes) -> TranscriptionResult:
    vertexai.init(
        project=os.environ["GCP_PROJECT_ID"],
        location=os.environ.get("GCP_REGION", "us-central1"),
    )
    model = GenerativeModel("gemma-4-31b-it")   # or your custom endpoint ID

    image_part = Part.from_data(image_bytes, mime_type="image/jpeg")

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
```

**Add to `.env`:**

```
GCP_PROJECT_ID=your-gcp-project-id
GCP_REGION=us-central1
```

Authentication uses [Application Default Credentials](https://cloud.google.com/docs/authentication/application-default-credentials) — run `gcloud auth application-default login` locally, or attach a service account when deploying to Cloud Run or GKE.

**Install the Vertex SDK:**

```bash
pip install google-cloud-aiplatform
```

This path gives you the full 31B model with no local GPU requirements and production-level reliability.

---

### Option 3 — Cloud VM with vLLM (full control, raw GPU)

For maximum flexibility — custom quantisation, batching tuning, multi-GPU tensor parallelism — deploy vLLM on a GPU VM yourself. This is the right choice if you need to fine-tune inference performance or run at very high throughput.

**Provision a GPU VM (example: GCP):**

```bash
gcloud compute instances create gemma4-server \
  --machine-type=a2-highgpu-1g \
  --accelerator=type=nvidia-tesla-a100,count=1 \
  --image-family=pytorch-latest-gpu \
  --image-project=deeplearning-platform-release \
  --boot-disk-size=200GB \
  --metadata="install-nvidia-driver=True"
```

**SSH in and start vLLM:**

```bash
pip install vllm huggingface_hub
huggingface-cli login  # paste your HF token (Gemma requires accepting terms)

python -m vllm.entrypoints.openai.api_server \
  --model google/gemma-4-31b-it \
  --dtype bfloat16 \
  --tensor-parallel-size 1 \
  --port 8080
```

vLLM exposes an **OpenAI-compatible API**. Point your service at it with one environment variable change — no code changes needed:

```python
# app/transcriber.py — OpenAI-compatible client against vLLM
import os
from openai import OpenAI

client = OpenAI(
    base_url=os.environ["VLLM_BASE_URL"],   # e.g. http://10.0.0.5:8080/v1
    api_key="unused",                        # vLLM doesn't require a key by default
)

response = client.chat.completions.create(
    model="google/gemma-4-31b-it",
    messages=[{"role": "user", "content": [
        {"type": "text",      "text": _PROMPT},
        {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}},
    ]}],
)
data = _extract_json(response.choices[0].message.content)
```

| Path | Hardware needed | Cost | Best for |
|------|----------------|------|----------|
| Ollama (Gemma 3 4B) | 8 GB unified memory | Free | Local dev, air-gapped |
| Ollama (Gemma 3 12B) | 16 GB unified memory | Free | Better accuracy, still local |
| Vertex AI Model Garden | None (managed) | ~$3–8/hr GPU time | Production, enterprise |
| Cloud VM + vLLM | A100/H100 GPU VM | ~$2–5/hr | High throughput, fine control |
| Google AI Studio API | None | Free tier, then per-token | Prototyping, low volume |

---

## What's Next

**Swap to Vertex AI.** Google AI Studio is the easiest starting point, but production workloads belong on Vertex AI for enterprise SLAs, VPC isolation, and audit logging. The `google-genai` SDK supports both: pass `vertexai=True` to `genai.Client(vertexai=True, project=..., location=...)` and the same `client.models.generate_content` call routes to Vertex AI instead of AI Studio. Everything else — the prompt, the JSON parsing, the FastAPI routes — stays exactly the same.

**Add a batch processing endpoint.** The current `/transcribe` endpoint handles one image per request. A `/transcribe/batch` endpoint that accepts a ZIP archive or a list of image URLs would let clients submit entire invoice folders in a single call. Python's `asyncio.gather` makes it straightforward to fan out multiple `transcribe_image` calls concurrently while respecting rate limits with a semaphore.

**Deploy to Cloud Run.** Cloud Run is the natural next step after Docker Compose — it auto-scales to zero when idle (so you pay nothing for a demo service), handles TLS termination, and accepts your existing Docker image without modification. A single `gcloud run deploy` command pointing at your image in Artifact Registry is all it takes; inject `GOOGLE_API_KEY` as a Cloud Run secret.

**Add OCR post-processing.** For dense documents — tables of numbers, fine print, multi-column layouts — combining Gemma 4's semantic understanding with a classical OCR engine like Tesseract (`pytesseract`) can improve accuracy. Gemma 4 identifies document structure and handles ambiguous handwriting; Tesseract excels at precise character recognition in high-contrast printed text. Running both and merging results gives you the strengths of each approach.

---

## More Ideas Unlocked by Gemma 4

The same multimodal pattern — send an image, describe what you want, parse structured JSON — applies far beyond document transcription. Here are concrete extensions you can build on top of this codebase today.

---

### Receipt and expense parsing

Swap the prompt to extract structured expense data instead of raw text:

```python
PROMPT = """Extract expense information from this receipt image.
Return a JSON object with:
- "merchant": business name
- "date": date in YYYY-MM-DD format
- "total": total amount as a float
- "currency": ISO 4217 currency code (e.g. "USD", "GBP")
- "line_items": list of {"description": str, "amount": float}
- "tax": tax amount as a float or null if not shown"""
```

No model fine-tuning, no template library, no per-merchant format rules — one prompt handles supermarket receipts, restaurant bills, and taxi invoices equally well. The output drops straight into an expenses database or a Google Sheet via the Sheets API.

---

### Medical form digitisation

Patient intake forms, prescription slips, and lab request forms are among the hardest documents to digitise because they mix printed fields with handwritten fill-ins. Gemma 4 handles both in one pass:

```python
PROMPT = """This is a medical intake form. Extract all filled-in fields.
Return a JSON object where each key is the field label (exactly as printed)
and the value is the handwritten or typed entry. If a field is blank, set its value to null.
Include a top-level "form_type" field describing the kind of form."""
```

The result is a structured dict that maps directly to patient record fields — no separate printed-text OCR pass followed by a handwriting recogniser pass.

---

### Business card contact extraction

```python
PROMPT = """Extract contact information from this business card image.
Return a JSON object with:
- "name": full name
- "title": job title or null
- "company": company name or null
- "email": list of email addresses (empty list if none)
- "phone": list of phone numbers in E.164 format (empty list if none)
- "website": URL or null
- "address": full postal address as a single string or null
- "linkedin": LinkedIn URL or null"""
```

Feed this into a CRM import pipeline and you have a functional card-scanner app in under 50 lines of Python.

---

### Whiteboard and diagram capture

Meeting whiteboards, hand-drawn architecture diagrams, and flowcharts on paper contain structure that classical OCR completely ignores. Gemma 4 understands spatial relationships:

```python
PROMPT = """This image shows a whiteboard or diagram. Extract its content.
Return a JSON object with:
- "title": the main heading or topic if visible, else null
- "text_items": list of all text labels and annotations
- "relationships": list of {"from": str, "to": str, "label": str or null}
  describing arrows or lines connecting elements
- "summary": one paragraph describing what the diagram shows"""
```

The `relationships` array is enough to reconstruct the diagram programmatically, export it to a tool like Mermaid or draw.io, or feed it into a second LLM call to generate documentation.

---

### ID and certificate verification

Passports, driving licences, and certificates follow fixed layouts but vary across issuing authorities. Rather than maintaining per-document templates:

```python
PROMPT = """Extract information from this identity document or certificate.
Return a JSON object with:
- "document_type": what kind of document this is
- "issuing_authority": country or organisation that issued it
- "fields": dict of all visible fields and their values
- "expiry_date": expiry date in YYYY-MM-DD format or null
- "is_expired": boolean based on today's date"""
```

> **Important:** Always anonymise or discard extracted PII immediately after use. Do not log it, store it in plaintext, or send it to external services without explicit user consent and appropriate legal basis.

---

### Multilingual document handling

Gemma 4 understands dozens of languages without any configuration change. Add a `language` field to your prompt schema and it will identify and transcribe Arabic, Japanese, Hindi, and French documents using the same endpoint:

```python
PROMPT = """Transcribe all text from this document image.
Return a JSON object with:
- "transcription": the full text, preserving the original language
- "language": ISO 639-1 language code (e.g. "en", "fr", "ar", "ja")
- "document_type": "printed", "handwritten", or "mixed"
- "confidence": "high", "medium", or "low"
- "translated_summary": a one-paragraph English summary of the content"""
```

A single service now handles a global document inbox — no language detection pre-step, no separate translation call.

---

### Prompt chaining for structured extraction pipelines

For complex workflows, the output of one Gemma 4 call becomes the input context for the next. For example, transcription → validation → enrichment:

```python
# Step 1: transcribe
raw = transcribe_image(image_bytes)

# Step 2: validate and normalise
validation_prompt = f"""
Given this transcription of an invoice:
{raw.transcription}

Extract and validate the following. Return JSON:
- "invoice_number": string or null
- "vendor_name": string
- "amount_due": float
- "due_date": YYYY-MM-DD or null
- "currency": ISO 4217 code
- "is_overdue": boolean (compare due_date to today)
"""
result = model.generate_content(validation_prompt)
structured = extract_json(result.text)
```

Each step is a focused, testable prompt. The chain is as long as your use case demands.

---

## Real Challenges I Hit Building This

No tutorial is complete without the debugging war stories. Here are the four things that actually bit me during development — and what fixed each one.

### 1. The model ID did not exist

I started the project targeting `gemma-4-9b-it`. Seemed reasonable — 9B is a common mid-size checkpoint for the Gemma family. Every single API call returned a 404. There is no published list of available model IDs in the docs, so I had to enumerate them at runtime:

```python
from google import genai
client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
for m in client.models.list():
    if "gemma-4" in m.name:
        print(m.name)
```

Output:
```
models/gemma-4-26b-a4b-it
models/gemma-4-31b-it
```

No 9B model exists. The available Gemma 4 models at the time of writing are the 26B mixture-of-experts variant and the 31B dense model. If you hit `404 model not found`, run `list_models()` first — do not guess IDs from the documentation.

### 2. Gemma 4 thinks out loud before answering

The second bug was subtler. After getting a real model ID working, `json.loads(response.text)` started raising `JSONDecodeError`. I logged `response.text` and discovered this:

```
Let me analyze this document image carefully.

I can see this is a printed document. Looking at the top of the image, there
appears to be a header section. Let me read each line carefully...

The document appears to be an invoice. I can see:
- A company name at the top
- Some address information below that
- Line items in a table format
- A total amount at the bottom

Let me now structure this into the requested JSON format. I need to determine:
1. The transcription - all visible text
2. The document_type - this is clearly "printed"  
3. The confidence level - the text is clear and legible, so "high"

{"transcription": "Invoice #1234\nDate: ...", "document_type": "printed", "confidence": "high"}
```

Gemma 4 emits a reasoning trace before the final answer — sometimes a sentence, sometimes several paragraphs of self-narration like the above. The `response.text` is not the JSON — it is all of that thinking text followed by the JSON at the very end. `json.loads()` fails immediately on the first word.

The fix is to extract the **last complete JSON object** from the response, working backwards from the final `}`:

```python
def _extract_json(text: str) -> dict:
    last_brace = text.rfind("}")
    if last_brace == -1:
        raise ValueError(f"No JSON found in response: {text[:200]}")
    count = 0
    for i in range(last_brace, -1, -1):
        if text[i] == "}":   count += 1
        elif text[i] == "{":
            count -= 1
            if count == 0:
                return json.loads(text[i : last_brace + 1])
    raise ValueError(f"No valid JSON found: {text[:200]}")
```

This is robust regardless of how much reasoning precedes the answer, and handles edge cases like nested objects inside the JSON payload.

> You can suppress the reasoning trace somewhat by adding `"Return only valid JSON with no explanation."` to your prompt, but in practice Gemma 4 still occasionally thinks out loud. The extraction function is more reliable than prompt-based suppression alone.

### 3. The API key was there but the app could not see it

After writing `GOOGLE_API_KEY=...` to `.env`, running the FastAPI app still raised `KeyError: 'GOOGLE_API_KEY'`. The `.env` file existed. The key was correct. The app simply did not load it.

The fix is one line at the top of `main.py` **before** any imports that trigger `os.environ` reads:

```python
from dotenv import load_dotenv
load_dotenv()  # must come before importing transcriber
```

Python loads modules at import time. If `transcriber.py` reads `os.environ["GOOGLE_API_KEY"]` at import, and `load_dotenv()` has not yet run, the variable is not there. Order matters.

### 4. The SDK was deprecated mid-build

I started the project using `google-generativeai` — the package that appears in most Google AI Studio quickstart examples. Midway through, every API call began producing this error:

```
All support for the `google.generativeai` package has ended. It will no longer
be receiving updates or bug fixes. Please switch to the `google.genai` package
as soon as possible.
```

Google sunset the old package and replaced it with `google-genai`. The new SDK has a meaningfully different interface: instead of module-level configuration with `genai.configure()` and `genai.GenerativeModel(...)`, you create an explicit client instance and pass the model name per-request:

```python
# Old (no longer works)
import google.generativeai as genai
genai.configure(api_key=api_key)
model = genai.GenerativeModel("gemma-4-31b-it")
response = model.generate_content([prompt, image_part])

# New (google-genai)
from google import genai
from google.genai import types
client = genai.Client(api_key=api_key)
response = client.models.generate_content(
    model="gemma-4-31b-it",
    contents=[prompt, types.Part.from_bytes(data=image_bytes, mime_type=mime_type)],
)
```

Note the import: `from google import genai` — not `import google.generativeai`. The package name on PyPI also changed: `pip install google-genai`, not `google-generativeai`. The tutorial and repo have been updated to use the new SDK throughout.

---

## Conclusion

In this tutorial you built a complete document image transcription service powered by Gemma 4 — from an interactive notebook that demonstrates the core multimodal API, through a FastAPI backend with full test coverage, to a drag-and-drop web UI packaged in Docker. Gemma 4's ability to understand both images and text in a single prompt, combined with its instruction-following precision for JSON output, makes it a practical foundation for real-world document automation tasks.

The same pattern — image in, structured JSON out — scales from a weekend project to a production pipeline with surprisingly little additional code. The ideas in the section above are starting points, not limits: anywhere your organisation has a stack of paper forms, a camera, and a need for structured data, Gemma 4 is worth trying.

The full source code is available at [github.com/dftaiwo/gemma4-doc-transcription](https://github.com/dftaiwo/gemma4-doc-transcription), and you can run the notebook without any local setup at the Colab link at the top of this article. If you build something with it, share it in the comments — I would love to see what you create.
