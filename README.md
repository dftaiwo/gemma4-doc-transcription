# Gemma 4 Document Image Transcription Service

Transcribe text from printed and handwritten document images using [Gemma 4](https://ai.google.dev/gemma) via the Google AI Studio API.

Built with FastAPI · Served with Docker · Includes a Colab notebook

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dftaiwo/gemma4-doc-transcription/blob/main/notebook/gemma4_doc_transcription.ipynb)

---

## Prerequisites

- Python 3.10+
- Docker & Docker Compose
- [Google AI Studio API key](https://aistudio.google.com/) (free)

---

## Quickstart

### Option 1 — Notebook (no setup required)

Click the **Open in Colab** badge above. Add your `GOOGLE_API_KEY` to Colab Secrets and run all cells.

### Option 2 — Run with Docker

```bash
git clone https://github.com/dftaiwo/gemma4-doc-transcription.git
cd gemma4-doc-transcription

cp .env.example .env
# Edit .env and add your GOOGLE_API_KEY

docker compose up
```

Open `http://localhost:8000` in your browser.

### Option 3 — Run locally

```bash
pip install -r requirements.txt
cp .env.example .env  # then add your key

uvicorn app.main:app --reload
```

Open `http://localhost:8000`.

---

## API

### `POST /transcribe`

Upload an image file, receive a transcription.

```bash
curl -X POST http://localhost:8000/transcribe \
  -F "file=@samples/printed_invoice.jpg"
```

Response:

```json
{
  "transcription": "Invoice #1234\nDate: 2026-01-01\nTotal: $99.00",
  "document_type": "printed",
  "confidence": "high",
  "processing_time_ms": 1842
}
```

### `GET /health`

```bash
curl http://localhost:8000/health
# {"status":"ok"}
```

---

## Project Structure

```
├── app/
│   ├── main.py          # FastAPI routes
│   ├── transcriber.py   # Gemma 4 integration
│   ├── schemas.py       # Pydantic models
│   └── static/
│       └── index.html   # Web UI
├── notebook/
│   └── gemma4_doc_transcription.ipynb
├── samples/             # Demo images
├── tests/
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Running Tests

```bash
pytest tests/ -v
```

---

## What's Next

- Swap Google AI Studio for **Vertex AI** — change the model initialisation in `app/transcriber.py`
- Add **batch processing** with a `/transcribe/batch` endpoint
- Deploy to **Cloud Run**: `gcloud run deploy`
- Add OCR post-processing with `pytesseract` for higher accuracy on dense documents
