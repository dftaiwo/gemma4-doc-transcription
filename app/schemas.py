from pydantic import BaseModel


class TranscriptionResult(BaseModel):
    transcription: str
    document_type: str   # "printed" | "handwritten" | "mixed"
    confidence: str      # "high" | "medium" | "low"
    processing_time_ms: int
