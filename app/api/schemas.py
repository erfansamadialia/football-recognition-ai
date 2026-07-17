from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field

class PredictResponse(BaseModel):
    player: Optional[str] = Field(None, description="Predicted player name, or null if below confidence threshold.")
    confidence: float = Field(..., description="Confidence percentage, 0-100.")
    source: str = Field(..., description="'classifier' or 'embedding_registry'.")
    message: str

class ChatRequest(BaseModel):
    question: str
    lang: Optional[str] = Field(None, description="'en' or 'fa'. Auto-detected if omitted.")

class ChatSource(BaseModel):
    player: str
    similarity: float

class ChatResponse(BaseModel):
    answer: str
    language: str
    sources: List[ChatSource]

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    rag_loaded: bool
