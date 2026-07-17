from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from app.api.schemas import ChatRequest, ChatResponse

router = APIRouter()

@router.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest, request: Request):
    rag = request.app.state.rag_pipeline
    if rag is None:
        raise HTTPException(status_code=503, detail="RAG pipeline is not loaded yet.")

    result = rag.answer(payload.question, lang=payload.lang)
    return ChatResponse(**result)
