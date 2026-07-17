from __future__ import annotations

from fastapi import APIRouter, Request

from app.api.schemas import HealthResponse

router = APIRouter()

@router.get("/health", response_model=HealthResponse)
async def health(request: Request):
    return HealthResponse(
        status="ok",
        model_loaded=request.app.state.predictor is not None,
        rag_loaded=request.app.state.rag_pipeline is not None,
    )
