from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import routes_chat, routes_health, routes_predict
from app.core.config import get_config
from app.core.logging_config import setup_logging
from app.inference.predictor import PlayerPredictor
from app.rag.rag_pipeline import RAGPipeline

logger = setup_logging("api")

@asynccontextmanager
async def lifespan(app: FastAPI):
    config = get_config()

    try:
        app.state.predictor = PlayerPredictor(config)
        logger.info("Recognition model loaded.")
    except FileNotFoundError as e:
        app.state.predictor = None
        logger.warning(f"Recognition model not loaded: {e}")

    try:
        app.state.rag_pipeline = RAGPipeline(config)
        logger.info("RAG pipeline loaded.")
    except Exception as e:
        app.state.rag_pipeline = None
        logger.warning(f"RAG pipeline not loaded: {e}")

    yield

def create_app() -> FastAPI:
    config = get_config()
    app = FastAPI(
        title="Football Player Recognition System",
        description="Bilingual (EN/FA) player recognition + RAG knowledge base API.",
        version="2.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=config["api"]["cors_origins"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(routes_health.router, tags=["health"])
    app.include_router(routes_predict.router, tags=["recognition"])
    app.include_router(routes_chat.router, tags=["rag"])

    return app

app = create_app()
