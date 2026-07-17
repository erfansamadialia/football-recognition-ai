from __future__ import annotations

from pathlib import Path
from typing import Dict

from app.core.config import resolve_path
from app.core.i18n import detect_language
from app.rag.generator import generate_answer
from app.rag.knowledge_base import load_knowledge_base
from app.rag.vector_store import VectorStore

class RAGPipeline:
    def __init__(self, config: dict):
        self.config = config
        r_cfg = config["rag"]

        self.kb_path = resolve_path(r_cfg["knowledge_base_path"])
        self.vector_store_path = resolve_path(r_cfg["vector_store_path"])
        self.top_k = r_cfg["top_k"]
        self.generation_mode = r_cfg["generation_mode"]
        self.llm_model = r_cfg["llm_model"]

        self.store = VectorStore(r_cfg["embedding_model"])
        self._load_or_build()

    def _load_or_build(self) -> None:
        chunks = load_knowledge_base(self.kb_path)
        by_id = {c.player_id: c.raw_record for c in chunks}

        if Path(self.vector_store_path).exists():
            self.store.load(self.vector_store_path, by_id)
        else:
            self.store.build(chunks)
            self.store.save(self.vector_store_path)

    def rebuild(self) -> None:
        chunks = load_knowledge_base(self.kb_path)
        self.store.build(chunks)
        self.store.save(self.vector_store_path)

    def answer(self, question: str, lang: str | None = None) -> Dict:
        lang = lang or detect_language(question)
        results = self.store.search(question, top_k=self.top_k)

        answer_text = generate_answer(
            results, question=question, lang=lang,
            mode=self.generation_mode, llm_model=self.llm_model,
        )

        return {
            "answer": answer_text,
            "language": lang,
            "sources": [
                {"player": c.display_name, "similarity": round(score, 3)}
                for c, score in results
            ],
        }
