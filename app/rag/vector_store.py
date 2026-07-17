from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np

from app.rag.knowledge_base import KBChunk

try:
    import faiss
    _HAS_FAISS = True
except ImportError:
    _HAS_FAISS = False

class VectorStore:
    def __init__(self, embedding_model_name: str):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(embedding_model_name)
        self.chunks: List[KBChunk] = []
        self._embeddings: np.ndarray | None = None
        self._index = None

    def build(self, chunks: List[KBChunk]) -> None:
        self.chunks = chunks
        texts = [c.text for c in chunks]
        embeddings = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        self._embeddings = np.asarray(embeddings, dtype="float32")

        if _HAS_FAISS:
            self._index = faiss.IndexFlatIP(self._embeddings.shape[1])
            self._index.add(self._embeddings)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            embeddings=self._embeddings,
            texts=np.array([c.text for c in self.chunks], dtype=object),
            player_ids=np.array([c.player_id for c in self.chunks], dtype=object),
            langs=np.array([c.lang for c in self.chunks], dtype=object),
            display_names=np.array([c.display_name for c in self.chunks], dtype=object),
        )

    def load(self, path: str | Path, all_chunks_by_id: dict) -> None:
        data = np.load(path, allow_pickle=True)
        self._embeddings = data["embeddings"].astype("float32")
        texts = data["texts"]
        player_ids = data["player_ids"]
        langs = data["langs"]
        display_names = data["display_names"]

        self.chunks = [
            KBChunk(
                player_id=pid, lang=lang, text=text, display_name=name,
                raw_record=all_chunks_by_id.get(pid, {}),
            )
            for pid, lang, text, name in zip(player_ids, langs, texts, display_names)
        ]

        if _HAS_FAISS:
            self._index = faiss.IndexFlatIP(self._embeddings.shape[1])
            self._index.add(self._embeddings)

    def search(self, query: str, top_k: int = 3) -> List[Tuple[KBChunk, float]]:
        query_vec = self.model.encode([query], normalize_embeddings=True)[0].astype("float32")

        if _HAS_FAISS and self._index is not None:
            scores, indices = self._index.search(query_vec.reshape(1, -1), top_k)
            results = [(self.chunks[i], float(s)) for s, i in zip(scores[0], indices[0]) if i != -1]
        else:
            sims = self._embeddings @ query_vec
            top_indices = np.argsort(-sims)[:top_k]
            results = [(self.chunks[i], float(sims[i])) for i in top_indices]

        return results
