from __future__ import annotations

import os
from typing import List, Tuple

from app.core.i18n import t
from app.rag.knowledge_base import KBChunk

def generate_extractive(chunks_with_scores: List[Tuple[KBChunk, float]], lang: str) -> str:
    if not chunks_with_scores:
        return t("no_answer_found", lang)

    best_chunk, _score = chunks_with_scores[0]
    return best_chunk.text

def generate_llm(chunks_with_scores: List[Tuple[KBChunk, float]], question: str, lang: str, model_name: str) -> str:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key or not chunks_with_scores:
        return generate_extractive(chunks_with_scores, lang)

    import anthropic

    context = "\n".join(f"- {c.text}" for c, _ in chunks_with_scores)
    lang_instruction = "Persian (Farsi)" if lang == "fa" else "English"

    system_prompt = (
        "You are a football knowledge assistant. Answer the user's question using ONLY the "
        "context provided below. If the context doesn't contain the answer, say so honestly "
        f"instead of guessing. Respond in {lang_instruction}.\n\nContext:\n{context}"
    )

    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model=model_name,
        max_tokens=400,
        system=system_prompt,
        messages=[{"role": "user", "content": question}],
    )
    return "".join(block.text for block in response.content if block.type == "text")

def generate_answer(
    chunks_with_scores: List[Tuple[KBChunk, float]],
    question: str,
    lang: str,
    mode: str,
    llm_model: str,
) -> str:
    if mode == "llm":
        return generate_llm(chunks_with_scores, question, lang, llm_model)
    return generate_extractive(chunks_with_scores, lang)
