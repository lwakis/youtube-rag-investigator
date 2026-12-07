"""Cross-Encoder-реранкер: уточняет порядок фрагментов после векторного поиска.

Bi-Encoder из Chroma быстро находит кандидатов по эмбеддингам, но не учитывает
взаимодействие слов запроса и фрагмента. Cross-Encoder оценивает каждую пару
«запрос — фрагмент» отдельно и даёт более точный порядок.
"""

import os
from functools import lru_cache
from typing import Any

from youtube_rag.config import (
    HF_HUB_OFFLINE,
    RERANKER_DEVICE,
    RERANKER_MODEL,
    RERANKER_TOP_K,
)


@lru_cache(maxsize=1)
def get_reranker() -> Any:
    """Лениво загружает Cross-Encoder и переиспользует его между вызовами."""
    from sentence_transformers import CrossEncoder

    # Локальная модель не требует Hugging Face Hub. Для repo id выставьте
    # HF_HUB_OFFLINE=0 в .env.
    if HF_HUB_OFFLINE:
        os.environ["HF_HUB_OFFLINE"] = "1"

    print(f"Загрузка модели-аналитика ({RERANKER_MODEL})...")
    return CrossEncoder(RERANKER_MODEL, device=RERANKER_DEVICE)


def rerank_chunks(
    query: str,
    chunks: list[str],
    top_k: int = RERANKER_TOP_K,
    threshold: float = 0.0,
) -> list[str]:
    """Возвращает top_k наиболее релевантных фрагментов, отсекая оценки ниже threshold."""
    if not chunks:
        return []

    model = get_reranker()
    pairs = [[query, chunk] for chunk in chunks]
    scores = model.predict(pairs)

    scored_chunks = list(zip(scores, chunks))
    scored_chunks.sort(key=lambda item: item[0], reverse=True)

    print(f"   [ANALYST] Оценки релевантности: {[round(float(s), 2) for s, _ in scored_chunks]}")

    # Порог по умолчанию 0: отрицательные оценки считаются нерелевантными.
    good_chunks = [chunk for score, chunk in scored_chunks if score > threshold]

    if not good_chunks:
        print("   [ANALYST] Все куски признаны мусором (score < 0).")
        return []

    return good_chunks[:top_k]


if __name__ == "__main__":
    # Небольшой self-check без запуска всего агента.
    test_query = "Что такое LangGraph?"
    test_chunks = [
        "LangGraph is a framework for building stateful agents.",
        "The weather in London is rainy today.",
        "LangGraph allows you to create cycles in your AI agents.",
    ]

    print(f"Вопрос: {test_query}")
    for index, chunk in enumerate(rerank_chunks(test_query, test_chunks), start=1):
        print(f"{index}. {chunk}")
