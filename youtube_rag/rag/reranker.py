"""Cross-Encoder-реранкер: уточняет порядок фрагментов после векторного поиска.

Bi-Encoder из Chroma быстро находит кандидатов по эмбеддингам, но не учитывает
взаимодействие слов запроса и фрагмента. Cross-Encoder оценивает каждую пару
«запрос — фрагмент» отдельно и даёт более точный порядок.

Qwen3-Reranker возвращает разницу логитов токенов «yes» и «no», а не готовую
вероятность. Поэтому сырые оценки могут быть отрицательными даже у осмысленных
фрагментов: приводим их к вероятности через sigmoid и по умолчанию не отсекаем
кандидатов, а только сортируем.
"""

import math
import os
from functools import lru_cache
from typing import Any

from youtube_rag.config import (
    HF_HUB_OFFLINE,
    RERANKER_DEVICE,
    RERANKER_MODEL,
    RERANKER_THRESHOLD,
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
    return CrossEncoder(
        RERANKER_MODEL,
        device=RERANKER_DEVICE,
        **_load_kwargs(RERANKER_DEVICE),
    )


def _load_kwargs(device: str) -> dict[str, Any]:
    """Подбирает dtype под устройство.

    На CPU bf16 из конфига модели эмулируется и работает в разы медленнее
    float32: на 6 фрагментах замер дал ~35 с против ~6 с. На GPU bf16,
    наоборот, быстрый, поэтому там dtype модели не трогаем.
    """
    if str(device).lower().startswith("cpu"):
        import torch

        return {"model_kwargs": {"torch_dtype": torch.float32}}
    return {}


def warmup() -> None:
    """Загружает модель и считает одну пару вне тайминга первого сценария."""
    get_reranker().predict([["warmup", "warmup"]])


def _sigmoid(value: float) -> float:
    """Численно устойчивая sigmoid для произвольных logits."""
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


def _to_probabilities(scores: Any) -> list[float]:
    """Преобразует logits Cross-Encoder в вероятности через sigmoid."""
    return [_sigmoid(float(score)) for score in scores]


def rerank_chunks(
    query: str,
    chunks: list[str],
    top_k: int = RERANKER_TOP_K,
    threshold: float = RERANKER_THRESHOLD,
) -> list[str]:
    """Возвращает top_k наиболее релевантных фрагментов.

    ``threshold`` — минимальная вероятность (0..1). При 0 фрагменты не
    отсекаются: даже у лучшего кандидата вероятность может быть низкой, если
    видео лишь частично отвечает на вопрос. Если порог задан и его не прошёл
    никто, возвращаем лучшие фрагменты, чтобы агент не отвечал «информации
    нет» при непустой базе.
    """
    if not chunks:
        return []

    model = get_reranker()
    pairs = [[query, chunk] for chunk in chunks]
    scores = model.predict(pairs)
    probabilities = _to_probabilities(scores)

    scored_chunks = sorted(
        zip(probabilities, chunks),
        key=lambda item: item[0],
        reverse=True,
    )

    print(
        "   [ANALYST] Вероятности релевантности: "
        f"{[round(float(score), 3) for score, _ in scored_chunks]}"
    )

    if threshold > 0:
        relevant = [chunk for score, chunk in scored_chunks if score >= threshold]
        if not relevant:
            print(
                f"   [ANALYST] Все фрагменты ниже порога {threshold}, "
                "возвращаем лучшие кандидаты."
            )
            relevant = [chunk for _, chunk in scored_chunks]
    else:
        relevant = [chunk for _, chunk in scored_chunks]

    return relevant[:top_k]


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
