"""Фабрика embedding-модели.

Модель создаётся лениво: импорт модуля не загружает веса и не требует ChromaDB.
"""

import os
from functools import lru_cache
from typing import Any

from youtube_rag.config import EMBEDDING_DEVICE, EMBEDDING_MODEL, HF_HUB_OFFLINE


@lru_cache(maxsize=1)
def get_embeddings() -> Any:
    """Возвращает singleton embedding-модели для векторного поиска."""
    # Переменная выставляется до импорта huggingface_hub: константа offline
    # читается этой библиотекой один раз при импорте.
    if HF_HUB_OFFLINE:
        os.environ["HF_HUB_OFFLINE"] = "1"

    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": EMBEDDING_DEVICE},
        encode_kwargs={"normalize_embeddings": True},
    )
