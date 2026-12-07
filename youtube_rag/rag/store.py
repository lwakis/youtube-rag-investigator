"""Фабрика ChromaDB.

Коллекция общая для всех видео; принадлежность фрагмента видео хранится
в метаданных `video_id` и используется как фильтр при поиске.
"""

from functools import lru_cache

from langchain_chroma import Chroma

from youtube_rag.config import CHROMA_COLLECTION, CHROMA_DIR
from youtube_rag.rag.embeddings import get_embeddings


@lru_cache(maxsize=1)
def get_vectorstore() -> Chroma:
    """Возвращает singleton векторного хранилища."""
    return Chroma(
        collection_name=CHROMA_COLLECTION,
        embedding_function=get_embeddings(),
        persist_directory=CHROMA_DIR,
    )
