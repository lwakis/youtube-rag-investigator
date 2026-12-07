"""Инструменты агента: поиск видео, индексация транскрипта и RAG-поиск."""

from pathlib import Path

from langchain_core.tools import tool
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tubescrape import YouTube

from youtube_rag.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COOKIES_FILE,
    RERANKER_TOP_K,
    VECTOR_SEARCH_K,
)
from youtube_rag.rag.reranker import rerank_chunks
from youtube_rag.rag.store import get_vectorstore
from youtube_rag.utils.cookies import load_netscape_cookies


@tool
def search_videos(query: str) -> str:
    """Поиск видео на YouTube. Возвращает названия и ID (топ-3 результата)."""
    print(f"   [REAL] Ищем: {query}")

    # yt-dlp используется только для поиска: в этом режиме он реже упирается
    # в лимиты, чем при загрузке субтитров.
    import yt_dlp

    ydl_opts = {"quiet": True, "extract_flat": True, "force_generic_extractor": True}

    # Если cookies.txt найден (путь задаётся в .env), используем его для
    # авторизованных запросов.
    cookie_file = Path(COOKIES_FILE)
    if cookie_file.exists():
        ydl_opts["cookiefile"] = str(cookie_file)

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(f"ytsearch3:{query}", download=False)
            results = []
            for entry in info.get("entries", []):
                title = entry.get("title", "Unknown")
                video_id = entry.get("id")
                if video_id:
                    results.append(f"'{title}' (ID: {video_id})")
            if not results:
                return "Видео не найдены."
            return "Найдено видео: " + ", ".join(results)
    except Exception as error:
        return f"Ошибка при поиске: {error}"


def _download_subtitles(video_id: str) -> str:
    """Скачивает транскрипт через tubescrape (обходит 429)."""
    print(f"   [TUBESCRAPE] Получаем субтитры: {video_id}")
    try:
        with YouTube(cookies=load_netscape_cookies()) as youtube:
            transcript = youtube.get_transcript(video_id)
            if transcript and transcript.text:
                return transcript.text
            return "Транскрипт недоступен."
    except Exception as error:
        return (
            "Ошибка получения транскрипта через tubescrape "
            f"({type(error).__name__}): {str(error)[:200]}"
        )


@tool
def index_video(video_id: str) -> str:
    """Скачивает транскрипт видео, режет на куски и сохраняет в базу знаний для поиска."""
    print(f"   [RAG] Индексируем видео: {video_id}")
    vectorstore = get_vectorstore()

    # Повторная индексация не нужна: фрагменты уже лежат в Chroma.
    existing = vectorstore.get(where={"video_id": video_id})
    if existing and existing["ids"]:
        return f"Видео {video_id} уже проиндексировано. Можно искать."

    text = _download_subtitles(video_id)
    if "Ошибка" in text or "недоступен" in text.lower():
        return text

    # Чанки с перекрытием сохраняют контекст на границах.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = text_splitter.split_text(text)

    # ID детерминированы: video_id + порядковый номер чанка.
    metadatas = [{"video_id": video_id, "chunk_index": index} for index in range(len(chunks))]
    ids = [f"{video_id}_{index}" for index in range(len(chunks))]
    vectorstore.add_texts(texts=chunks, metadatas=metadatas, ids=ids)

    return f"Успех! Видео {video_id} проиндексировано. Создано {len(chunks)} фрагментов."


@tool
def search_in_video(video_id: str, query: str) -> str:
    """Ищет информацию внутри конкретного видео по смыслу, используя аналитика (Reranker)."""
    print(f"   [RAG] Ищем '{query}' в видео {video_id}")
    vectorstore = get_vectorstore()

    # Проверяем, что видео вообще есть в базе: иначе Chroma вернёт пустоту,
    # а модель потратит вызов и решит, что информации нет.
    existing = vectorstore.get(where={"video_id": video_id})
    if not existing or not existing["ids"]:
        return (
            f"Видео {video_id} ещё не проиндексировано. "
            "Сначала вызови index_video для этого видео, затем повтори поиск."
        )

    # 1. Bi-Encoder быстро достаёт кандидатов из Chroma.
    results = vectorstore.similarity_search(
        query,
        k=VECTOR_SEARCH_K,
        filter={"video_id": video_id},
    )

    if not results:
        return "В этом видео не найдено информации по запросу."

    # 2. Cross-Encoder точнее оценивает пары «вопрос — фрагмент» и оставляет top_k.
    raw_chunks = [doc.page_content for doc in results]
    best_chunks = rerank_chunks(query, raw_chunks, top_k=RERANKER_TOP_K)

    if not best_chunks:
        return "В этом видео не найдено информации по запросу."

    # 3. Возвращаем фрагменты одним текстом, чтобы модель видела их в контексте.
    context = "\n\n---\n\n".join(best_chunks)
    return f"Найденные фрагменты (отфильтровано аналитиком):\n{context}"


TOOLS = [search_videos, index_video, search_in_video]
TOOLS_BY_NAME = {tool.name: tool for tool in TOOLS}
