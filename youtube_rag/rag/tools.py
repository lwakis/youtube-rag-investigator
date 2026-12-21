"""Инструменты агента: поиск видео, индексация транскрипта и RAG-поиск."""

from collections.abc import Sequence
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
from youtube_rag.rag.tool_results import (
    STATUS_EMPTY,
    STATUS_ERROR,
    STATUS_NOT_INDEXED,
    STATUS_OK,
    STATUS_UNAVAILABLE,
    make_result,
)
from youtube_rag.timing import stage
from youtube_rag.utils.cookies import load_netscape_cookies


# Офлайн-фикстуры нужны eval-прогону: поиск, индексация и ошибки должны быть
# воспроизводимыми и не зависеть от выдачи YouTube и лимитов 429. В обычном
# рантайме фикстуры выключены, поэтому инструменты работают как раньше.
_FIXTURE_ACTIVE = False
_FIXTURE_SEARCH_MODE = "ok"
_FIXTURES: dict[str, dict[str, str]] = {}

DEFAULT_FIXTURE_ERROR = (
    "RequestError: Request failed after 4 attempts: "
    "Rate limited by YouTube (429)"
)


def set_fixtures(
    videos: Sequence[dict[str, str]],
    *,
    mode: str = "ok",
) -> None:
    """Включает офлайн-фикстуры: список видео и режим поиска.

    Режимы видео: ``ok`` — читать транскрипт, ``error`` — вернуть ожидаемую
    ошибку 429, ``unavailable`` — «Транскрипт недоступен.». Режим ``empty``
    на уровне сценария заставляет ``search_videos`` вернуть пустую выдачу.
    """
    global _FIXTURE_ACTIVE, _FIXTURE_SEARCH_MODE
    _FIXTURES.clear()
    _FIXTURE_SEARCH_MODE = str(mode or "ok")
    for item in videos:
        video_id = str(item["video_id"])
        _FIXTURES[video_id] = {
            "title": str(item.get("title", "") or video_id),
            "transcript": str(item.get("transcript", "")),
            "mode": str(item.get("mode", "") or _FIXTURE_SEARCH_MODE),
            "error": str(item.get("error", "")),
        }
    _FIXTURE_ACTIVE = True


def set_fixture(video_id: str, transcript: str, *, title: str = "Eval fixture") -> None:
    """Удобная обёртка: одна ok-фикстура для локального видео."""
    set_fixtures(
        [{"video_id": video_id, "title": title, "transcript": transcript}],
        mode="ok",
    )


def clear_fixture() -> None:
    """Возвращает инструменты к обычному режиму YouTube."""
    global _FIXTURE_ACTIVE, _FIXTURE_SEARCH_MODE
    _FIXTURES.clear()
    _FIXTURE_ACTIVE = False
    _FIXTURE_SEARCH_MODE = "ok"


def fixture_video_ids() -> tuple[str, ...]:
    """Возвращает ID видео, подставленных eval-фикстурой."""
    return tuple(_FIXTURES)


@tool(response_format="content_and_artifact")
def search_videos(query: str) -> tuple[str, dict]:
    """Поиск видео на YouTube. Возвращает названия и ID (топ-3 результата)."""
    print(f"   [REAL] Ищем: {query}")

    with stage("search_videos"):
        if _FIXTURE_ACTIVE:
            if _FIXTURE_SEARCH_MODE == "empty" or not _FIXTURES:
                return make_result("Видео не найдены.", STATUS_EMPTY, video_ids=[])
            video_ids = list(_FIXTURES)
            results = [
                f"'{entry['title']}' (ID: {video_id})"
                for video_id, entry in _FIXTURES.items()
            ]
            return make_result(
                "Найдено видео: " + ", ".join(results),
                STATUS_OK,
                video_ids=video_ids,
            )

        # yt-dlp используется только для поиска: в этом режиме он реже упирается
        # в лимиты, чем при загрузке субтитров.
        import yt_dlp

        ydl_opts = {
            "quiet": True,
            "extract_flat": True,
            "force_generic_extractor": True,
        }

        # Если cookies.txt найден (путь задаётся в .env), используем его для
        # авторизованных запросов.
        cookie_file = Path(COOKIES_FILE)
        if cookie_file.exists():
            ydl_opts["cookiefile"] = str(cookie_file)

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(f"ytsearch3:{query}", download=False)
                results = []
                video_ids = []
                for entry in info.get("entries", []):
                    title = entry.get("title", "Unknown")
                    video_id = entry.get("id")
                    if video_id:
                        video_ids.append(str(video_id))
                        results.append(f"'{title}' (ID: {video_id})")
                if not results:
                    return make_result(
                        "Видео не найдены.",
                        STATUS_EMPTY,
                        video_ids=[],
                    )
                return make_result(
                    "Найдено видео: " + ", ".join(results),
                    STATUS_OK,
                    video_ids=video_ids,
                )
        except Exception as error:
            return make_result(
                f"Ошибка при поиске: {error}",
                STATUS_ERROR,
                video_ids=[],
            )


def _download_subtitles(video_id: str) -> tuple[str, str]:
    """Скачивает транскрипт через tubescrape (обходит 429)."""
    print(f"   [TUBESCRAPE] Получаем субтитры: {video_id}")
    try:
        with YouTube(cookies=load_netscape_cookies()) as youtube:
            transcript = youtube.get_transcript(video_id)
            if transcript and transcript.text:
                return transcript.text, STATUS_OK
            return "Транскрипт недоступен.", STATUS_UNAVAILABLE
    except Exception as error:
        return (
            "Ошибка получения транскрипта через tubescrape "
            f"({type(error).__name__}): {str(error)[:200]}"
        ), STATUS_ERROR


@tool(response_format="content_and_artifact")
def index_video(video_id: str) -> tuple[str, dict]:
    """Скачивает транскрипт видео, режет на куски и сохраняет в базу знаний для поиска."""
    print(f"   [RAG] Индексируем видео: {video_id}")

    with stage("index_video"):
        fixture = _FIXTURES.get(str(video_id)) if _FIXTURE_ACTIVE else None
        if _FIXTURE_ACTIVE:
            if fixture is None:
                # Офлайн-режим не должен случайно уходить в сеть за YouTube.
                return make_result(
                    "Транскрипт недоступен.",
                    STATUS_UNAVAILABLE,
                    video_id=video_id,
                )
            mode = fixture["mode"]
            if mode == "error":
                detail = fixture["error"] or DEFAULT_FIXTURE_ERROR
                return make_result(
                    "Ошибка получения транскрипта через tubescrape "
                    f"(RequestError): {detail}",
                    STATUS_ERROR,
                    video_id=video_id,
                )
            if mode == "unavailable":
                return make_result(
                    "Транскрипт недоступен.",
                    STATUS_UNAVAILABLE,
                    video_id=video_id,
                )

        vectorstore = get_vectorstore()

        # Повторная индексация не нужна: фрагменты уже лежат в Chroma.
        existing = vectorstore.get(where={"video_id": video_id})
        if existing and existing["ids"]:
            if not _FIXTURE_ACTIVE:
                return make_result(
                    f"Видео {video_id} уже проиндексировано. Можно искать.",
                    STATUS_OK,
                    video_id=video_id,
                    already_indexed=True,
                )
            # Фикстура могла измениться между прогонами: переиндексируем.
            vectorstore.delete(where={"video_id": video_id})

        if _FIXTURE_ACTIVE:
            text = fixture["transcript"] if fixture is not None else ""
            text_status = STATUS_OK
        else:
            text, text_status = _download_subtitles(video_id)
        if text_status != STATUS_OK:
            return make_result(text, text_status, video_id=video_id)

        # Чанки с перекрытием сохраняют контекст на границах.
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )
        chunks = text_splitter.split_text(text)

        # ID детерминированы: video_id + порядковый номер чанка.
        metadatas = [
            {"video_id": video_id, "chunk_index": index}
            for index in range(len(chunks))
        ]
        ids = [f"{video_id}_{index}" for index in range(len(chunks))]
        vectorstore.add_texts(texts=chunks, metadatas=metadatas, ids=ids)

        return make_result(
            f"Успех! Видео {video_id} проиндексировано. "
            f"Создано {len(chunks)} фрагментов.",
            STATUS_OK,
            video_id=video_id,
        )


@tool(response_format="content_and_artifact")
def search_in_video(video_id: str, query: str) -> tuple[str, dict]:
    """Ищет информацию внутри конкретного видео по смыслу, используя аналитика (Reranker)."""
    print(f"   [RAG] Ищем '{query}' в видео {video_id}")
    vectorstore = get_vectorstore()

    with stage("vector_search"):
        # Проверяем, что видео вообще есть в базе: иначе Chroma вернёт пустоту,
        # а модель потратит вызов и решит, что информации нет.
        existing = vectorstore.get(where={"video_id": video_id})
        if not existing or not existing["ids"]:
            return make_result(
                f"Видео {video_id} ещё не проиндексировано. "
                "Сначала вызови index_video для этого видео, затем повтори поиск.",
                STATUS_NOT_INDEXED,
                video_id=video_id,
            )

        # 1. Bi-Encoder быстро достаёт кандидатов из Chroma.
        results = vectorstore.similarity_search(
            query,
            k=VECTOR_SEARCH_K,
            filter={"video_id": video_id},
        )

    if not results:
        return make_result(
            "В этом видео не найдено информации по запросу.",
            STATUS_EMPTY,
            video_id=video_id,
        )

    # 2. Cross-Encoder точнее оценивает пары «вопрос — фрагмент» и оставляет top_k.
    raw_chunks = [doc.page_content for doc in results]
    with stage("rerank"):
        best_chunks = rerank_chunks(query, raw_chunks, top_k=RERANKER_TOP_K)

    if not best_chunks:
        return make_result(
            "В этом видео не найдено информации по запросу.",
            STATUS_EMPTY,
            video_id=video_id,
        )

    # 3. Возвращаем фрагменты одним текстом, чтобы модель видела их в контексте.
    context = "\n\n---\n\n".join(best_chunks)
    return make_result(
        f"Найденные фрагменты (отфильтровано аналитиком):\n{context}",
        STATUS_OK,
        video_id=video_id,
    )


TOOLS = [search_videos, index_video, search_in_video]
TOOLS_BY_NAME = {tool.name: tool for tool in TOOLS}
