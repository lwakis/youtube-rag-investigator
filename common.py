"""Общие компоненты агента: векторное хранилище, инструменты и фабрика LLM.

Модуль импортируется и рантаймом (`final_agent.py`), и сборщиком датасета
(`collect_dataset.py`), поэтому здесь нет логики конкретного графа.
"""

import os
from pathlib import Path

from tubescrape import YouTube
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import BaseMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
from encoder_analyst import rerank_chunks


load_dotenv(Path(__file__).resolve().parent / ".env", override=False)

# ==========================================
# 1. ВЕКТОРНАЯ БАЗА (ChromaDB)
# ==========================================
# Небольшая многоязычная embedding-модель, работает на CPU.
# Путь локальный: модель не скачивается из Hugging Face при каждом запуске.
model_path = str(Path(__file__).resolve().parent / "models" / "paraphrase-multilingual-MiniLM-L12-v2")

embeddings = HuggingFaceEmbeddings(
    model_name=model_path,
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)

# Коллекция общая для всех видео; принадлежность фрагмента видео хранится
# в метаданных video_id и используется как фильтр при поиске.
vectorstore = Chroma(
    collection_name="youtube_transcripts",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

# ==========================================
# 2. ИНСТРУМЕНТЫ
# ==========================================
@tool
def search_videos(query: str) -> str:
    """Поиск видео на YouTube. Возвращает названия и ID (топ-3 результата)."""
    print(f"   [REAL] Ищем: {query}")
    # yt-dlp используется только для поиска: в этом режиме он реже упирается
    # в лимиты, чем при загрузке субтитров.
    import yt_dlp
    ydl_opts = {"quiet": True, "extract_flat": True, "force_generic_extractor": True}
    # Если рядом лежит cookies.txt, используем его для авторизованных запросов.
    cookie_file = Path(__file__).resolve().parent / "cookies.txt"
    if cookie_file.exists():
        ydl_opts["cookiefile"] = str(cookie_file)
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(f"ytsearch3:{query}", download=False)
            results = []
            for entry in info.get("entries", []):
                title = entry.get("title", "Unknown")
                vid = entry.get("id")
                if vid:
                    results.append(f"'{title}' (ID: {vid})")
            if not results:
                return "Видео не найдены."
            return "Найдено видео: " + ", ".join(results)
    except Exception as e:
        return f"Ошибка при поиске: {e}"

def _download_subtitles(video_id: str) -> str:
    """Скачивает транскрипт через tubescrape (обходит 429)."""
    print(f"   [TUBESCRAPE] Получаем субтитры: {video_id}")
    try:
        with YouTube() as yt:
            transcript = yt.get_transcript(video_id)
            if transcript and transcript.text:
                return transcript.text
            return "Транскрипт недоступен."
    except Exception as e:
        return f"Ошибка получения транскрипта через tubescrape: {str(e)[:100]}"


@tool
def index_video(video_id: str) -> str:
    """Скачивает транскрипт видео, режет на куски и сохраняет в базу знаний для поиска."""
    print(f"   [RAG] Индексируем видео: {video_id}")

    # Повторная индексация не нужна: фрагменты уже лежат в Chroma.
    existing = vectorstore.get(where={"video_id": video_id})
    if existing and existing["ids"]:
        return f"Видео {video_id} уже проиндексировано. Можно искать."

    text = _download_subtitles(video_id)
    if "Ошибка" in text or "недоступен" in text.lower():
        return text

    # Чанки по 1000 символов с перекрытием 200 сохраняют контекст на границах.
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_text(text)

    # ID детерминированы: video_id + порядковый номер чанка.
    metadatas = [{"video_id": video_id, "chunk_index": i} for i in range(len(chunks))]
    ids = [f"{video_id}_{i}" for i in range(len(chunks))]
    vectorstore.add_texts(texts=chunks, metadatas=metadatas, ids=ids)

    return f"Успех! Видео {video_id} проиндексировано. Создано {len(chunks)} фрагментов."


@tool
def search_in_video(video_id: str, query: str) -> str:
    """Ищет информацию внутри конкретного видео по смыслу, используя аналитика (Reranker)."""
    print(f"   [RAG] Ищем '{query}' в видео {video_id}")

    # 1. Bi-Encoder быстро достаёт 6 кандидатов из Chroma.
    results = vectorstore.similarity_search(
        query, k=6, filter={"video_id": video_id}
    )

    if not results:
        return "В этом видео не найдено информации по запросу."

    # 2. Cross-Encoder точнее оценивает пары «вопрос — фрагмент» и оставляет топ-3.
    raw_chunks = [doc.page_content for doc in results]
    best_chunks = rerank_chunks(query, raw_chunks, top_k=3)

    # 3. Возвращаем фрагменты одним текстом, чтобы модель видела их в контексте.
    context = "\n\n---\n\n".join(best_chunks)
    return f"Найденные фрагменты (отфильтровано аналитиком):\n{context}"


TOOLS = [search_videos, index_video, search_in_video]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}

def make_llm(temperature: float = 0) -> ChatOpenAI:
    """Создаёт клиент к локальному серверу LM Studio (OpenAI-совместимый API)."""
    return ChatOpenAI(
        model=os.getenv("LM_STUDIO_MODEL", "mi/qwen3-4b"),
        base_url="http://localhost:1234/v1",
        api_key="lm-studio",
        temperature=temperature,
    )

def print_state_snapshot(app, config, title: str) -> None:
    """Печатает краткий снимок состояния графа — удобно при отладке графа."""
    snap = app.get_state(config)
    msgs: list[BaseMessage] = (snap.values or {}).get("messages", [])
    print(f"\n=== {title} | state snapshot ===")
    print(f"messages: {len(msgs)} total")
    for msg in msgs:
        role = type(msg).__name__
        preview = str(getattr(msg, "content", ""))[:120].replace("\n", " ")
        print(f"  {role}: {preview}")
