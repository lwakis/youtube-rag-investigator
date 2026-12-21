"""Настройки приложения.

Все значения можно переопределить через `.env` в корне проекта. Локальные
модели по умолчанию лежат в `models/`; вместо пути можно указать Hugging Face
repo id, например `Qwen/Qwen3-Reranker-0.6B`.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _path(value: str) -> Path:
    """Возвращает путь относительно корня проекта, если он не абсолютный."""
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _model_ref(value: str) -> str:
    """Оставляет HF repo id как есть, а локальные пути делает абсолютными."""
    if value.startswith(("models/", "models\\", "./", ".\\", "../", "..\\")):
        return str(_path(value))
    path = Path(value)
    return str(path) if path.is_absolute() else value


MODELS_DIR = _path(os.getenv("MODELS_DIR", "models"))

# --- Эмбеддинги (векторный поиск) ---
EMBEDDING_MODEL = _model_ref(
    os.getenv(
        "EMBEDDING_MODEL",
        str(MODELS_DIR / "paraphrase-multilingual-MiniLM-L12-v2"),
    )
)
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "cpu")

# --- Reranker (переранжирование фрагментов) ---
RERANKER_MODEL = _model_ref(
    os.getenv("RERANKER_MODEL", str(MODELS_DIR / "qwen3-reranker-0.6b"))
)
RERANKER_DEVICE = os.getenv("RERANKER_DEVICE", "cpu")
RERANKER_TOP_K = int(os.getenv("RERANKER_TOP_K", "3"))
# Минимальная вероятность релевантности (0..1). 0 — не отсекать фрагменты,
# а только сортировать их: CrossEncoder отдаёт logits, а не проценты.
RERANKER_THRESHOLD = float(os.getenv("RERANKER_THRESHOLD", "0"))

# Локальные пути не требуют сети. Если используешь HF repo id — поставь 0.
# Импорт конфига не меняет os.environ: рантайм-модули (embeddings, reranker)
# выставляют режим сами, а скрипты обучения разрешают скачивание перед импортом
# Unsloth. Так настройка не зависит от порядка импортов.
HF_HUB_OFFLINE = os.getenv("HF_HUB_OFFLINE", "1") == "1"

# --- LLM (любой OpenAI-совместимый провайдер) ---
LLM_MODEL = os.getenv("LM_STUDIO_MODEL", "qwen_qwen3.5-2b")
LLM_BASE_URL = os.getenv("LM_STUDIO_BASE_URL", "http://localhost:1234/v1")
LLM_API_KEY = os.getenv("LM_STUDIO_API_KEY", "lm-studio")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))
# Таймаут одного запроса и число повторов при сетевых сбоях. Connect-таймаут
# внутри openai всё равно 5 с; 180 с покрывают загрузку модели и генерацию.
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "180"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))

# --- LLM-судья для eval (полностью локально) ---
# По умолчанию та же модель, что и агент. Можно указать вторую локальную модель,
# не меняя остальной рантайм.
JUDGE_MODEL = os.getenv("JUDGE_MODEL", LLM_MODEL)

# --- Векторное хранилище ---
CHROMA_DIR = str(_path(os.getenv("CHROMA_DIR", "chroma_db")))
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "youtube_transcripts")

# --- YouTube / RAG ---
COOKIES_FILE = str(_path(os.getenv("COOKIES_FILE", "cookies.txt")))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
VECTOR_SEARCH_K = int(os.getenv("VECTOR_SEARCH_K", "6"))

# --- Рантайм агента ---
CHECKPOINT_DB = str(_path(os.getenv("CHECKPOINT_DB", "agent_memory.db")))

# --- Долгосрочная память (один локальный пользователь) ---
USER_ID = os.getenv("USER_ID", "local")
MEMORY_DB = str(_path(os.getenv("MEMORY_DB", "user_memory.db")))

# --- Обучение (Unsloth / DPO) ---
TRAIN_BASE_MODEL = os.getenv("TRAIN_BASE_MODEL", "unsloth/Qwen3-4B-bnb-4bit")
PROMPTS_FILE = _path(os.getenv("PROMPTS_FILE", "data/prompts.jsonl"))
DATASET_DIR = _path(os.getenv("DATASET_DIR", "dataset"))
LORA_DIR = _path(os.getenv("LORA_DIR", "lora_model"))
OUTPUT_DIR = _path(os.getenv("OUTPUT_DIR", "outputs"))
GGUF_DIR = _path(os.getenv("GGUF_DIR", "model_gguf"))
