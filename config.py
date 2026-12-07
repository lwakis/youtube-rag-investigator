"""Настройки моделей и провайдеров.

Все значения можно переопределить через переменные окружения или `.env`.
Локальные модели по умолчанию лежат в `models/`; вместо пути можно указать
Hugging Face repo id, например `sentence-transformers/...`.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=False)

MODELS_DIR = os.getenv("MODELS_DIR", str(BASE_DIR / "models"))

# --- Эмбеддинги (векторный поиск) ---
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    str(Path(MODELS_DIR) / "paraphrase-multilingual-MiniLM-L12-v2"),
)
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "cpu")

# --- Reranker (переранжирование фрагментов) ---
RERANKER_MODEL = os.getenv(
    "RERANKER_MODEL",
    str(Path(MODELS_DIR) / "qwen3-reranker-0.6b"),
)
RERANKER_DEVICE = os.getenv("RERANKER_DEVICE", "cpu")
RERANKER_TOP_K = int(os.getenv("RERANKER_TOP_K", "3"))

# Локальные пути не требуют сети. Если используешь HF repo id — поставь 0.
# load_dotenv уже могла выставить HF_HUB_OFFLINE в os.environ. Убираем её,
# чтобы скрипты обучения могли скачивать базовую модель; encoder_analyst.py
# выставит переменную обратно только для рантайма агента.
HF_HUB_OFFLINE = os.getenv("HF_HUB_OFFLINE", "1") == "1"
os.environ.pop("HF_HUB_OFFLINE", None)

# --- LLM (любой OpenAI-совместимый провайдер) ---
LLM_MODEL = os.getenv("LM_STUDIO_MODEL", "qwen/qwen3-4b")
LLM_BASE_URL = os.getenv("LM_STUDIO_BASE_URL", "http://localhost:1234/v1")
LLM_API_KEY = os.getenv("LM_STUDIO_API_KEY", "lm-studio")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))

# --- Векторное хранилище ---
CHROMA_DIR = os.getenv("CHROMA_DIR", str(BASE_DIR / "chroma_db"))
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "youtube_transcripts")

# --- YouTube / RAG ---
COOKIES_FILE = os.getenv("COOKIES_FILE", str(BASE_DIR / "cookies.txt"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
VECTOR_SEARCH_K = int(os.getenv("VECTOR_SEARCH_K", "6"))

# --- Обучение (Unsloth / DPO) ---
# Базовая модель и каталоги артефактов. Каталоги можно переопределить в .env.
TRAIN_BASE_MODEL = os.getenv("TRAIN_BASE_MODEL", "unsloth/Qwen3-4B-bnb-4bit")
DATASET_DIR = Path(os.getenv("DATASET_DIR", str(BASE_DIR / "dataset")))
LORA_DIR = Path(os.getenv("LORA_DIR", str(BASE_DIR / "lora_model")))
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", str(BASE_DIR / "outputs")))
GGUF_DIR = Path(os.getenv("GGUF_DIR", str(BASE_DIR / "model_gguf")))
