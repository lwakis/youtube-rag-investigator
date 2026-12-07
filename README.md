# YouTube RAG Investigator

RAG-агент, который отвечает на вопросы **только на основе транскриптов YouTube-видео**.
Агент сам ищет видео, вытаскивает транскрипт, режет его на фрагменты, складывает в векторную
базу и отвечает, опираясь на найденные фрагменты, а не на внутренние знания модели.

Дополнительно проект содержит цикл дообучения небольшой LLM (Qwen3-4B) под эту задачу:
сбор траекторий, построение DPO-пар, DPO-обучение LoRA-адаптера и экспорт в GGUF.

## Об идее

Проект вдохновлён книгой **«AI Agents: The Definitive Guide» (Nicole Koenigstein)** в части
подходов к построению и обучению агентов. Идея агента, выбор моделей, архитектура пайплайна и
промпты — авторские; из книги взяты только общие концепции и методология.

## Как это работает

```
вопрос пользователя
        │
        ▼
 search_videos ──► yt-dlp находит топ-3 видео (название + ID)
        │
        ▼
 index_video ───► tubescrape получает транскрипт
        │         режет на чанки (1000 / overlap 200)
        │         сохраняет в ChromaDB с метаданными video_id
        ▼
 search_in_video ─► Bi-Encoder достаёт 6 кандидатов из Chroma
        │            Cross-Encoder (reranker) выбирает топ-3
        ▼
 финальный ответ на русском по найденным фрагментам
```

Финальный ответ проходит Pydantic-валидацию (`schemas.py`): модель обязана вернуть JSON
с полями `summary` и `sources`. Это упрощает вывод в UI и не даёт агенту «забыть» источники.

### Инструменты агента

| Инструмент | Назначение |
|---|---|
| `search_videos(query)` | Поиск видео на YouTube через `yt-dlp` |
| `index_video(video_id)` | Загрузка транскрипта и индексация в ChromaDB |
| `search_in_video(video_id, query)` | Семантический поиск по видео с переранжированием |

### Защиты (guards) и governance

В `final_agent.py` и `collect_dataset.py` есть принудительный RAG-пайплайн: если модель
пытается пропустить шаг или сразу выдать ответ, граф сам подставляет нужный вызов
инструмента. Это делает поведение агента детерминированным даже на слабых моделях.

`governance.py` ограничивает число вызовов инструментов за один вопрос (всего, индексаций и
поисков внутри видео). При исчерпании бюджета агент обязан дать финальный ответ по уже
собранной информации.

## Структура проекта

| Файл | Описание |
|---|---|
| `config.py` | Модели, провайдер LLM и пути (переопределяются через `.env`) |
| `.env.example` | Пример локальной конфигурации |
| `common.py` | Embedding-модель, ChromaDB, инструменты агента, фабрика LLM |
| `encoder_analyst.py` | Cross-Encoder для переранжирования фрагментов |
| `final_agent.py` | Граф LangGraph для рантайма агента |
| `app_web.py` | Streamlit-интерфейс чата |
| `governance.py` | Лимиты вызовов инструментов |
| `schemas.py` | Pydantic-схема финального ответа |
| `sandbox_path.py` | Безопасная работа с путями внутри проекта |
| `collect_dataset.py` | Сбор траекторий (rollouts) по `prompts.jsonl` |
| `build_dpo_pairs.py` | Построение пар `chosen`/`rejected` для DPO |
| `train_dpo.py` | DPO-обучение LoRA-адаптера Qwen3-4B |
| `export_gguf.py` | Слияние LoRA и экспорт в GGUF (q4_k_m) |
| `smoke_test.py` | Проверка, что обучение помещается в VRAM (8 ГБ) |
| `test_common.py` | Сквозной тест инструментов RAG |
| `test_trained_model.py` | Проверка дообученной модели в изоляции |
| `test_transcript_libs.py` | Сравнение библиотек для получения транскриптов |
| `prompts.jsonl` | Набор из 105 промптов для сбора датасета |
| `main.py` | Точка входа-заглушка |

Сгенерированные артефакты (`dataset/`, `chroma_db/`, `lora_model/`, `model_gguf*`, `outputs/`,
`models/`, `unsloth_compiled_cache/`) и состояние диалога (`agent_memory.db*`) в репозиторий
не попадают — см. `.gitignore`.

## Стек

- **Оркестрация:** LangGraph, LangChain
- **LLM рантайм:** любой OpenAI-совместимый сервер (LM Studio, Ollama, vLLM)
- **Векторная база:** ChromaDB
- **Эмбеддинги:** `paraphrase-multilingual-MiniLM-L12-v2`
- **Reranker:** `Qwen3-Reranker-0.6B`
- **Транскрипты:** `tubescrape` (основной), `yt-dlp` (поиск)
- **UI:** Streamlit
- **Обучение:** Unsloth, TRL (DPO), Qwen3-4B, PyTorch

## Требования

- Python 3.12 (ветка 3.13+ пока не поддерживается из-за ограничений Unsloth)
- [uv](https://docs.astral.sh/uv/)
- Запущенный LM Studio с загруженной моделью и включённым локальным сервером
- CUDA-видеокарта для этапов обучения (тестировалось на 8 ГБ VRAM)

## Установка

Базовые зависимости (агент и веб-интерфейс):

```bash
uv sync
```

Зависимости для сбора датасета и обучения:

```bash
uv sync --extra train
```

Версии `torch`/`torchvision` зафиксированы и берутся из индекса PyTorch CUDA 12.8
(`pytorch-cu128` в `pyproject.toml`), поэтому агент и обучение используют одну
совместимую сборку. Для другой версии CUDA поменяйте URL индекса в `pyproject.toml`.

`uv sync --extra train` ставит тренировочные зависимости в то же окружение `.venv`.
После этого из него работают и `uv run streamlit run app_web.py`, и скрипты обучения.

## Настройка

Все модели, провайдер LLM и пути задаются в `config.py` и переопределяются через `.env`.
Скопируйте пример и отредактируйте значения:

```bash
# Linux / macOS
cp .env.example .env

# Windows PowerShell
Copy-Item .env.example .env
```

Основные переменные:

| Переменная | По умолчанию | Назначение |
|---|---|---|
| `LM_STUDIO_MODEL` | `mi/qwen3-4b` | ID модели в OpenAI-совместимом сервере |
| `LM_STUDIO_BASE_URL` | `http://localhost:1234/v1` | Адрес сервера (LM Studio, Ollama, vLLM) |
| `LM_STUDIO_API_KEY` | `lm-studio` | Ключ; для локальных серверов обычно любой |
| `EMBEDDING_MODEL` | `models/paraphrase-multilingual-MiniLM-L12-v2` | Bi-Encoder для векторного поиска |
| `RERANKER_MODEL` | `models/qwen3-reranker-0.6b` | Cross-Encoder для переранжирования |
| `EMBEDDING_DEVICE` / `RERANKER_DEVICE` | `cpu` | `cpu` или `cuda` |
| `HF_HUB_OFFLINE` | `1` | `1` — только локальные файлы, `0` — разрешить HF Hub |
| `COOKIES_FILE` | `cookies.txt` | Cookies для авторизованных запросов к YouTube |

Провайдер LLM не привязан к LM Studio: подойдёт любой сервер с OpenAI-совместимым API.
Например, для Ollama:

```env
LM_STUDIO_MODEL=qwen3:4b
LM_STUDIO_BASE_URL=http://localhost:11434/v1
LM_STUDIO_API_KEY=ollama
```

Модель должна поддерживать вызов инструментов (tool calling), иначе агент не сможет
пользоваться `search_videos`, `index_video` и `search_in_video`.

### Модели для поиска

Нужны **две разные** модели, они выполняют разные задачи и не заменяют друг друга:

| Роль | Модель | Ссылка |
|---|---|---|
| Эмбеддинги (быстрый поиск кандидатов) | `paraphrase-multilingual-MiniLM-L12-v2` | [sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) |
| Реранкер (точный порядок фрагментов) | `Qwen3-Reranker-0.6B` | [Qwen/Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) |

Скачать обе в `models/`:

```bash
uv run hf download sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 \
  --local-dir models/paraphrase-multilingual-MiniLM-L12-v2

uv run hf download Qwen/Qwen3-Reranker-0.6B \
  --local-dir models/qwen3-reranker-0.6b
```

`hf` входит в `huggingface_hub`, который уже установлен как зависимость
`sentence-transformers`. Если виртуальное окружение активировано, `uv run` можно опустить.
Если в окружении выставлен `HF_HUB_OFFLINE=1`, для скачивания временно выполните
`HF_HUB_OFFLINE=0 uv run hf download ...`.

Структура должна получиться такой:

```
models/
├── paraphrase-multilingual-MiniLM-L12-v2/
└── qwen3-reranker-0.6b/
```

Вместо локального пути можно указать Hugging Face repo id
(например, `Qwen/Qwen3-Reranker-0.6B`) и поставить `HF_HUB_OFFLINE=0` — тогда модель
будет скачана автоматически при первом запуске.

Для запросов к YouTube, которым нужна авторизация (например, для `yt-dlp`), положите
`cookies.txt` в корень проекта или укажите путь в `COOKIES_FILE`. Файлы `.env` и
`cookies*.txt` исключены из git.

## Запуск

1. Запустите LM Studio и включите локальный сервер.
2. Проверьте инструменты:

   ```bash
   uv run python test_common.py
   ```

3. Запустите веб-интерфейс:

   ```bash
   uv run streamlit run app_web.py
   ```

## Цикл обучения

Базовая модель `unsloth/Qwen3-4B-bnb-4bit` скачивается с Hugging Face автоматически при
первом запуске `smoke_test.py`, `train_dpo.py` или `export_gguf.py`. Результаты обучения
создаются локально и в git не попадают:

- `lora_model/` — LoRA-адаптер;
- `outputs/` — чекпоинты тренера;
- `model_gguf/` — итоговый `.gguf` для LM Studio.

```bash
# 1. Собрать траектории по промптам (по умолчанию 105 промптов, 1 роллаут)
uv run python collect_dataset.py

# 2. Построить DPO-пары
uv run python build_dpo_pairs.py

# 3. Проверить, что обучение помещается в VRAM
uv run python smoke_test.py

# 4. Обучить LoRA-адаптер
uv run python train_dpo.py

# 5. Проверить дообученную модель
uv run python test_trained_model.py

# 6. Экспортировать в GGUF
uv run python export_gguf.py
```

После экспорта `.gguf`-файл из `model_gguf/` можно загрузить в LM Studio. Собранные данные
имеют промежуточный формат:

- `dataset/trajectories_raw.jsonl` — все роллауты с признаком валидности;
- `dataset/trajectories_validated.jsonl` — только траектории с `index_video` и `search_in_video`;
- `dataset/dpo_pairs.jsonl` — пары `prompt` / `chosen` / `rejected` для DPO.

## Лицензия

Проект распространяется под лицензией [MIT](LICENSE).

