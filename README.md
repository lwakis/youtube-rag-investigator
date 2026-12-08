# YouTube RAG Investigator

RAG-агент, который отвечает на вопросы **только на основе транскриптов YouTube-видео**.
Агент сам ищет видео, вытаскивает транскрипт, режет его на фрагменты, складывает в векторную
базу и отвечает, опираясь на найденные фрагменты, а не на внутренние знания модели.

Дополнительно проект содержит цикл дообучения небольшой LLM (Qwen3-4B) под эту задачу:
сбор траекторий, построение DPO-пар, DPO-обучение LoRA-адаптера и экспорт в GGUF.

## Возможности

- **Строго последовательный RAG-пайплайн.** Модель не может проиндексировать несколько
  видео за один шаг или выдать ответ, пропустив поиск по фрагментам: граф сам подставляет
  недостающий вызов инструмента.
- **Несколько видео на один вопрос.** Агент последовательно индексирует и проверяет до
  трёх роликов, переходя к следующему, если у текущего нет субтитров или релевантных
  фрагментов.
- **Вероятности вместо сырых логитов.** `Qwen3-Reranker` отдаёт logit-разницу «yes/no»;
  реранкер переводит её в вероятность через sigmoid и по умолчанию только сортирует
  фрагменты, не отбрасывая их по нулевому порогу.
- **Честные источники.** В `sources` попадают только видео, которые реально были
  проиндексированы, а не все результаты поиска.
- **Прозрачный UI.** Streamlit показывает шаги агента, аргументы инструментов и начало
  их ответа, а финальный текст выводит с эффектом печати.
- **Диагностика.** Отдельные скрипты проверяют LLM/RAG, транскрипты, cookies и
  установленные библиотеки без запуска всего приложения.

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
 search_in_video ─► Bi-Encoder достаёт VECTOR_SEARCH_K кандидатов
        │            Cross-Encoder считает вероятности релевантности
        │            и оставляет лучшие RERANKER_TOP_K фрагментов
        ▼
 финальный ответ на русском по найденным фрагментам
```

`VECTOR_SEARCH_K`, `RERANKER_TOP_K` и `CHUNK_SIZE` / `CHUNK_OVERLAP` задаются в `.env`.
Для длинных списков («топ-10») имеет смысл увеличить охват, например
`VECTOR_SEARCH_K=20` и `RERANKER_TOP_K=8`.

Финальный ответ проходит Pydantic-валидацию (`youtube_rag/agent/schemas.py`): модель
обязана вернуть JSON с полями `summary` и `sources`. Это упрощает вывод в UI и не даёт
агенту «забыть» источники. Список `sources` дополнительно фильтруется: в него попадают
только видео, которые реально были проиндексированы, а не все результаты поиска.

`Qwen3-Reranker` возвращает разницу логитов токенов «yes» и «no», а не вероятность.
`youtube_rag/rag/reranker.py` переводит её в вероятность через sigmoid и по умолчанию
не отсекает фрагменты, а только сортирует: иначе осмысленный кусок с отрицательным
логитом ошибочно считался бы мусором. Жёсткий порог можно включить через
`RERANKER_THRESHOLD` (0..1); если его не прошёл никто, возвращаются лучшие кандидаты.

### Инструменты агента

| Инструмент | Назначение |
|---|---|
| `search_videos(query)` | Поиск видео на YouTube через `yt-dlp` |
| `index_video(video_id)` | Загрузка транскрипта и индексация в ChromaDB |
| `search_in_video(video_id, query)` | Семантический поиск по видео с переранжированием |

### Защиты (guards) и governance

В `youtube_rag/agent/graph.py` и `youtube_rag/training/collect.py` есть принудительный
RAG-пайплайн: если модель пытается пропустить шаг или сразу выдать ответ, граф сам
подставляет нужный вызов инструмента. Общие helpers вынесены в
`youtube_rag/agent/guards.py`. Это делает поведение агента детерминированным даже на
слабых моделях.

`youtube_rag/agent/governance.py` ограничивает число вызовов инструментов за один вопрос
(всего 8, до 3 индексаций и до 3 поисков внутри видео). При исчерпании бюджета агент обязан
дать финальный ответ по уже собранной информации.

Инструменты вызываются по одному за шаг, но сами шаги повторяются: для вопроса-сравнения
агент может последовательно проиндексировать и проверить несколько видео. Конкретные
правила:

- если модель запросила несколько инструментов сразу, выполняется только первый;
- нельзя индексировать следующее видео, пока не выполнен `search_in_video` по текущему;
- `search_in_video` по ещё не проиндексированному видео заменяется на `index_video`;
- если индексация упала (нет субтитров, капча, 429) или поиск не дал фрагментов, граф
  пробует следующее видео из результатов поиска;
- перед финальным ответом модель обязана вернуть валидный JSON, а `sources` фильтруются
  до реально проиндексированных видео.

## Структура проекта

```text
youtube_rag/
├── config.py              # модели, провайдер LLM и пути
├── agent/
│   ├── graph.py           # граф LangGraph и Pydantic-валидация
│   ├── llm.py             # фабрика OpenAI-совместимого клиента
│   ├── prompts.py         # системные промпты и формат финального ответа
│   ├── guards.py          # принудительный RAG-пайплайн
│   ├── governance.py      # лимиты вызовов инструментов
│   ├── schemas.py         # контракт финального ответа
│   └── debug.py           # снимок состояния графа
├── rag/
│   ├── embeddings.py      # ленивая загрузка Bi-Encoder
│   ├── store.py           # ленивая инициализация ChromaDB
│   ├── reranker.py        # ленивая загрузка Cross-Encoder
│   └── tools.py           # search_videos, index_video, search_in_video
├── training/
│   ├── collect.py         # сбор траекторий
│   ├── build_pairs.py     # построение DPO-пар
│   ├── dpo.py             # DPO-обучение LoRA
│   ├── export_gguf.py     # экспорт в GGUF
│   └── smoke.py           # проверка обучения в 8 ГБ VRAM
├── ui/
│   └── app.py             # чат, статус шагов и эффект печати
└── utils/
    ├── cookies.py         # cookies.txt для tubescrape
    └── paths.py           # безопасная работа с путями

scripts/                   # ручные проверки, не собираются pytest
├── check_common.py
├── check_trained_model.py
├── check_transcript.py
└── compare_transcript_libs.py

tests/                     # быстрые unit-тесты без сети и GPU
├── test_build_pairs.py
├── test_config.py
├── test_cookies.py
├── test_governance.py
├── test_llm.py
├── test_reranker.py
├── test_schemas.py
├── test_paths.py
└── test_guards.py

data/prompts.jsonl         # 105 промптов для сбора датасета
app_web.py                 # точка входа Streamlit
```

| Компонент | Описание |
|---|---|
| `agent/graph.py` | Лениво собирает граф и открывает SQLite-чекпоинтер |
| `rag/tools.py` | Инструменты поиска, индексации и RAG-поиска |
| `rag/reranker.py` | Cross-Encoder для переранжирования фрагментов |
| `config.py` | Единая конфигурация, переопределяется через `.env` |
| `training/` | Полный цикл: сбор → пары → DPO → GGUF |
| `scripts/` | Ручные проверки с сетью, LLM и GPU |
| `tests/` | Быстрые тесты, пригодные для CI |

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
- **UI:** Streamlit (чат, статус шагов, эффект печати)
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
| `LLM_TIMEOUT` | `180` | Таймаут одного запроса к LLM, секунд |
| `LLM_MAX_RETRIES` | `2` | Повторы запроса при сетевых сбоях |
| `EMBEDDING_MODEL` | `models/paraphrase-multilingual-MiniLM-L12-v2` | Bi-Encoder для векторного поиска |
| `RERANKER_MODEL` | `models/qwen3-reranker-0.6b` | Cross-Encoder для переранжирования |
| `RERANKER_TOP_K` | `3` | Сколько фрагментов оставить после реранка |
| `RERANKER_THRESHOLD` | `0` | Порог вероятности (0 — не отсекать, только сортировать) |
| `VECTOR_SEARCH_K` | `6` | Сколько кандидатов достаёт Bi-Encoder из Chroma |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `200` | Размер чанка и перекрытие при индексации |
| `CHECKPOINT_DB` | `agent_memory.db` | SQLite-файл истории диалогов |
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

Если сервер выключен, вернул 404 для незагруженной модели или не ответил за
`LLM_TIMEOUT`, агент не падает с трейсбеком: `invoke_llm` переводит ошибку
OpenAI-клиента в понятное сообщение, граф завершает шаг, а Streamlit показывает
статус «Сервер LLM недоступен». Посторонние исключения при этом не скрываются,
чтобы баги в коде не выглядели как недоступный сервер.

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

Для запросов к YouTube, которым нужна авторизация, положите `cookies.txt` в корень проекта
или укажите путь в `COOKIES_FILE`. Файл используется и для поиска (`yt-dlp`), и для
транскриптов (`tubescrape`). `.env` и `cookies*.txt` исключены из git.

## Запуск

1. Запустите LM Studio и включите локальный сервер.
2. Проверьте инструменты:

   ```bash
   uv run python -m scripts.check_common
   ```

3. Запустите веб-интерфейс:

   ```bash
   uv run streamlit run app_web.py
   ```

### Веб-интерфейс

`app_web.py` — тонкий launcher, вся логика лежит в `youtube_rag/ui/app.py`. Каждая сессия
браузера получает свой `thread_id`, поэтому истории диалогов не смешиваются
(SQLite-чекпоинтер). Во время ответа:

- `st.status` показывает шаги агента;
- для каждого вызова инструмента выводятся имя, аргументы и первые 150 символов результата;
- финальный ответ появляется через `st.write_stream` по словам;
- при недоступной LLM статус становится красным («Сервер LLM недоступен»), а не «Готово!»;
- кнопка «Очистить историю» создаёт новый `thread_id`.

Важно: это **эффект печати**, а не потоковая генерация токенов. Граф получает готовый
ответ через `llm.invoke`, а UI анимирует уже сформированный текст. Для настоящего
стриминга нужно переводить `agent_node` на `llm.stream`.

### Если транскрипт не загружается

Проверьте конкретное видео и посмотрите точную ошибку:

```bash
uv run python -m scripts.check_transcript W3Mm889-mGs
```

Скрипт покажет доступные языковые дорожки и тип исключения `tubescrape`
(`TranscriptsDisabledError`, `CaptchaError`, `RateLimitError` и т.д.).

## Тесты

Быстрые тесты не требуют сети, LLM и GPU:

```bash
uv sync --extra dev
uv run pytest
```

Сейчас в наборе **41 тест**: конфигурация, governance, схемы ответа, пути, cookies,
guards принудительного пайплайна, реранкер, построение DPO-пар и деградация при
недоступной LLM. Ручные проверки с реальным LLM и моделями лежат в `scripts/` и
запускаются отдельно — pytest их не собирает.

## Цикл обучения

Базовая модель `unsloth/Qwen3-4B-bnb-4bit` скачивается с Hugging Face автоматически при
первом запуске `smoke`, `dpo` или `export_gguf`. Результаты обучения создаются локально
и в git не попадают:

- `lora_model/` — LoRA-адаптер;
- `outputs/` — чекпоинты тренера;
- `model_gguf/` — итоговый `.gguf` для LM Studio.

```bash
# 1. Собрать траектории по промптам (по умолчанию 105 промптов, 1 роллаут)
uv run python -m youtube_rag.training.collect

# 2. Построить DPO-пары
uv run python -m youtube_rag.training.build_pairs

# 3. Проверить, что обучение помещается в VRAM
uv run python -m youtube_rag.training.smoke

# 4. Обучить LoRA-адаптер
uv run python -m youtube_rag.training.dpo

# 5. Проверить дообученную модель
uv run python -m scripts.check_trained_model

# 6. Экспортировать в GGUF
uv run python -m youtube_rag.training.export_gguf
```

После экспорта `.gguf`-файл из `model_gguf/` можно загрузить в LM Studio. Собранные данные
имеют промежуточный формат:

- `dataset/trajectories_raw.jsonl` — все роллауты с признаком валидности;
- `dataset/trajectories_validated.jsonl` — только траектории с `index_video` и `search_in_video`;
- `dataset/dpo_pairs.jsonl` — пары `prompt` / `chosen` / `rejected` для DPO.

## Лицензия

Проект распространяется под лицензией [MIT](LICENSE).

