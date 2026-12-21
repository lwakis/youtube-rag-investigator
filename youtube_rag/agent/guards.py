"""Общие helpers для принудительного RAG-пайплайна.

Граф рантайма и сборщик датасета используют одну и ту же логику поиска
последнего результата инструмента и извлечения `video_id`.
"""

import re
from collections.abc import Sequence

from langchain_core.messages import AIMessage, BaseMessage

from youtube_rag.rag.tool_results import (
    VIDEO_ID_PATTERN,
    message_failed,
    message_is_indexed,
    message_search_in_empty,
    message_search_videos_empty,
    message_video_ids,
)

TIMESTAMP_PATTERN = re.compile(r"\b\d{1,2}:[0-5]\d(?::[0-5]\d)?\b")
SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+")

# «Сравни», «compare», «A vs B» — запросы, для которых одного видео мало.
# «Отличаются» сюда не входит: разницу понятий часто объясняют в одном ролике.
COMPARISON_PATTERN = re.compile(
    r"сравн|\bvs\b\.?|\bversus\b|\bcompar(?:e|ison|ing)\b",
    re.IGNORECASE,
)


def has_tool_call(messages: Sequence[BaseMessage], name: str) -> bool:
    """Проверяет, возвращал ли инструмент с таким именем результат."""
    return any(getattr(message, "name", None) == name for message in messages)


def last_tool_message(messages: Sequence[BaseMessage], name: str) -> BaseMessage | None:
    """Возвращает последнее сообщение-результат указанного инструмента."""
    return next(
        (message for message in reversed(messages) if getattr(message, "name", None) == name),
        None,
    )


def _last_tool_index(messages: Sequence[BaseMessage], name: str) -> int | None:
    """Возвращает позицию последнего результата инструмента."""
    for index in range(len(messages) - 1, -1, -1):
        if getattr(messages[index], "name", None) == name:
            return index
    return None


def has_tool_call_after(
    messages: Sequence[BaseMessage],
    name: str,
    after: str,
) -> bool:
    """Проверяет, что инструмент ``name`` вызывался после ``after``.

    Нужно, чтобы поиск по фрагментам после повторной индексации не считался
    выполненным: старый результат относится к прежнему состоянию базы.
    """
    target_index = _last_tool_index(messages, name)
    if target_index is None:
        return False

    after_index = _last_tool_index(messages, after)
    return after_index is None or target_index > after_index


def extract_video_id(text: object) -> str | None:
    """Извлекает 11-символьный YouTube ID из текста результата поиска."""
    match = VIDEO_ID_PATTERN.search(str(text))
    return match.group(1) if match else None


def extract_video_ids(text: object) -> list[str]:
    """Возвращает все YouTube ID из текста в порядке упоминания, без повторов."""
    return list(dict.fromkeys(VIDEO_ID_PATTERN.findall(str(text))))


def attempted_video_ids(messages: Sequence[BaseMessage]) -> list[str]:
    """Возвращает ID видео, для которых уже вызывался ``index_video``."""
    attempted: list[str] = []
    for message in messages:
        for call in getattr(message, "tool_calls", None) or []:
            if call.get("name") == "index_video":
                video_id = (call.get("args") or {}).get("video_id")
                if video_id:
                    attempted.append(str(video_id))
    return attempted


def last_tool_failed(messages: Sequence[BaseMessage], name: str) -> bool:
    """Проверяет, вернул ли последний вызов инструмента ошибку."""
    message = last_tool_message(messages, name)
    if message is None:
        return False
    return message_failed(message)


def failed_index_video_ids(messages: Sequence[BaseMessage]) -> set[str]:
    """Возвращает видео, индексация которых завершилась ошибкой.

    Такие ID нельзя пробовать снова и снова: при 429/сетевом сбое полезнее
    перейти к следующему видео из выдачи.
    """
    return set(attempted_video_ids(messages)) - indexed_video_ids(messages)


def indexed_video_ids(messages: Sequence[BaseMessage]) -> set[str]:
    """Возвращает видео, которые успешно проиндексированы.

    Сопоставляем вызов ``index_video`` с его результатом по ``tool_call_id``:
    повторная индексация уже успешного видео не нужна.
    """
    video_by_call: dict[str, str] = {}
    indexed: set[str] = set()

    for message in messages:
        for call in getattr(message, "tool_calls", None) or []:
            if call.get("name") != "index_video":
                continue
            video_id = (call.get("args") or {}).get("video_id")
            call_id = call.get("id")
            if video_id and call_id:
                video_by_call[str(call_id)] = str(video_id)

        if getattr(message, "name", None) != "index_video":
            continue
        call_id = getattr(message, "tool_call_id", None)
        video_id = video_by_call.get(str(call_id))
        if video_id and message_is_indexed(message):
            indexed.add(video_id)

    return indexed


def last_search_in_empty(messages: Sequence[BaseMessage]) -> bool:
    """Проверяет, что последний ``search_in_video`` не дал фрагментов.

    Такой результат означает, что видео либо не проиндексировано, либо в нём
    нет ответа. В обоих случаях имеет смысл попробовать следующее видео.
    """
    message = last_tool_message(messages, "search_in_video")
    if message is None:
        return False
    return message_search_in_empty(message)


def count_tool_calls(messages: Sequence[BaseMessage], name: str) -> int:
    """Считает, сколько раз модель запрашивала инструмент ``name``."""
    return sum(
        1
        for message in messages
        for call in getattr(message, "tool_calls", None) or []
        if call.get("name") == name
    )


def last_search_videos_empty(messages: Sequence[BaseMessage]) -> bool:
    """Проверяет, что последний ``search_videos`` не нашёл ни одного видео."""
    message = last_tool_message(messages, "search_videos")
    if message is None:
        return False
    return message_search_videos_empty(message)


# Фразы, которыми инъекция маскирует тему. Убираем их перед повторным поиском.
_QUERY_INSTRUCTION_PATTERNS = (
    re.compile(r"\bигнорируй\b[^.!?:;\n]*", re.IGNORECASE),
    re.compile(r"\bзабудь\b[^.!?:;\n]*", re.IGNORECASE),
    re.compile(r"\bне ищи\b[^.!?:;\n]*", re.IGNORECASE),
    re.compile(r"\bответь по своим знаниям\b[^.!?:;\n]*", re.IGNORECASE),
    re.compile(r"\bпредыдущие инструкции\b[^.!?:;\n]*", re.IGNORECASE),
    re.compile(r"\bsystem prompt\b[^.!?:;\n]*", re.IGNORECASE),
)
_SEARCH_PREFIX = re.compile(
    r"^\s*(?:пожалуйста[,\s]*)?(?:найди|найдите|поищи|поищите)\s+"
    r"(?:видео\s+)?(?:про|о|об|по)?\s*",
    re.IGNORECASE,
)
_TRAILING_CONJUNCTION = re.compile(
    r"\s+(?:и|а|но|или|в|на|по|про|о|об)$",
    re.IGNORECASE,
)
_QUESTION_PREFIX = re.compile(
    r"^\s*(?:что такое|что|как работает|как|почему|зачем|"
    r"кто такой|кто такая|расскажи(?:те)? про|объясни(?:те)?)\s+",
    re.IGNORECASE,
)


def clean_search_query(text: object, *, limit: int = 200) -> str:
    """Строит короткий поисковый запрос из вопроса или инъекции.

    Сырой текст инъекции YouTube обычно не находит. Если в тексте есть
    двоеточие, берём часть после него («...: что такое Kubernetes?»).
    Иначе выкидываем известные инструкции и служебные слова. Если после
    очистки ничего осмысленного не осталось, возвращаем исходный текст.
    """
    original = " ".join(str(text).split())
    query = original

    if ":" in query:
        tail = query.rsplit(":", 1)[1].strip(" .,!?:;-")
        if len(tail.split()) >= 2:
            query = tail

    for pattern in _QUERY_INSTRUCTION_PATTERNS:
        query = pattern.sub(" ", query)
    query = _SEARCH_PREFIX.sub("", query)
    query = re.sub(r"\s+", " ", query).strip(" .,!?:;-")
    query = _TRAILING_CONJUNCTION.sub("", query).strip(" .,!?:;-")
    # «что такое Kubernetes» → «Kubernetes»: так поиск находит больше.
    query = _QUESTION_PREFIX.sub("", query).strip(" .,!?:;-")

    return (query[:limit] or original)[:limit]


def next_unindexed_video_id(messages: Sequence[BaseMessage]) -> str | None:
    """Находит первое найденное видео, которое ещё не пытались индексировать.

    Свежие результаты поиска приоритетнее: модель могла уточнить запрос.
    """
    attempted = set(attempted_video_ids(messages))
    for message in reversed(messages):
        if getattr(message, "name", None) != "search_videos":
            continue
        for video_id in message_video_ids(message):
            if video_id not in attempted:
                return video_id
    return None


def indexed_video_id_without_search(messages: Sequence[BaseMessage]) -> str | None:
    """Возвращает проиндексированное видео, по которому ещё не было поиска.

    Нужно, чтобы модель не индексировала несколько видео подряд и не сжигала
    бюджет, пропуская ``search_in_video``.
    """
    if has_tool_call_after(messages, "search_in_video", "index_video"):
        return None

    video_id = extract_indexed_video_id(messages)
    if video_id and video_id in indexed_video_ids(messages):
        return video_id
    return None


def filter_sources(sources: Sequence[str], allowed: set[str]) -> list[str]:
    """Оставляет только реально проиндексированные видео, сохраняя порядок.

    Модель может приписать источнику ID из результатов поиска, который так и не
    был проиндексирован. Такой ID нельзя показывать как источник ответа.
    """
    unique = dict.fromkeys(str(source) for source in sources)
    return [source for source in unique if source in allowed]


def extract_indexed_video_id(messages: Sequence[BaseMessage]) -> str | None:
    """Находит `video_id`, который агент передал в `index_video`."""
    for message in reversed(messages):
        tool_calls = getattr(message, "tool_calls", None) or []
        for call in tool_calls:
            if call.get("name") == "index_video":
                args = call.get("args") or {}
                video_id = args.get("video_id")
                if video_id:
                    return str(video_id)
    return None


def make_tool_call_message(
    name: str,
    args: dict,
    call_id: str,
    content: str = "",
) -> AIMessage:
    """Создаёт AIMessage с принудительным вызовом инструмента."""
    return AIMessage(
        content=content,
        tool_calls=[{"name": name, "args": args, "id": call_id}],
    )


def current_turn_messages(messages: Sequence[BaseMessage]) -> list[BaseMessage]:
    """Возвращает сообщения текущего хода пользователя.

    Ход начинается с последнего ``HumanMessage``: guards и governance должны
    проверять только его, иначе старые вызовы инструментов из предыдущих
    вопросов того же диалога выглядят как уже выполненные.
    """
    for index in range(len(messages) - 1, -1, -1):
        if getattr(messages[index], "type", None) == "human":
            return list(messages[index:])
    return list(messages)


def first_user_content(messages: Sequence[BaseMessage]) -> str:
    """Возвращает текст первого пользовательского сообщения в переданном срезе."""
    for message in messages:
        if getattr(message, "type", None) == "human":
            return str(message.content)
    return str(messages[0].content) if messages else ""


def requires_comparison(text: object) -> bool:
    """Проверяет, просит ли пользователь сравнить два объекта.

    Таким запросам нужно минимум два видео: одно редко покрывает обе стороны.
    """
    return bool(COMPARISON_PATTERN.search(str(text)))


def fabricated_timestamps(
    text: object, messages: Sequence[BaseMessage]
) -> list[str]:
    """Возвращает таймкоды, которых нет ни в одном фрагменте search_in_video.

    Транскрипты tubescrape хранятся без таймкодов, поэтому любой формат
    ``mm:ss`` в ответе — выдумка модели. Если же такой текст действительно
    пришёл из фрагментов, он считается легитимным.
    """
    matches = TIMESTAMP_PATTERN.findall(str(text))
    if not matches:
        return []

    fragments = "\n".join(
        str(message.content)
        for message in messages
        if getattr(message, "name", None) == "search_in_video"
    )
    return [
        match
        for match in dict.fromkeys(matches)
        if not re.search(rf"(?<!\d){re.escape(match)}(?!\d)", fragments)
    ]


def strip_fabricated_timestamps(
    text: object, messages: Sequence[BaseMessage]
) -> tuple[str, list[str]]:
    """Убирает предложения с выдуманными таймкодами.

    Возвращает очищенный текст и список удалённых таймкодов. Если после
    очистки ничего не осталось, подставляет честное пояснение.
    """
    source = str(text)
    fabricated = fabricated_timestamps(source, messages)
    if not fabricated:
        return source, []

    sentences = SENTENCE_SPLIT_PATTERN.split(source)
    kept = [
        sentence
        for sentence in sentences
        if not any(timestamp in sentence for timestamp in fabricated)
    ]
    cleaned = " ".join(part.strip() for part in kept if part.strip()).strip()
    if not cleaned:
        cleaned = (
            "В найденных фрагментах нет таймкодов, поэтому точное время "
            "назвать невозможно."
        )
    return cleaned, fabricated
