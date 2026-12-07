"""Общие helpers для принудительного RAG-пайплайна.

Граф рантайма и сборщик датасета используют одну и ту же логику поиска
последнего результата инструмента и извлечения `video_id`.
"""

import re
from collections.abc import Sequence

from langchain_core.messages import AIMessage, BaseMessage

VIDEO_ID_PATTERN = re.compile(r"ID:\s*([a-zA-Z0-9_-]{11})")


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

    text = str(message.content).lower()
    return any(
        marker in text
        for marker in ("ошибка", "недоступ", "disabled", "failed", "error")
    )


def next_unindexed_video_id(messages: Sequence[BaseMessage]) -> str | None:
    """Находит первое найденное видео, которое ещё не пытались индексировать.

    Свежие результаты поиска приоритетнее: модель могла уточнить запрос.
    """
    attempted = set(attempted_video_ids(messages))
    for message in reversed(messages):
        if getattr(message, "name", None) != "search_videos":
            continue
        for video_id in extract_video_ids(message.content):
            if video_id not in attempted:
                return video_id
    return None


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


def first_user_content(messages: Sequence[BaseMessage]) -> str:
    """Возвращает текст первого пользовательского сообщения."""
    for message in messages:
        if getattr(message, "type", None) == "human":
            return str(message.content)
    return str(messages[0].content) if messages else ""
