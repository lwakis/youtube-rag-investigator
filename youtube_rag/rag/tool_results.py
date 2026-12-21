"""Структурированные статусы результатов инструментов и legacy-разбор текста.

Инструменты возвращают пару ``(content, artifact)``: текст видит LLM, а
структурированный статус — guards, governance и eval. Текстовая эвристика
оставлена только для сообщений без ``artifact``: старые чекпоинты, сохранённые
траектории и unit-тесты, которые собирают ToolMessage вручную.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

STATUS_OK = "ok"
STATUS_EMPTY = "empty"
STATUS_ERROR = "error"
STATUS_UNAVAILABLE = "unavailable"
STATUS_NOT_INDEXED = "not_indexed"

FAILURE_STATUSES = frozenset(
    {STATUS_ERROR, STATUS_UNAVAILABLE, STATUS_NOT_INDEXED}
)

VIDEO_ID_PATTERN = re.compile(r"ID:\s*([a-zA-Z0-9_-]{11})")

# Только для старых ToolMessage без artifact.
_LEGACY_SEARCH_EMPTY_MARKERS = (
    "видео не найдены",
    "видео не найдено",
    "ничего не найдено",
)
_LEGACY_ERROR_MARKERS = (
    "ошибка",
    "недоступ",
    "disabled",
    "failed",
    "error",
)
_LEGACY_EMPTY_SEARCH_IN_MARKER = "не найдено информации"
_LEGACY_FRAGMENTS_MARKER = "фрагменты (отфильтровано аналитиком):"


def make_result(
    content: str,
    status: str,
    **details: Any,
) -> tuple[str, dict[str, Any]]:
    """Собирает результат инструмента для ``content_and_artifact``."""
    artifact: dict[str, Any] = {"status": status}
    artifact.update(details)
    return content, artifact


def artifact_status(artifact: Any) -> str | None:
    """Возвращает статус из artifact, если он задан."""
    if not isinstance(artifact, Mapping):
        return None
    status = artifact.get("status")
    return status if isinstance(status, str) and status else None


def legacy_tool_status(name: str, content: object) -> str | None:
    """Определяет статус по тексту старого ToolMessage без artifact."""
    text = str(content)
    stripped = text.strip()
    lowered = text.lower()
    if not stripped:
        return None
    if name == "search_videos":
        if any(marker in lowered for marker in _LEGACY_SEARCH_EMPTY_MARKERS):
            return STATUS_EMPTY
        if lowered.startswith("ошибка при поиске"):
            return STATUS_ERROR
        return STATUS_OK
    if name == "index_video":
        if "транскрипт недоступен" in lowered:
            return STATUS_UNAVAILABLE
        if any(marker in lowered for marker in _LEGACY_ERROR_MARKERS):
            return STATUS_ERROR
        return STATUS_OK
    if name == "search_in_video":
        if "не проиндексировано" in lowered:
            return STATUS_NOT_INDEXED
        if _LEGACY_EMPTY_SEARCH_IN_MARKER in lowered:
            return STATUS_EMPTY
        if _LEGACY_FRAGMENTS_MARKER in lowered:
            tail = lowered.partition(_LEGACY_FRAGMENTS_MARKER)[2]
            return STATUS_OK if tail.strip() else STATUS_EMPTY
        if any(marker in lowered for marker in _LEGACY_ERROR_MARKERS):
            return STATUS_ERROR
        return STATUS_OK
    return None


def status_for(name: str, content: object, artifact: Any = None) -> str | None:
    """Статус результата: artifact приоритетнее текста."""
    status = artifact_status(artifact)
    if status is not None:
        return status
    return legacy_tool_status(name, content)


def message_status(message: object) -> str | None:
    """Статус результата ToolMessage."""
    return status_for(
        str(getattr(message, "name", "") or ""),
        getattr(message, "content", ""),
        getattr(message, "artifact", None),
    )


def result_video_ids(content: object, artifact: Any = None) -> list[str]:
    """YouTube ID из artifact, а для старых сообщений — из текста."""
    if isinstance(artifact, Mapping):
        raw = artifact.get("video_ids")
        if isinstance(raw, (list, tuple)):
            ids = [str(item) for item in raw if item]
            return list(dict.fromkeys(ids))
    return list(dict.fromkeys(VIDEO_ID_PATTERN.findall(str(content))))


def message_video_ids(message: object) -> list[str]:
    """YouTube ID из результата ToolMessage."""
    return result_video_ids(
        getattr(message, "content", ""),
        getattr(message, "artifact", None),
    )


def message_failed(message: object) -> bool:
    """Завершился ли вызов инструмента ошибкой или недоступностью."""
    return message_status(message) in FAILURE_STATUSES


def message_is_indexed(message: object) -> bool:
    """Успешно ли завершилась индексация видео."""
    return (
        getattr(message, "name", None) == "index_video"
        and message_status(message) == STATUS_OK
    )


def message_search_in_empty(message: object) -> bool:
    """Не дал ли search_in_video фрагментов или видео не проиндексировано."""
    return message_status(message) in {STATUS_EMPTY, STATUS_NOT_INDEXED}


def message_search_videos_empty(message: object) -> bool:
    """Не нашёл ли search_videos ни одного видео."""
    return message_status(message) == STATUS_EMPTY


def message_infra_failure(message: object) -> bool:
    """Является ли ошибка инструмента инфраструктурной, а не логической."""
    name = getattr(message, "name", None)
    status = message_status(message)
    if status == STATUS_ERROR:
        return name in {"search_videos", "index_video", "search_in_video"}
    if status == STATUS_UNAVAILABLE:
        return name == "index_video"
    return False


def tool_result_problem(
    name: str,
    content: object,
    artifact: Any = None,
) -> str | None:
    """Возвращает причину, если результат инструмента пустой или ошибочный."""
    text = str(content).strip()
    if not text:
        return "пустой ответ"
    status = status_for(name, content, artifact)
    if status is None or status == STATUS_OK:
        return None
    if status == STATUS_EMPTY:
        return "пустая выдача" if name == "search_videos" else "пусто"
    if status in FAILURE_STATUSES:
        return "ошибка"
    return None
