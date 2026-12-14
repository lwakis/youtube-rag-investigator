"""Единый текстовый формат финального ответа агента.

Streamlit и eval ожидают ``**Конспект:**`` и ``**Источники:**``. Раньше этот
формат собирался только в успешной ветке графа, поэтому ответы после
исчерпания бюджета инструментов или после неудачного JSON приходили «как есть»
и ломали проверки. Здесь формат собирается в одном месте.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

SUMMARY_MARKER = "**Конспект:**"
SOURCES_MARKER = "**Источники:**"
EMPTY_SUMMARY = "Не удалось сформулировать ответ по собранным фрагментам."

_SOURCES_SECTION = re.compile(r"\*\*Источники:\*\*.*\Z", re.DOTALL)


def _unique_sources(sources: Sequence[str]) -> list[str]:
    """Убирает пустые и повторяющиеся ID, сохраняя порядок."""
    return list(dict.fromkeys(str(source).strip() for source in sources if str(source).strip()))


def format_final_answer(summary: str, sources: Sequence[str]) -> str:
    """Собирает финальный ответ из резюме и списка источников."""
    text = str(summary).strip() or EMPTY_SUMMARY
    unique = _unique_sources(sources)
    sources_line = (
        f"{SOURCES_MARKER} {', '.join(unique)}" if unique else SOURCES_MARKER
    )
    return f"{SUMMARY_MARKER}\n{text}\n\n{sources_line}"


def ensure_final_answer(text: str, sources: Sequence[str]) -> str:
    """Приводит произвольный ответ модели к формату приложения.

    Используется в fallback-ветках, где модель отвечает свободным текстом:
    после исчерпания бюджета инструментов и после повторной ошибки JSON.
    Существующий раздел источников заменяется на реально проиндексированные ID,
    чтобы модель не приписала себе видео из выдачи поиска.
    """
    cleaned = _SOURCES_SECTION.sub("", str(text)).strip()
    if SUMMARY_MARKER not in cleaned:
        cleaned = f"{SUMMARY_MARKER}\n{cleaned or EMPTY_SUMMARY}"

    unique = _unique_sources(sources)
    if unique:
        cleaned = f"{cleaned}\n\n{SOURCES_MARKER} {', '.join(unique)}"
    return cleaned


__all__ = [
    "EMPTY_SUMMARY",
    "SOURCES_MARKER",
    "SUMMARY_MARKER",
    "ensure_final_answer",
    "format_final_answer",
]
