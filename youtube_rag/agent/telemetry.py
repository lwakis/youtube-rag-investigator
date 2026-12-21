"""Структурированный сбор вмешательств guard'ов во время прогона агента.

Guard'ы в ``graph.py`` печатают понятные строки в лог, но для метрик нужен
машиночитаемый список: сколько раз и из-за чего пришлось вмешаться, какие
вызовы инструментов были принудительными. ``ContextVar`` привязывает события к
текущему потоку/задаче, поэтому параллельные прогоны не смешиваются, а вне
активного сбора вызовы ничего не делают.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

_guard_events: ContextVar[list[dict[str, Any]] | None] = ContextVar(
    "guard_events", default=None
)


def record_guard_event(
    kind: str,
    *,
    detail: str = "",
    tool: str = "",
    forced: bool = False,
) -> None:
    """Добавляет событие в активный сбор; вне ``collect_guard_events`` — no-op.

    ``forced=True`` означает, что guard сам сформировал вызов инструмента
    вместо модели (подменил или добавил шаг). Такие события нужны для метрики
    автономности инструментов и для будущих негативных примеров обучения.
    """
    events = _guard_events.get()
    if events is None:
        return
    events.append(
        {
            "kind": kind,
            "tool": tool,
            "detail": detail,
            "forced": bool(forced),
        }
    )


@contextmanager
def collect_guard_events() -> Iterator[list[dict[str, Any]]]:
    """Копит события guard'ов на время работы графа."""
    events: list[dict[str, Any]] = []
    token = _guard_events.set(events)
    try:
        yield events
    finally:
        _guard_events.reset(token)


__all__ = ["collect_guard_events", "record_guard_event"]
