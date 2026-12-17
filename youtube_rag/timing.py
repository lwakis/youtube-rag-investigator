"""Сбор длительности этапов пайплайна.

Тайминг нужен eval-прогону: по нему видно, что именно занимает время —
генерация LLM, поиск на YouTube, скачивание и индексация транскрипта,
векторный поиск или реранкер. Модуль не зависит от LangChain и Chroma,
поэтому его можно использовать в инструментах и в вызове LLM.
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from collections.abc import Iterator

# Человекочитаемые названия этапов для отчётов.
STAGE_LABELS = {
    "llm": "LLM",
    "search_videos": "Поиск YouTube",
    "index_video": "Индексация",
    "vector_search": "Векторный поиск",
    "rerank": "Реранкер",
}

_LOCK = threading.Lock()
_SECONDS: dict[str, float] = {}
_CALLS: dict[str, int] = {}


def record(name: str, seconds: float) -> None:
    """Добавляет длительность одного вызова этапа."""
    with _LOCK:
        _SECONDS[name] = _SECONDS.get(name, 0.0) + max(0.0, seconds)
        _CALLS[name] = _CALLS.get(name, 0) + 1


@contextmanager
def stage(name: str) -> Iterator[None]:
    """Замеряет блок кода и записывает его в общий счётчик этапов."""
    started = time.perf_counter()
    try:
        yield
    finally:
        record(name, time.perf_counter() - started)


def reset() -> None:
    """Обнуляет счётчики перед очередным сценарием."""
    with _LOCK:
        _SECONDS.clear()
        _CALLS.clear()


def snapshot() -> dict[str, dict[str, float | int]]:
    """Возвращает накопленные секунды и число вызовов по этапам."""
    with _LOCK:
        return {
            name: {
                "seconds": round(_SECONDS[name], 3),
                "calls": _CALLS[name],
            }
            for name in sorted(_SECONDS)
        }


def merge(
    target: dict[str, dict[str, float | int]],
    source: dict[str, dict[str, float | int]],
) -> dict[str, dict[str, float | int]]:
    """Складывает тайминги нескольких сценариев в одну сводку."""
    for name, values in source.items():
        bucket = target.setdefault(name, {"seconds": 0.0, "calls": 0})
        bucket["seconds"] = round(
            float(bucket.get("seconds", 0.0)) + float(values.get("seconds", 0.0)),
            3,
        )
        bucket["calls"] = int(bucket.get("calls", 0)) + int(values.get("calls", 0))
    return target


__all__ = [
    "STAGE_LABELS",
    "merge",
    "record",
    "reset",
    "snapshot",
    "stage",
]
