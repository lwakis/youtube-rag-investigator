"""Учёт стоимости LLM-вызовов: количество вызовов и токены.

Eval и UI должны видеть не только время этапов, но и «agentic multiplier»:
сколько LLM-вызовов уходит на один вопрос и сколько токенов они съедают.
``invoke_llm`` фиксирует usage каждого ответа, а ``collect_usage`` собирает
сумму за один запрос или сценарий. ``ContextVar`` привязывает счётчик к
текущему потоку/задаче, поэтому параллельные прогоны не смешиваются.

Модуль не зависит от LangChain: он читает стандартные ``usage_metadata`` и
``response_metadata`` сообщения, а при их отсутствии всё равно считает вызов.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

USAGE_FIELDS = (
    "calls",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "cached_tokens",
)


def _number(value: Any) -> int:
    """Приводит счётчик токенов к неотрицательному int."""
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def empty_usage() -> dict[str, int]:
    """Нулевая сводка usage."""
    return {field: 0 for field in USAGE_FIELDS}


def extract_usage(message: Any | None) -> dict[str, int]:
    """Достаёт usage из ответа LLM.

    Сначала читается стандартный ``usage_metadata`` LangChain, затем fallback
    ``response_metadata["token_usage"]`` (OpenAI-совместимые серверы). Если
    сервер не вернул usage, вызов всё равно учитывается в ``calls``.
    """
    if message is None:
        return {**empty_usage(), "calls": 1}

    usage = getattr(message, "usage_metadata", None)
    if isinstance(usage, Mapping) and usage:
        details = usage.get("input_token_details")
        details = details if isinstance(details, Mapping) else {}
        prompt = _number(usage.get("input_tokens"))
        completion = _number(usage.get("output_tokens"))
        total = _number(usage.get("total_tokens")) or prompt + completion
        return {
            "calls": 1,
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": total,
            "cached_tokens": _number(
                details.get("cache_read", details.get("cached_tokens"))
            ),
        }

    metadata = getattr(message, "response_metadata", None)
    metadata = metadata if isinstance(metadata, Mapping) else {}
    token_usage = metadata.get("token_usage")
    token_usage = token_usage if isinstance(token_usage, Mapping) else {}
    if not token_usage:
        return {**empty_usage(), "calls": 1}

    prompt = _number(token_usage.get("prompt_tokens"))
    completion = _number(token_usage.get("completion_tokens"))
    total = _number(token_usage.get("total_tokens")) or prompt + completion
    prompt_details = token_usage.get("prompt_tokens_details")
    prompt_details = prompt_details if isinstance(prompt_details, Mapping) else {}
    return {
        "calls": 1,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
        "cached_tokens": _number(
            prompt_details.get("cached_tokens", prompt_details.get("cache_read"))
        ),
    }


@dataclass
class UsageTotals:
    """Накопленная стоимость нескольких LLM-вызовов."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0

    def add(self, usage: Mapping[str, int] | None) -> None:
        if not usage:
            self.calls += 1
            return
        for field in USAGE_FIELDS:
            setattr(self, field, getattr(self, field) + _number(usage.get(field)))

    def as_dict(self) -> dict[str, int]:
        return {field: getattr(self, field) for field in USAGE_FIELDS}


_usage_totals: ContextVar[UsageTotals | None] = ContextVar(
    "llm_usage_totals", default=None
)


def record_llm_usage(message: Any | None) -> None:
    """Добавляет usage ответа в активный сбор; вне ``collect_usage`` — no-op."""
    totals = _usage_totals.get()
    if totals is None:
        return
    totals.add(extract_usage(message))


@contextmanager
def collect_usage() -> Iterator[UsageTotals]:
    """Копит вызовы и токены на время одного запроса или сценария."""
    totals = UsageTotals()
    token = _usage_totals.set(totals)
    try:
        yield totals
    finally:
        _usage_totals.reset(token)


def merge_usage(
    target: dict[str, int],
    source: Mapping[str, int] | None,
) -> dict[str, int]:
    """Складывает usage нескольких сценариев в одну сводку."""
    for field in USAGE_FIELDS:
        target[field] = _number(target.get(field)) + _number((source or {}).get(field))
    return target


__all__ = [
    "USAGE_FIELDS",
    "UsageTotals",
    "collect_usage",
    "empty_usage",
    "extract_usage",
    "merge_usage",
    "record_llm_usage",
]
