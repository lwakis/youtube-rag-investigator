"""Список сохранённых диалогов и их отображение для Streamlit-интерфейса.

Источник истории — SQLite-чекпоинтер LangGraph. Отдельная таблица метаданных не
нужна: заголовок берём из первого вопроса пользователя, а свежесть — из времени
последнего чекпоинта треда.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Any, Sequence

TITLE_LIMIT = 60


@dataclass(frozen=True)
class DialogSummary:
    """Краткие данные диалога для сайдбара."""

    thread_id: str
    title: str
    updated_at: str
    message_count: int


def _thread_config(thread_id: str, checkpoint_id: str | None = None) -> dict:
    configurable: dict[str, str] = {
        "thread_id": thread_id,
        "checkpoint_ns": "",
    }
    if checkpoint_id:
        configurable["checkpoint_id"] = checkpoint_id
    return {"configurable": configurable}


def _message_text(message: object) -> str:
    return str(getattr(message, "content", "") or "").strip()


def dialog_title(messages: Sequence[object], limit: int = TITLE_LIMIT) -> str:
    """Заголовок диалога по первому вопросу пользователя."""
    for message in messages:
        if getattr(message, "type", None) != "human":
            continue
        text = " ".join(_message_text(message).split())
        if text:
            return text[:limit] + ("…" if len(text) > limit else "")
    return "Новый диалог"


def extract_dialog_messages(messages: Sequence[object]) -> list[dict[str, str]]:
    """Оставляет только сообщения пользователя и финальные ответы ассистента.

    Служебные шаги (вызовы инструментов, их результаты, промежуточные AI-сообщения
    с ``tool_calls``) в чате не показываем.
    """
    result: list[dict[str, str]] = []
    for message in messages:
        content = _message_text(message)
        if not content:
            continue
        message_type = getattr(message, "type", None)
        if message_type == "human":
            result.append({"role": "user", "content": content})
        elif message_type == "ai" and not getattr(message, "tool_calls", None):
            result.append({"role": "assistant", "content": content})
    return result


def thread_messages(checkpointer: Any, thread_id: str) -> list[Any]:
    """Возвращает последние сообщения треда из SQLite-чекпоинтера."""
    with checkpointer.lock:
        rows = checkpointer.conn.execute(
            "SELECT checkpoint_id FROM checkpoints "
            "WHERE thread_id = ? AND checkpoint_ns = '' "
            "ORDER BY checkpoint_id DESC LIMIT 1",
            (thread_id,),
        ).fetchall()
    if not rows:
        return []
    saved = checkpointer.get_tuple(_thread_config(thread_id, rows[0][0]))
    if saved is None:
        return []
    values = saved.checkpoint.get("channel_values") or {}
    return list(values.get("messages", []))


def list_dialogs(checkpointer: Any, limit: int = 100) -> list[DialogSummary]:
    """Возвращает сохранённые диалоги, свежие сверху."""
    try:
        with checkpointer.lock:
            rows = checkpointer.conn.execute(
                "SELECT thread_id, MAX(checkpoint_id) "
                "FROM checkpoints WHERE checkpoint_ns = '' "
                "GROUP BY thread_id "
                "ORDER BY MAX(checkpoint_id) DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
    except sqlite3.OperationalError:
        # До первого запуска графа таблиц чекпоинтера может ещё не быть.
        return []

    dialogs: list[DialogSummary] = []
    for thread_id, checkpoint_id in rows:
        saved = checkpointer.get_tuple(_thread_config(thread_id, checkpoint_id))
        if saved is None:
            continue
        checkpoint = saved.checkpoint
        messages = list((checkpoint.get("channel_values") or {}).get("messages", []))
        if not messages:
            continue
        dialogs.append(
            DialogSummary(
                thread_id=str(thread_id),
                title=dialog_title(messages),
                updated_at=str(checkpoint.get("ts") or ""),
                message_count=len(extract_dialog_messages(messages)),
            )
        )
    return dialogs


def load_dialog_messages(app: Any, thread_id: str) -> list[Any]:
    """Загружает сообщения выбранного треда через скомпилированный граф."""
    snapshot = app.get_state(_thread_config(thread_id))
    values = getattr(snapshot, "values", None) or {}
    return list(values.get("messages", []))
