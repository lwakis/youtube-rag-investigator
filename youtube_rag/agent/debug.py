"""Отладочные помощники для графа LangGraph."""

from langchain_core.messages import BaseMessage


def print_state_snapshot(app, config, title: str) -> None:
    """Печатает краткий снимок состояния графа — удобно при отладке."""
    snapshot = app.get_state(config)
    messages: list[BaseMessage] = (snapshot.values or {}).get("messages", [])
    print(f"\n=== {title} | state snapshot ===")
    print(f"messages: {len(messages)} total")
    for message in messages:
        role = type(message).__name__
        preview = str(getattr(message, "content", ""))[:120].replace("\n", " ")
        print(f"  {role}: {preview}")
