"""Тесты списка диалогов и загрузки истории из чекпоинтера."""

import sqlite3
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from youtube_rag.agent.dialogs import (
    dialog_title,
    extract_dialog_messages,
    list_dialogs,
    load_dialog_messages,
    thread_messages,
)


class State(TypedDict):
    messages: Annotated[list, add_messages]


def _make_app(tmp_path):
    connection = sqlite3.connect(tmp_path / "dialogs.db", check_same_thread=False)
    saver = SqliteSaver(connection)
    saver.setup()

    def answer(state):
        last = state["messages"][-1]
        return {"messages": [AIMessage(content=f"Ответ: {last.content}")]}

    workflow = StateGraph(State)
    workflow.add_node("answer", answer)
    workflow.add_edge(START, "answer")
    workflow.add_edge("answer", END)
    return workflow.compile(checkpointer=saver), saver


def test_list_dialogs_reads_titles_and_orders_threads(tmp_path):
    app, saver = _make_app(tmp_path)
    app.invoke(
        {"messages": [HumanMessage(content="Первый вопрос про Docker")]},
        {"configurable": {"thread_id": "thread-1"}},
    )
    app.invoke(
        {"messages": [HumanMessage(content="Второй вопрос про Kubernetes")]},
        {"configurable": {"thread_id": "thread-2"}},
    )

    dialogs = list_dialogs(saver)

    assert {dialog.thread_id for dialog in dialogs} == {"thread-1", "thread-2"}
    by_id = {dialog.thread_id: dialog for dialog in dialogs}
    assert by_id["thread-1"].title == "Первый вопрос про Docker"
    assert by_id["thread-2"].title == "Второй вопрос про Kubernetes"
    assert by_id["thread-1"].message_count == 2
    assert all(dialog.updated_at for dialog in dialogs)


def test_thread_messages_and_load_dialog_messages_return_history(tmp_path):
    app, saver = _make_app(tmp_path)
    config = {"configurable": {"thread_id": "thread-1"}}
    app.invoke(
        {"messages": [HumanMessage(content="Вопрос")]},
        config,
    )

    direct = thread_messages(saver, "thread-1")
    loaded = load_dialog_messages(app, "thread-1")

    assert [type(message).__name__ for message in direct] == [
        "HumanMessage",
        "AIMessage",
    ]
    assert loaded == direct
    assert thread_messages(saver, "missing") == []
    assert load_dialog_messages(app, "missing") == []


def test_dialog_title_is_truncated_and_falls_back():
    long_text = "Очень длинный вопрос " * 10
    assert dialog_title([HumanMessage(content=long_text)], limit=20).endswith("…")
    assert len(dialog_title([HumanMessage(content=long_text)], limit=20)) == 21
    assert dialog_title([]) == "Новый диалог"
    assert dialog_title([AIMessage(content="без вопроса")]) == "Новый диалог"


def test_extract_dialog_messages_hides_service_steps():
    messages = [
        HumanMessage(content="Вопрос"),
        AIMessage(
            content="Ищу видео.",
            tool_calls=[
                {
                    "name": "search_videos",
                    "args": {"query": "Docker"},
                    "id": "call-1",
                }
            ],
        ),
        ToolMessage(content="Найдено видео", tool_call_id="call-1", name="search_videos"),
        AIMessage(content="Готовый ответ."),
    ]

    assert extract_dialog_messages(messages) == [
        {"role": "user", "content": "Вопрос"},
        {"role": "assistant", "content": "Готовый ответ."},
    ]
