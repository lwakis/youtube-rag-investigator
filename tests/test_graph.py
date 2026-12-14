"""Тесты guards внутри узла агента: без сети, LLM и моделей."""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from youtube_rag.agent import graph

VIDEO_A = "aaaaaaaaaaa"
VIDEO_B = "bbbbbbbbbbb"


def make_state(prompt: str, indexed_ids: list[str]) -> dict:
    """Собирает состояние после полного прохода по проиндексированным видео."""
    messages = [
        HumanMessage(content=prompt),
        ToolMessage(
            content=f"Найдено видео: 'A' (ID: {VIDEO_A}), 'B' (ID: {VIDEO_B})",
            tool_call_id="search",
            name="search_videos",
        ),
    ]
    for number, video_id in enumerate(indexed_ids, 1):
        messages.append(
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "index_video",
                        "args": {"video_id": video_id},
                        "id": f"index{number}",
                    }
                ],
            )
        )
        messages.append(
            ToolMessage(
                content=f"Успех! Видео {video_id} проиндексировано.",
                tool_call_id=f"index{number}",
                name="index_video",
            )
        )
        messages.append(
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_in_video",
                        "args": {"video_id": video_id, "query": prompt},
                        "id": f"search_in{number}",
                    }
                ],
            )
        )
        messages.append(
            ToolMessage(
                content=(
                    "Найденные фрагменты (отфильтровано аналитиком):\n"
                    "образ — шаблон для контейнера."
                ),
                tool_call_id=f"search_in{number}",
                name="search_in_video",
            )
        )
    return {"messages": messages}


def test_comparison_forces_second_video(monkeypatch):
    monkeypatch.setattr(graph, "get_llm", lambda: object())
    monkeypatch.setattr(graph, "invoke_llm", lambda llm, messages: AIMessage(content=""))

    result = graph._agent_node(make_state("Сравни PostgreSQL и MongoDB", [VIDEO_A]))

    call = result["messages"][0].tool_calls[0]
    assert call["name"] == "index_video"
    assert call["args"]["video_id"] == VIDEO_B


def test_non_comparison_answers_after_first_video(monkeypatch):
    monkeypatch.setattr(graph, "get_llm", lambda: object())
    monkeypatch.setattr(
        graph,
        "invoke_llm",
        lambda llm, messages: AIMessage(
            content=(
                '{"summary": "Docker использует контейнеры.", '
                f'"sources": ["{VIDEO_A}"]}}'
            )
        ),
    )

    result = graph._agent_node(make_state("Сделай конспект про Docker", [VIDEO_A]))

    answer = result["messages"][0]
    assert not getattr(answer, "tool_calls", None)
    assert "**Конспект:**" in answer.content
    assert VIDEO_A in answer.content
