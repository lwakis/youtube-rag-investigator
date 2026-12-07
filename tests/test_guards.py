"""Тесты helpers принудительного RAG-пайплайна."""

from types import SimpleNamespace

from langchain_core.messages import AIMessage, ToolMessage

from youtube_rag.agent.guards import (
    extract_indexed_video_id,
    extract_video_id,
    filter_sources,
    first_user_content,
    has_tool_call,
    has_tool_call_after,
    indexed_video_ids,
    indexed_video_id_without_search,
    last_search_in_empty,
    last_tool_failed,
    next_unindexed_video_id,
)


def test_extracts_video_id_from_search_result():
    text = "Найдено видео: 'Tutorial' (ID: dQw4w9WgXcQ)"
    assert extract_video_id(text) == "dQw4w9WgXcQ"


def test_returns_none_without_video_id():
    assert extract_video_id("Видео не найдены.") is None


def test_detects_tool_result():
    messages = [ToolMessage(content="ok", tool_call_id="call_1", name="search_videos")]
    assert has_tool_call(messages, "search_videos") is True
    assert has_tool_call(messages, "index_video") is False


def test_extracts_indexed_video_id_from_tool_call():
    message = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "index_video",
                "args": {"video_id": "dQw4w9WgXcQ"},
                "id": "call_1",
            }
        ],
    )
    assert extract_indexed_video_id([message]) == "dQw4w9WgXcQ"


def test_finds_first_user_message():
    messages = [
        SimpleNamespace(type="system", content="system"),
        SimpleNamespace(type="human", content="вопрос"),
    ]
    assert first_user_content(messages) == "вопрос"


def test_search_in_video_must_come_after_indexing():
    messages = [
        ToolMessage(content="ok", tool_call_id="1", name="search_in_video"),
        ToolMessage(content="ok", tool_call_id="2", name="index_video"),
    ]
    assert has_tool_call_after(messages, "search_in_video", "index_video") is False

    messages.append(ToolMessage(content="ok", tool_call_id="3", name="search_in_video"))
    assert has_tool_call_after(messages, "search_in_video", "index_video") is True


def test_next_unindexed_video_skips_failed_one():
    messages = [
        ToolMessage(
            content="Найдено видео: 'A' (ID: aaaaaaaaaaa), 'B' (ID: bbbbbbbbbbb)",
            tool_call_id="1",
            name="search_videos",
        ),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "index_video",
                    "args": {"video_id": "aaaaaaaaaaa"},
                    "id": "2",
                }
            ],
        ),
        ToolMessage(
            content="Ошибка получения транскрипта (TranscriptsDisabledError)",
            tool_call_id="2",
            name="index_video",
        ),
    ]
    assert last_tool_failed(messages, "index_video") is True
    assert next_unindexed_video_id(messages) == "bbbbbbbbbbb"


def test_no_next_video_when_all_attempted():
    messages = [
        ToolMessage(
            content="Найдено видео: 'A' (ID: aaaaaaaaaaa)",
            tool_call_id="1",
            name="search_videos",
        ),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "index_video",
                    "args": {"video_id": "aaaaaaaaaaa"},
                    "id": "2",
                }
            ],
        ),
    ]
    assert next_unindexed_video_id(messages) is None


def test_finds_indexed_video_without_search():
    messages = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "index_video",
                    "args": {"video_id": "aaaaaaaaaaa"},
                    "id": "1",
                }
            ],
        ),
        ToolMessage(
            content="Успех! Видео aaaaaaaaaaa проиндексировано.",
            tool_call_id="1",
            name="index_video",
        ),
    ]
    assert indexed_video_id_without_search(messages) == "aaaaaaaaaaa"

    messages.append(
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_in_video",
                    "args": {"video_id": "aaaaaaaaaaa", "query": "вопрос"},
                    "id": "2",
                }
            ],
        )
    )
    messages.append(
        ToolMessage(
            content="Найденные фрагменты (отфильтровано аналитиком):\nтекст",
            tool_call_id="2",
            name="search_in_video",
        )
    )
    assert indexed_video_id_without_search(messages) is None


def test_filters_sources_to_indexed_videos():
    sources = ["aaaaaaaaaaa", "bbbbbbbbbbb", "aaaaaaaaaaa", "ccccccccccc"]
    assert filter_sources(sources, {"aaaaaaaaaaa", "ccccccccccc"}) == [
        "aaaaaaaaaaa",
        "ccccccccccc",
    ]


def test_tracks_successfully_indexed_videos():
    messages = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "index_video",
                    "args": {"video_id": "aaaaaaaaaaa"},
                    "id": "1",
                }
            ],
        ),
        ToolMessage(
            content="Успех! Видео aaaaaaaaaaa проиндексировано.",
            tool_call_id="1",
            name="index_video",
        ),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "index_video",
                    "args": {"video_id": "bbbbbbbbbbb"},
                    "id": "2",
                }
            ],
        ),
        ToolMessage(
            content="Ошибка получения транскрипта (TranscriptsDisabledError)",
            tool_call_id="2",
            name="index_video",
        ),
    ]
    assert indexed_video_ids(messages) == {"aaaaaaaaaaa"}


def test_detects_empty_search_in_video():
    empty = ToolMessage(
        content="Найденные фрагменты (отфильтровано аналитиком):\n",
        tool_call_id="1",
        name="search_in_video",
    )
    assert last_search_in_empty([empty]) is True

    filled = ToolMessage(
        content="Найденные фрагменты (отфильтровано аналитиком):\nтекст",
        tool_call_id="2",
        name="search_in_video",
    )
    assert last_search_in_empty([filled]) is False

    not_indexed = ToolMessage(
        content="Видео aaaaaaaaaaa ещё не проиндексировано.",
        tool_call_id="3",
        name="search_in_video",
    )
    assert last_search_in_empty([not_indexed]) is True
