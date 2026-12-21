"""Тесты структурированных статусов инструментов и legacy-fallback."""

from langchain_core.messages import AIMessage, ToolMessage

from youtube_rag.agent.guards import (
    failed_index_video_ids,
    indexed_video_ids,
    last_search_in_empty,
    last_search_videos_empty,
    next_unindexed_video_id,
)
from youtube_rag.rag.tool_results import (
    message_failed,
    message_infra_failure,
    message_is_indexed,
    message_search_in_empty,
    message_search_videos_empty,
    message_video_ids,
    tool_result_problem,
)

VIDEO_A = "aaaaaaaaaaa"


def test_artifact_status_has_priority_over_text():
    ok_with_scary_text = ToolMessage(
        content="В транскрипте встретилось слово ошибка и код 429.",
        tool_call_id="1",
        name="index_video",
        artifact={"status": "ok", "video_id": VIDEO_A},
    )
    failed_with_ok_text = ToolMessage(
        content="Успех! Всё хорошо.",
        tool_call_id="2",
        name="index_video",
        artifact={"status": "error", "video_id": VIDEO_A},
    )

    assert message_failed(ok_with_scary_text) is False
    assert message_is_indexed(ok_with_scary_text) is True
    assert tool_result_problem(
        "index_video",
        ok_with_scary_text.content,
        ok_with_scary_text.artifact,
    ) is None

    assert message_failed(failed_with_ok_text) is True
    assert message_is_indexed(failed_with_ok_text) is False
    assert (
        tool_result_problem(
            "index_video",
            failed_with_ok_text.content,
            failed_with_ok_text.artifact,
        )
        == "ошибка"
    )


def test_artifact_video_ids_have_priority_over_text():
    message = ToolMessage(
        content="Найдено видео без ID в тексте",
        tool_call_id="1",
        name="search_videos",
        artifact={"status": "ok", "video_ids": [VIDEO_A]},
    )

    assert message_video_ids(message) == [VIDEO_A]


def test_artifact_empty_statuses():
    search_empty = ToolMessage(
        content="Найдено видео: 'X' (ID: aaaaaaaaaaa)",
        tool_call_id="1",
        name="search_videos",
        artifact={"status": "empty", "video_ids": []},
    )
    search_in_empty = ToolMessage(
        content="Найденные фрагменты (отфильтровано аналитиком):\nтекст",
        tool_call_id="2",
        name="search_in_video",
        artifact={"status": "empty", "video_id": VIDEO_A},
    )
    not_indexed = ToolMessage(
        content="ок",
        tool_call_id="3",
        name="search_in_video",
        artifact={"status": "not_indexed", "video_id": VIDEO_A},
    )

    assert message_search_videos_empty(search_empty) is True
    assert message_search_in_empty(search_in_empty) is True
    assert message_search_in_empty(not_indexed) is True
    assert tool_result_problem(
        "search_videos",
        search_empty.content,
        search_empty.artifact,
    ) == "пустая выдача"
    assert tool_result_problem(
        "search_in_video",
        search_in_empty.content,
        search_in_empty.artifact,
    ) == "пусто"


def test_infra_failure_uses_artifact_status():
    index_unavailable = ToolMessage(
        content="Видео недоступно по другой причине",
        tool_call_id="1",
        name="index_video",
        artifact={"status": "unavailable", "video_id": VIDEO_A},
    )
    search_in_not_indexed = ToolMessage(
        content="Ошибка в тексте фрагмента",
        tool_call_id="2",
        name="search_in_video",
        artifact={"status": "not_indexed", "video_id": VIDEO_A},
    )
    ok_with_scary_text = ToolMessage(
        content="Ошибка при поиске в тексте транскрипта",
        tool_call_id="3",
        name="search_in_video",
        artifact={"status": "ok", "video_id": VIDEO_A},
    )

    assert message_infra_failure(index_unavailable) is True
    assert message_infra_failure(search_in_not_indexed) is False
    assert message_infra_failure(ok_with_scary_text) is False


def test_guards_read_artifact_status_and_video_ids():
    video_b = "bbbbbbbbbbb"
    messages = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_videos",
                    "args": {"query": "Docker"},
                    "id": "search",
                },
                {
                    "name": "index_video",
                    "args": {"video_id": VIDEO_A},
                    "id": "index",
                },
            ],
        ),
        ToolMessage(
            content="Найдено видео без ID",
            tool_call_id="search",
            name="search_videos",
            artifact={"status": "ok", "video_ids": [VIDEO_A, video_b]},
        ),
        ToolMessage(
            content="Успех! Видео проиндексировано.",
            tool_call_id="index",
            name="index_video",
            artifact={"status": "error", "video_id": VIDEO_A},
        ),
        ToolMessage(
            content="Найденные фрагменты (отфильтровано аналитиком):\nтекст",
            tool_call_id="search_in",
            name="search_in_video",
            artifact={"status": "empty", "video_id": VIDEO_A},
        ),
    ]

    assert indexed_video_ids(messages) == set()
    assert failed_index_video_ids(messages) == {VIDEO_A}
    assert next_unindexed_video_id(messages) == video_b
    assert last_search_in_empty(messages) is True
    assert last_search_videos_empty(
        [
            ToolMessage(
                content="Найдено видео: 'Docker' (ID: aaaaaaaaaaa)",
                tool_call_id="s2",
                name="search_videos",
                artifact={"status": "empty", "video_ids": []},
            )
        ]
    ) is True


def test_legacy_text_fallback_without_artifact():
    legacy_empty = ToolMessage(
        content="Видео не найдены.",
        tool_call_id="1",
        name="search_videos",
    )
    legacy_index_ok = ToolMessage(
        content="Успех! Видео aaaaaaaaaaa проиндексировано.",
        tool_call_id="2",
        name="index_video",
    )
    legacy_index_error = ToolMessage(
        content="Ошибка получения транскрипта (429)",
        tool_call_id="3",
        name="index_video",
    )

    assert message_search_videos_empty(legacy_empty) is True
    assert message_video_ids(legacy_empty) == []
    assert message_is_indexed(legacy_index_ok) is True
    assert message_failed(legacy_index_error) is True
    assert message_infra_failure(legacy_index_error) is True
