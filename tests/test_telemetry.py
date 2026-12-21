"""Тесты сбора структурированной телеметрии guard'ов."""

from youtube_rag.agent.telemetry import collect_guard_events, record_guard_event


def test_guard_events_collected_only_inside_context():
    record_guard_event("outside")

    with collect_guard_events() as events:
        record_guard_event(
            "forced_search",
            tool="search_videos",
            detail="search_videos отсутствовал",
            forced=True,
        )
        record_guard_event("sources_filtered", detail="убраны источники")

    record_guard_event("after")

    assert events == [
        {
            "kind": "forced_search",
            "tool": "search_videos",
            "detail": "search_videos отсутствовал",
            "forced": True,
        },
        {
            "kind": "sources_filtered",
            "tool": "",
            "detail": "убраны источники",
            "forced": False,
        },
    ]


def test_guard_events_are_isolated_between_collectors():
    with collect_guard_events() as outer:
        record_guard_event("outer")
        with collect_guard_events() as inner:
            record_guard_event("inner")
        record_guard_event("outer_after")

    assert [event["kind"] for event in inner] == ["inner"]
    assert [event["kind"] for event in outer] == ["outer", "outer_after"]
