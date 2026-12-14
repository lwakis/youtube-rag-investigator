"""Тесты единого формата финального ответа."""

from youtube_rag.agent.answer_format import (
    EMPTY_SUMMARY,
    SOURCES_MARKER,
    SUMMARY_MARKER,
    ensure_final_answer,
    format_final_answer,
)


def test_format_final_answer_adds_markers_and_sources():
    text = format_final_answer("Docker использует контейнеры.", ["a", "b", "a"])

    assert text.startswith(f"{SUMMARY_MARKER}\n")
    assert text.endswith(f"{SOURCES_MARKER} a, b")


def test_format_final_answer_replaces_empty_summary():
    text = format_final_answer("   ", [])

    assert EMPTY_SUMMARY in text
    assert text.endswith(SOURCES_MARKER)


def test_ensure_final_answer_wraps_free_text():
    text = ensure_final_answer("Свободный ответ без маркеров.", ["a"])

    assert SUMMARY_MARKER in text
    assert "Свободный ответ без маркеров." in text
    assert text.endswith(f"{SOURCES_MARKER} a")


def test_ensure_final_answer_keeps_existing_summary_and_replaces_sources():
    raw = (
        f"{SUMMARY_MARKER}\n"
        "Ответ.\n\n"
        f"{SOURCES_MARKER} fake, a"
    )

    text = ensure_final_answer(raw, ["a", "b"])

    assert text.count(SUMMARY_MARKER) == 1
    assert text.count(SOURCES_MARKER) == 1
    assert text.endswith(f"{SOURCES_MARKER} a, b")
    assert "fake" not in text


def test_ensure_final_answer_without_sources_keeps_summary():
    text = ensure_final_answer("Ответ.", [])

    assert SUMMARY_MARKER in text
    assert SOURCES_MARKER not in text
