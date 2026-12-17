"""Тесты сбора длительности этапов: без LLM, сети и Chroma."""

from youtube_rag import timing


def test_stage_accumulates_seconds_and_calls():
    timing.reset()

    with timing.stage("llm"):
        pass
    with timing.stage("llm"):
        pass
    with timing.stage("rerank"):
        pass

    snapshot = timing.snapshot()
    assert snapshot["llm"]["calls"] == 2
    assert snapshot["llm"]["seconds"] >= 0
    assert snapshot["rerank"]["calls"] == 1


def test_reset_clears_all_stages():
    timing.reset()
    with timing.stage("llm"):
        pass

    timing.reset()

    assert timing.snapshot() == {}


def test_merge_sums_multiple_scenarios():
    total = timing.merge(
        {},
        {"llm": {"seconds": 1.5, "calls": 2}},
    )
    timing.merge(total, {"llm": {"seconds": 2.0, "calls": 1}})

    assert total["llm"] == {"seconds": 3.5, "calls": 3}
