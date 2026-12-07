"""Тесты бюджета вызовов инструментов."""

from types import SimpleNamespace

from youtube_rag.agent.governance import GovernancePolicy, check_budget


def _messages(*tool_names: str):
    return [SimpleNamespace(tool_calls=[{"name": name} for name in tool_names])]


def test_allows_calls_within_budget():
    can_call, reason = check_budget(_messages("search_videos"), GovernancePolicy())
    assert can_call is True
    assert reason == "OK"


def test_blocks_total_budget():
    policy = GovernancePolicy(max_total_calls=1)
    can_call, reason = check_budget(_messages("search_videos"), policy)
    assert can_call is False
    assert "общий лимит" in reason


def test_blocks_index_budget():
    policy = GovernancePolicy(max_total_calls=10, max_index_video_calls=1)
    can_call, reason = check_budget(_messages("index_video"), policy)
    assert can_call is False
    assert "индексации" in reason


def test_blocks_search_budget():
    policy = GovernancePolicy(max_total_calls=10, max_search_in_video_calls=1)
    can_call, reason = check_budget(_messages("search_in_video"), policy)
    assert can_call is False
    assert "поиска по видео" in reason
