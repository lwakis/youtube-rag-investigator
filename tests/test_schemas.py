"""Тесты контракта финального ответа."""

import pytest
from pydantic import ValidationError

from youtube_rag.agent.schemas import FinalAnswer


def test_sources_default_to_empty_list():
    answer = FinalAnswer(summary="Краткий ответ по видео.")
    assert answer.sources == []


def test_parses_json_payload():
    answer = FinalAnswer.model_validate_json(
        '{"summary": "Ответ", "sources": ["dQw4w9WgXcQ"]}'
    )
    assert answer.summary == "Ответ"
    assert answer.sources == ["dQw4w9WgXcQ"]


def test_summary_is_required():
    with pytest.raises(ValidationError):
        FinalAnswer.model_validate({})
