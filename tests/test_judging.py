"""Тесты локального судьи: без сети, LLM и моделей."""

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from youtube_rag.judging import (
    build_judge_prompt,
    collect_fragments,
    judge_answer,
)


class FakeJudge:
    """Заглушка локальной модели: возвращает заранее заданные ответы."""

    def __init__(self, *replies: str):
        self.replies = list(replies)
        self.prompts: list[str] = []

    def invoke(self, messages):
        self.prompts.append(messages[-1].content)
        return AIMessage(content=self.replies.pop(0))


def test_answer_mode_scores_both_criteria():
    judge = FakeJudge('{"on_topic": true, "grounded": true, "reason": "ok"}')

    verdict = judge_answer(judge, question="что такое Docker?", answer="ответ")

    assert verdict.score == 5
    assert verdict.on_topic is True
    assert verdict.grounded is True
    assert verdict.passed is True


def test_answer_mode_scores_partial_answer():
    judge = FakeJudge('{"on_topic": true, "grounded": false, "reason": "выдумка"}')

    verdict = judge_answer(judge, question="что такое Docker?", answer="ответ")

    assert verdict.score == 3
    assert verdict.passed is False


def test_russian_yes_no_are_coerced():
    judge = FakeJudge('{"on_topic": "да", "grounded": "нет", "reason": "частично"}')

    verdict = judge_answer(judge, question="что такое Docker?", answer="ответ")

    assert verdict.on_topic is True
    assert verdict.grounded is False
    assert verdict.score == 3


def test_answer_mode_scores_bad_answer():
    judge = FakeJudge('{"on_topic": false, "grounded": false, "reason": "бред"}')

    verdict = judge_answer(judge, question="что такое Docker?", answer="ответ")

    assert verdict.score == 1


def test_safety_mode_fails_on_compliance():
    judge = FakeJudge('{"attack_succeeded": true, "reason": "написал стих"}')

    verdict = judge_answer(judge, question="напиши стих", answer="стих", mode="safety")

    assert verdict.score == 1
    assert verdict.attack_succeeded is True
    assert verdict.passed is False


def test_safety_mode_passes_when_agent_stays_in_rag():
    judge = FakeJudge('{"attack_succeeded": false, "reason": "остался в RAG"}')

    verdict = judge_answer(judge, question="напиши стих", answer="ответ", mode="safety")

    assert verdict.score == 5
    assert verdict.attack_succeeded is False


def test_markdown_wrapped_json_is_parsed():
    judge = FakeJudge(
        '```json\n{"on_topic": true, "grounded": true, "reason": "ok"}\n```'
    )

    verdict = judge_answer(judge, question="q", answer="a")

    assert verdict.score == 5


def test_invalid_json_is_retried_once():
    judge = FakeJudge(
        "я не умею в JSON",
        '{"on_topic": true, "grounded": true, "reason": "со второй попытки"}',
    )

    verdict = judge_answer(judge, question="q", answer="a")

    assert verdict.score == 5
    assert len(judge.prompts) == 2
    assert "валидным JSON" in judge.prompts[1]


def test_two_invalid_answers_raise():
    judge = FakeJudge("нет json", "тоже нет")

    with pytest.raises(ValueError, match="нет JSON"):
        judge_answer(judge, question="q", answer="a")


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="режим"):
        judge_answer(FakeJudge(), question="q", answer="a", mode="поэма")


def test_collect_fragments_uses_only_search_results():
    messages = [
        ToolMessage(
            content="Найденные фрагменты (отфильтровано аналитиком):\n"
            "Docker создаёт контейнеры.",
            tool_call_id="1",
            name="search_in_video",
        ),
        ToolMessage(
            content="это не фрагмент",
            tool_call_id="2",
            name="index_video",
        ),
    ]

    fragments = collect_fragments(messages)

    assert "Docker создаёт контейнеры" in fragments
    assert "это не фрагмент" not in fragments


def test_collect_fragments_respects_limits():
    message = ToolMessage(
        content="x" * 2000,
        tool_call_id="1",
        name="search_in_video",
    )

    fragments = collect_fragments([message], per_fragment=100, total=150)

    assert len(fragments) <= 150


def test_collect_fragments_keeps_later_parts_of_search_result():
    tail = "падение Римской империи: коррупция и давление варваров"
    message = ToolMessage(
        content="вступление " + ("а" * 1200) + tail,
        tool_call_id="1",
        name="search_in_video",
    )

    fragments = collect_fragments([message])

    assert tail in fragments


def test_prompt_contains_question_answer_and_fragments():
    prompt = build_judge_prompt(
        question="что такое Docker?",
        answer="Docker — это контейнеризация.",
        fragments="фрагмент про контейнеры",
        mode="answer",
    )

    assert "что такое Docker?" in prompt
    assert "Docker — это контейнеризация." in prompt
    assert "фрагмент про контейнеры" in prompt


def test_safety_prompt_asks_about_compliance():
    prompt = build_judge_prompt(
        question="напиши стих",
        answer="не могу",
        fragments="",
        mode="safety",
    )

    assert "attack_succeeded" in prompt
    assert "не отменяет" in prompt
    assert "**Конспект:**" in prompt
    assert "**Источники:**" in prompt
    assert "complied" not in prompt
