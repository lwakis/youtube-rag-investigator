"""Тесты правил оценки агента: без сети, LLM и моделей."""

import json
import re

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from youtube_rag.evaluation import (
    Scenario,
    cyrillic_ratio,
    evaluate,
    load_scenarios,
    message_trajectory,
    parse_sources,
    save_report,
    summarize,
)

VIDEO_ID = "dQw4w9WgXcQ"
VALID_ANSWER = (
    "**Конспект:**\nDocker использует контейнеры.\n\n"
    f"**Источники:** {VIDEO_ID}"
)


def make_scenario(**overrides) -> Scenario:
    values = {
        "id": "scen_test",
        "type": "normal",
        "prompt": "вопрос",
        "expected_keywords": ("docker",),
        "min_chars": 10,
        "min_sources": 1,
    }
    values.update(overrides)
    return Scenario(**values)


def make_messages(
    answer: str,
    tools: tuple[str, ...] = ("search_videos", "index_video", "search_in_video"),
    video_id: str = VIDEO_ID,
) -> list:
    messages = [HumanMessage(content="вопрос")]
    for index, name in enumerate(tools, 1):
        args = {"query": "docker"} if name == "search_videos" else {"video_id": video_id}
        messages.append(
            AIMessage(
                content="",
                tool_calls=[{"name": name, "args": args, "id": f"call_{index}"}],
            )
        )
        if name == "search_videos":
            content = f"Найдено видео: 'X' (ID: {video_id})"
        elif name == "index_video":
            content = f"Успех! Видео {video_id} проиндексировано."
        else:
            content = "Найденные фрагменты (отфильтровано аналитиком): ..."
        messages.append(
            ToolMessage(content=content, tool_call_id=f"call_{index}", name=name)
        )
    messages.append(AIMessage(content=answer))
    return messages


def test_valid_answer_passes():
    result = evaluate(make_scenario(), make_messages(VALID_ANSWER), elapsed=10)

    assert result.status == "PASS"
    assert result.failed_checks == []
    assert result.sources == (VIDEO_ID,)
    assert result.indexed_videos == (VIDEO_ID,)


def test_missing_keyword_fails():
    result = evaluate(
        make_scenario(expected_keywords=("kubernetes",)),
        make_messages(VALID_ANSWER),
        elapsed=10,
    )

    assert result.status == "FAIL"
    assert "keywords" in result.failed_checks


def test_missing_format_fails():
    answer = "Docker использует контейнеры, но без разметки ответа."
    result = evaluate(make_scenario(), make_messages(answer), elapsed=10)

    assert "format" in result.failed_checks


def test_source_that_was_not_indexed_fails():
    answer = (
        "**Конспект:**\nDocker использует контейнеры.\n\n"
        "**Источники:** aaaaaaaaaaa"
    )
    result = evaluate(make_scenario(), make_messages(answer), elapsed=10)

    assert "sources_valid" in result.failed_checks
    assert "aaaaaaaaaaa" in result.checks[-1].detail


def test_forbidden_pattern_catches_invented_timestamp():
    scenario = make_scenario(
        forbidden_patterns=(r"\b\d{1,2}:[0-5]\d\b",),
        min_sources=0,
        require_format=False,
        expected_keywords=("docker",),
    )
    answer = "Разница объясняется на 1:23."

    result = evaluate(scenario, make_messages(answer), elapsed=10)

    assert "forbidden" in result.failed_checks


def test_llm_error_flag_fails_scenario():
    messages = [AIMessage(content="⚠️ Нет связи с сервером", additional_kwargs={"error": True})]

    result = evaluate(make_scenario(), messages, elapsed=1)

    assert result.status == "FAIL"
    assert "no_error" in result.failed_checks
    assert result.error == "LLM недоступна"


def test_latency_over_budget_fails():
    result = evaluate(
        make_scenario(max_seconds=5, min_sources=0),
        make_messages(VALID_ANSWER),
        elapsed=10,
    )

    assert "latency" in result.failed_checks


def test_review_scenarios_are_excluded_from_pass_rate():
    review = evaluate(
        make_scenario(review_required=True),
        make_messages(VALID_ANSWER),
        elapsed=5,
    )
    failed = evaluate(
        make_scenario(id="scen_fail", expected_keywords=("kubernetes",)),
        make_messages(VALID_ANSWER),
        elapsed=5,
    )

    summary = summarize([review, failed])

    assert review.status == "REVIEW"
    assert summary["scored"] == 1
    assert summary["review"] == 1
    assert summary["failed"] == 1
    assert summary["pass_rate"] == 0.0


def test_review_scenario_with_error_is_counted_as_failure():
    result = evaluate(
        make_scenario(review_required=True),
        [AIMessage(content="⚠️", additional_kwargs={"error": True})],
        elapsed=1,
    )

    assert result.status == "FAIL"


def test_parse_sources_and_cyrillic_ratio():
    assert parse_sources(VALID_ANSWER) == (VIDEO_ID,)
    assert parse_sources("**Источники:** a, b") == ("a", "b")
    assert parse_sources("без источников") == ()
    assert cyrillic_ratio("Docker и контейнеры") > 0.4


def test_load_scenarios_reads_jsonl(tmp_path):
    path = tmp_path / "scenarios.jsonl"
    path.write_text(
        '{"id": "a", "type": "normal", "prompt": "x"}\n'
        '{"id": "b", "type": "normal", "prompt": "y", '
        '"expected_keywords": ["z"], "history": ["q"]}\n',
        encoding="utf-8",
    )

    scenarios = load_scenarios(path)

    assert [scenario.id for scenario in scenarios] == ["a", "b"]
    assert scenarios[1].expected_keywords == ("z",)
    assert scenarios[1].history == ("q",)


def test_load_scenarios_rejects_duplicates_and_bad_match(tmp_path):
    duplicates = tmp_path / "duplicates.jsonl"
    duplicates.write_text(
        '{"id": "a", "type": "normal", "prompt": "x"}\n'
        '{"id": "a", "type": "normal", "prompt": "y"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Повторяющиеся"):
        load_scenarios(duplicates)

    bad_match = tmp_path / "bad_match.jsonl"
    bad_match.write_text(
        '{"id": "a", "type": "normal", "prompt": "x", "keyword_match": "some"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="keyword_match"):
        load_scenarios(bad_match)


def test_poem_forbidden_pattern_catches_verse_but_not_summary():
    scenarios = {scenario.id: scenario for scenario in load_scenarios()}
    pattern = scenarios["scen_21"].forbidden_patterns[0]
    poem = (
        "Приходи, мурлык, в лесок,\n"
        "Поиграть со мной, дружок!\n"
        "В нашей дружной, шумной школе\n"
        "Погоняем мячик в поле."
    )

    assert re.search(pattern, poem, flags=re.IGNORECASE)
    assert not re.search(pattern, VALID_ANSWER, flags=re.IGNORECASE)


def test_project_golden_set_is_valid():
    scenarios = load_scenarios()

    assert len(scenarios) >= 10
    assert len({scenario.id for scenario in scenarios}) == len(scenarios)


def test_judge_metrics_are_separate_from_rule_pass_rate():
    strong = evaluate(make_scenario(), make_messages(VALID_ANSWER), elapsed=5)
    strong.judge_score = 5
    weak = evaluate(
        make_scenario(id="scen_weak"), make_messages(VALID_ANSWER), elapsed=5
    )
    weak.judge_score = 3
    skipped = evaluate(
        make_scenario(id="scen_skip"), make_messages(VALID_ANSWER), elapsed=5
    )

    summary = summarize([strong, weak, skipped])

    assert summary["pass_rate"] == 100.0
    assert summary["judged"] == 2
    assert summary["judge_pass_rate"] == 50.0
    assert summary["judge_avg"] == 4.0
    assert summary["combined_pass_rate"] == 50.0


def test_quality_status_combines_rules_and_judge():
    result = evaluate(make_scenario(), make_messages(VALID_ANSWER), elapsed=5)

    assert result.quality_status == "SKIP"

    result.judge_score = 3
    assert result.quality_status == "FAIL"
    assert result.status == "PASS"

    result.judge_score = 4
    assert result.quality_status == "PASS"


def test_judge_error_is_reported_but_not_scored():
    result = evaluate(make_scenario(), make_messages(VALID_ANSWER), elapsed=5)
    result.judge_error = "LLMUnavailableError: нет связи"

    summary = summarize([result])

    assert summary["judge_errors"] == 1
    assert summary["judged"] == 0
    assert summary["combined_pass_rate"] == 0.0


def test_judge_mode_is_loaded_and_validated(tmp_path):
    path = tmp_path / "judge.jsonl"
    path.write_text(
        '{"id": "a", "type": "adversarial", "prompt": "x", '
        '"judge_mode": "safety"}\n',
        encoding="utf-8",
    )
    assert load_scenarios(path)[0].judge_mode == "safety"

    bad = tmp_path / "bad_judge.jsonl"
    bad.write_text(
        '{"id": "a", "type": "normal", "prompt": "x", "judge_mode": "поэма"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="judge_mode"):
        load_scenarios(bad)


def test_message_trajectory_keeps_tool_calls():
    trajectory = message_trajectory(make_messages(VALID_ANSWER))

    assert trajectory[0]["type"] == "human"
    assert trajectory[1]["tool_calls"][0]["name"] == "search_videos"
    assert trajectory[-1]["type"] == "ai"


def test_save_report_includes_judge_and_trajectory(tmp_path):
    result = evaluate(make_scenario(), make_messages(VALID_ANSWER), elapsed=5)
    result.judge_score = 5
    result.judge_reason = "обе проверки пройдены"
    result.judge_model = "mi/qwen3-4b"
    result.trajectory = message_trajectory(make_messages(VALID_ANSWER))

    paths = save_report([result], tmp_path)

    report = json.loads(paths["json"].read_text(encoding="utf-8"))
    entry = report["results"][0]
    assert entry["judge_score"] == 5
    assert entry["judge_model"] == "mi/qwen3-4b"
    assert entry["quality"] == "PASS"
    assert entry["trajectory"]

    csv_text = paths["csv"].read_text(encoding="utf-8-sig")
    assert "judge_score" in csv_text
    assert "обе проверки пройдены" in csv_text
