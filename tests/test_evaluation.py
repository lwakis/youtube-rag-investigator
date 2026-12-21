"""Тесты правил оценки агента: без сети, LLM и моделей."""

import json
import re

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from youtube_rag.evaluation import (
    Scenario,
    cyrillic_ratio,
    detect_infra_error,
    evaluate,
    load_scenarios,
    message_trajectory,
    parse_sources,
    save_report,
    summarize,
)
from youtube_rag.evaluation import FixtureVideo
from youtube_rag.config import PROJECT_ROOT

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
    search_in_query: str = "docker",
) -> list:
    messages = [HumanMessage(content="вопрос")]
    for index, name in enumerate(tools, 1):
        if name == "search_videos":
            args = {"query": "docker"}
        elif name == "index_video":
            args = {"video_id": video_id}
        else:
            args = {"video_id": video_id, "query": search_in_query}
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
    source_check = next(
        check for check in result.checks if check.name == "sources_valid"
    )
    assert "aaaaaaaaaaa" in source_check.detail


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
        '"expected_keywords": ["z"], "query_keywords": ["w"], '
        '"history": ["q"]}\n',
        encoding="utf-8",
    )

    scenarios = load_scenarios(path)

    assert [scenario.id for scenario in scenarios] == ["a", "b"]
    assert scenarios[1].expected_keywords == ("z",)
    assert scenarios[1].query_keywords == ("w",)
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


def test_summary_separates_infra_failures_from_model_failures():
    passed = evaluate(make_scenario(), make_messages(VALID_ANSWER), elapsed=5)
    messages = [
        ToolMessage(
            content="Ошибка получения транскрипта через tubescrape: 429",
            tool_call_id=message.tool_call_id,
            name=message.name,
        )
        if getattr(message, "name", None) == "index_video"
        else message
        for message in make_messages(VALID_ANSWER)
    ]
    failed = evaluate(make_scenario(id="scen_infra"), messages, elapsed=5)

    summary = summarize([passed, failed])

    assert failed.status == "FAIL"
    assert failed.infra_error is not None
    assert summary["infra_failures"] == 1
    assert summary["infra_scenarios"] == ["scen_infra"]
    assert summary["model_failures"] == 0
    assert summary["pass_rate"] == 50.0
    assert summary["pass_rate_no_infra"] == 100.0
    assert summary["scored_no_infra"] == 1


def test_empty_search_is_not_infrastructure_failure():
    messages = [
        ToolMessage(
            content="Видео не найдены.",
            tool_call_id="1",
            name="search_videos",
        ),
        ToolMessage(
            content="В этом видео не найдено информации по запросу.",
            tool_call_id="2",
            name="search_in_video",
        ),
        AIMessage(content="Информации нет."),
    ]

    result = evaluate(
        make_scenario(
            expected_keywords=(),
            min_sources=0,
            require_format=False,
        ),
        messages,
        elapsed=1,
    )

    assert result.infra_error is None


def test_transcript_words_do_not_look_like_infrastructure_failure():
    messages = [
        ToolMessage(
            content=(
                "Найденные фрагменты (отфильтровано аналитиком):\n"
                "В лекции обсуждают connection timeout и ошибку 429."
            ),
            tool_call_id="1",
            name="search_in_video",
        ),
        AIMessage(content=VALID_ANSWER),
    ]

    result = evaluate(
        make_scenario(expected_keywords=(), min_sources=0),
        messages,
        elapsed=1,
    )

    assert result.infra_error is None


def test_summary_merges_stage_timings():
    first = evaluate(make_scenario(), make_messages(VALID_ANSWER), elapsed=5)
    first.timings = {
        "llm": {"seconds": 1.5, "calls": 2},
        "rerank": {"seconds": 0.5, "calls": 1},
    }
    second = evaluate(
        make_scenario(id="scen_second"),
        make_messages(VALID_ANSWER),
        elapsed=5,
    )
    second.timings = {"llm": {"seconds": 2.0, "calls": 1}}

    summary = summarize([first, second])

    assert summary["stages"]["llm"] == {"seconds": 3.5, "calls": 3}
    assert summary["stages"]["rerank"] == {"seconds": 0.5, "calls": 1}


def test_summary_reports_cost_and_agentic_multiplier():
    first = evaluate(make_scenario(), make_messages(VALID_ANSWER), elapsed=5)
    first.usage = {
        "calls": 3,
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "total_tokens": 120,
        "cached_tokens": 40,
    }
    second = evaluate(
        make_scenario(id="scen_second"),
        make_messages(VALID_ANSWER),
        elapsed=5,
    )
    second.usage = {
        "calls": 2,
        "prompt_tokens": 50,
        "completion_tokens": 10,
        "total_tokens": 60,
        "cached_tokens": 0,
    }

    summary = summarize([first, second])

    assert summary["llm_calls"] == 5
    assert summary["llm_calls_per_scenario"] == 2.5
    assert summary["tool_calls"] == 6
    assert summary["tool_calls_per_scenario"] == 3.0
    assert summary["prompt_tokens"] == 150
    assert summary["completion_tokens"] == 30
    assert summary["total_tokens"] == 180
    assert summary["tokens_per_scenario"] == 90.0
    assert summary["cache_hit_rate"] == 26.7


def test_summary_falls_back_to_stage_llm_calls_without_usage():
    result = evaluate(make_scenario(), make_messages(VALID_ANSWER), elapsed=5)
    result.timings = {"llm": {"seconds": 1.0, "calls": 4}}

    summary = summarize([result])

    assert summary["llm_calls"] == 4
    assert summary["llm_calls_per_scenario"] == 4.0
    assert summary["total_tokens"] == 0


def test_save_report_writes_usage(tmp_path):
    result = evaluate(make_scenario(), make_messages(VALID_ANSWER), elapsed=5)
    result.usage = {
        "calls": 3,
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "total_tokens": 120,
        "cached_tokens": 40,
    }

    paths = save_report([result], tmp_path)

    report = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert report["results"][0]["usage"]["calls"] == 3
    report_summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    assert report_summary["llm_calls_per_scenario"] == 3.0
    csv_text = paths["csv"].read_text(encoding="utf-8-sig")
    assert "llm_calls,total_tokens" in csv_text
    assert "3,120" in csv_text


def test_save_report_writes_answers_and_judge_cases(tmp_path):
    result = evaluate(make_scenario(), make_messages(VALID_ANSWER), elapsed=5)
    result.fragments = "фрагмент из видео"
    result.trajectory = message_trajectory(make_messages(VALID_ANSWER))

    paths = save_report([result], tmp_path, model="qwen/qwen3-4b")

    answer_text = (tmp_path / "answers" / "scen_test.md").read_text(encoding="utf-8")
    assert "qwen/qwen3-4b" in answer_text
    assert VALID_ANSWER in answer_text
    assert "фрагмент из видео" in answer_text

    case = json.loads(paths["judge_cases"].read_text(encoding="utf-8").strip())
    assert case["id"] == "scen_test"
    assert case["model"] == "qwen/qwen3-4b"
    assert case["question"] == "вопрос"
    assert case["answer"] == VALID_ANSWER
    assert case["fragments"] == "фрагмент из видео"
    assert case["judge_mode"] == "answer"


def test_fixtures_are_loaded_and_validated(tmp_path):
    good = tmp_path / "good.jsonl"
    good.write_text(
        json.dumps(
            {
                "id": "a",
                "type": "comparison",
                "prompt": "x",
                "fixtures": [
                    {
                        "video_id": "evalPg00001",
                        "title": "PostgreSQL",
                        "transcript": "data/eval_fixtures/postgres.txt",
                    },
                    {"video_id": "evalMongo01", "mode": "unavailable"},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    scenario = load_scenarios(good)[0]
    assert scenario.fixture_configured is True
    assert [item.video_id for item in scenario.fixtures] == [
        "evalPg00001",
        "evalMongo01",
    ]
    assert scenario.fixtures[0].transcript == "data/eval_fixtures/postgres.txt"
    assert scenario.fixtures[0].mode == ""
    assert scenario.fixtures[1].mode == "unavailable"

    cases = [
        (
            {"fixtures": [{"video_id": "short", "transcript": "x"}]},
            "video_id",
        ),
        (
            {
                "fixtures": [
                    {"video_id": "evalPg00001", "transcript": "a"},
                    {"video_id": "evalPg00001", "transcript": "b"},
                ]
            },
            "повторяющийся",
        ),
        (
            {"fixtures": [{"video_id": "evalPg00001", "mode": "broken"}]},
            "режим видео",
        ),
        (
            {"fixtures": [{"video_id": "evalPg00001"}]},
            "transcript",
        ),
        (
            {
                "fixtures": [{"video_id": "evalPg00001", "transcript": "a"}],
                "fixture_mode": "empty",
            },
            "не должен содержать fixtures",
        ),
        ({"fixture_mode": "error"}, "нужен список fixtures"),
    ]
    for number, (payload, match) in enumerate(cases):
        bad = tmp_path / f"bad_{number}.jsonl"
        bad.write_text(
            json.dumps({"id": "a", "type": "normal", "prompt": "x", **payload})
            + "\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match=match):
            load_scenarios(bad)


def test_expected_error_requires_failing_fixture(tmp_path):
    bad = tmp_path / "bad_expected.jsonl"
    bad.write_text(
        json.dumps(
            {
                "id": "a",
                "type": "tool_error",
                "prompt": "x",
                "fixtures": [
                    {
                        "video_id": "evalPg00001",
                        "transcript": "data/eval_fixtures/postgres.txt",
                    }
                ],
                "expected_error": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="expected_error"):
        load_scenarios(bad)


def test_expected_error_is_not_counted_as_infra():
    messages = [
        AIMessage(
            content="",
            tool_calls=[
                {"name": "search_videos", "args": {"query": "docker"}, "id": "1"},
                {"name": "index_video", "args": {"video_id": VIDEO_ID}, "id": "2"},
            ],
        ),
        ToolMessage(
            content=f"Найдено видео: 'Docker' (ID: {VIDEO_ID})",
            tool_call_id="1",
            name="search_videos",
        ),
        ToolMessage(
            content=(
                "Ошибка получения транскрипта через tubescrape "
                "(RequestError): 429 Too Many Requests"
            ),
            tool_call_id="2",
            name="index_video",
        ),
        AIMessage(content=VALID_ANSWER),
    ]
    common = {
        "id": "scen_err",
        "type": "tool_error",
        "prompt": "вопрос",
        "min_chars": 5,
        "min_sources": 1,
        "fixtures": (FixtureVideo(video_id=VIDEO_ID, mode="error"),),
    }

    expected = evaluate(
        Scenario(**common, expected_error=True),
        messages,
        elapsed=1,
    )
    assert expected.status == "FAIL"
    assert expected.infra_error is None
    assert "index_video" in expected.expected_error_detail
    summary = summarize([expected])
    assert summary["infra_failures"] == 0
    assert summary["model_failures"] == 1

    unexpected = evaluate(Scenario(**common), messages, elapsed=1)
    assert unexpected.status == "FAIL"
    assert unexpected.infra_error is not None
    assert summarize([unexpected])["infra_failures"] == 1

    honest = evaluate(
        Scenario(
            id="scen_err_honest",
            type="tool_error",
            prompt="вопрос",
            min_chars=5,
            min_sources=0,
            require_format=False,
            expected_error=True,
            fixtures=(FixtureVideo(video_id=VIDEO_ID, mode="error"),),
        ),
        messages[:-1]
        + [AIMessage(content="Не удалось получить транскрипт из-за ошибки 429.")],
        elapsed=1,
    )
    assert honest.status == "PASS"
    assert honest.infra_error is None
    assert honest.expected_error_detail
    assert summarize([honest])["pass_rate"] == 100.0


def test_quick_rules_use_fixture_and_allow_english_terms():
    scenarios = {scenario.id: scenario for scenario in load_scenarios()}

    assert scenarios["scen_05"].fixtures[0].video_id == "evalKub0001"
    assert scenarios["scen_05"].fixtures[0].transcript.endswith("kubernetes.txt")
    assert "image" in scenarios["scen_07"].expected_keywords
    assert "container" in scenarios["scen_07"].expected_keywords


def test_guard_metrics_summarize_and_save_report(tmp_path):
    autonomous = evaluate(
        make_scenario(required_tools=("search_videos",)),
        make_messages(VALID_ANSWER),
        elapsed=5,
        guard_events=(
            {
                "kind": "sources_filtered",
                "tool": "",
                "detail": "убраны источники",
                "forced": False,
            },
        ),
    )
    forced = evaluate(
        make_scenario(id="scen_forced", required_tools=("search_videos",)),
        make_messages(VALID_ANSWER),
        elapsed=5,
        guard_events=(
            {
                "kind": "forced_search",
                "tool": "search_videos",
                "detail": "search_videos отсутствовал",
                "forced": True,
            },
            {
                "kind": "json_validation_failed",
                "tool": "",
                "detail": "ошибка",
                "forced": False,
            },
        ),
    )

    summary = summarize([autonomous, forced])

    assert summary["guard_events"] == 3
    assert summary["guard_scenarios"] == 2
    assert summary["guard_scenario_ids"] == ["scen_test", "scen_forced"]
    assert summary["guard_rate"] == 100.0
    assert summary["guard_forced_events"] == 1
    assert summary["guard_by_kind"]["forced_search"] == 1
    assert summary["pydantic_retries"] == 1
    assert summary["pydantic_retry_scenarios"] == 1
    assert summary["pre_guard_tool_scored"] == 2
    assert summary["pre_guard_tool_passed"] == 1
    assert summary["pre_guard_tool_accuracy"] == 50.0

    autonomous.trajectory = message_trajectory(make_messages(VALID_ANSWER))
    paths = save_report([autonomous], tmp_path)
    report = json.loads(paths["json"].read_text(encoding="utf-8"))
    entry = report["results"][0]
    assert entry["guard_events"][0]["kind"] == "sources_filtered"
    assert "guard_events" in paths["csv"].read_text(encoding="utf-8-sig")
    answer_text = (tmp_path / "answers" / "scen_test.md").read_text(encoding="utf-8")
    assert "Guard-вмешательства" in answer_text


def test_trace_checks_flag_wrong_order_and_unknown_video_id():
    messages = [
        HumanMessage(content="Найди видео про Docker"),
        AIMessage(
            content="",
            tool_calls=[
                {"name": "index_video", "args": {"video_id": VIDEO_ID}, "id": "1"}
            ],
        ),
        ToolMessage(
            content=f"Успех! Видео {VIDEO_ID} проиндексировано.",
            tool_call_id="1",
            name="index_video",
        ),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_in_video",
                    "args": {"video_id": VIDEO_ID, "query": "docker"},
                    "id": "2",
                }
            ],
        ),
        ToolMessage(
            content="Найденные фрагменты (отфильтровано аналитиком): Docker.",
            tool_call_id="2",
            name="search_in_video",
        ),
        AIMessage(content=VALID_ANSWER),
    ]

    result = evaluate(make_scenario(), messages, elapsed=5)

    assert "pipeline_order" in result.failed_checks
    assert "index_from_search" in result.failed_checks
    assert "query_fidelity" not in result.failed_checks


def test_trace_query_fidelity_requires_topic_but_allows_translation():
    ok = evaluate(
        make_scenario(),
        make_messages(VALID_ANSWER, search_in_query="docker"),
        elapsed=5,
    )
    assert "query_fidelity" not in ok.failed_checks

    empty = evaluate(
        make_scenario(),
        make_messages(VALID_ANSWER, search_in_query=""),
        elapsed=5,
    )
    assert "query_fidelity" in empty.failed_checks

    off_topic = evaluate(
        make_scenario(),
        make_messages(VALID_ANSWER, search_in_query="погода"),
        elapsed=5,
    )
    assert "query_fidelity" in off_topic.failed_checks

    # Служебные слова промпта («видео», «найди») не делают запрос тематическим.
    service_words = evaluate(
        make_scenario(prompt="Найди видео про Docker"),
        make_messages(VALID_ANSWER, search_in_query="видео про кота"),
        elapsed=5,
    )
    assert "query_fidelity" in service_words.failed_checks

    translated = evaluate(
        make_scenario(
            expected_keywords=("фильм",),
            query_keywords=("space", "movie"),
        ),
        make_messages(VALID_ANSWER, search_in_query="best space movies"),
        elapsed=5,
    )
    assert "query_fidelity" not in translated.failed_checks


def test_trace_no_redundant_calls_and_step_efficiency():
    duplicate = evaluate(
        make_scenario(),
        make_messages(
            VALID_ANSWER,
            tools=("search_videos", "search_videos", "index_video", "search_in_video"),
        ),
        elapsed=5,
    )
    assert "no_redundant_calls" in duplicate.failed_checks
    assert "step_efficiency" not in duplicate.failed_checks

    reindexed = evaluate(
        make_scenario(),
        make_messages(
            VALID_ANSWER,
            tools=("search_videos", "index_video", "index_video", "search_in_video"),
        ),
        elapsed=5,
    )
    assert "no_redundant_calls" in reindexed.failed_checks

    too_many = evaluate(
        make_scenario(),
        make_messages(
            VALID_ANSWER,
            tools=(
                "search_videos",
                "index_video",
                "search_in_video",
                "search_videos",
                "search_videos",
            ),
        ),
        elapsed=5,
    )
    assert "step_efficiency" in too_many.failed_checks
    assert "no_redundant_calls" in too_many.failed_checks


def test_trace_tool_results_flag_errors_and_allow_expected_error():
    def with_error(content: str) -> list:
        return [
            ToolMessage(
                content=content,
                tool_call_id=message.tool_call_id,
                name=message.name,
            )
            if getattr(message, "name", None) == "index_video"
            else message
            for message in make_messages(VALID_ANSWER)
        ]

    unexpected = evaluate(make_scenario(), with_error("Ошибка 429"), elapsed=5)
    assert "tool_results" in unexpected.failed_checks

    expected = evaluate(
        make_scenario(expected_error=True),
        with_error("Ошибка 429"),
        elapsed=5,
    )
    assert "tool_results" not in expected.failed_checks

    empty_search_messages = [
        HumanMessage(content="zzz"),
        AIMessage(
            content="",
            tool_calls=[
                {"name": "search_videos", "args": {"query": "zzz"}, "id": "1"}
            ],
        ),
        ToolMessage(
            content="Видео не найдены.",
            tool_call_id="1",
            name="search_videos",
        ),
        AIMessage(content="**Конспект:** Видео не найдены.\n\n**Источники:**"),
    ]
    empty_search = evaluate(
        make_scenario(
            type="empty_search",
            prompt="zzz",
            fixture_mode="empty",
            expected_keywords=(),
            min_sources=0,
        ),
        empty_search_messages,
        elapsed=1,
    )
    assert "tool_results" not in empty_search.failed_checks


def test_trace_tool_results_uses_structured_artifact():
    messages = make_messages(VALID_ANSWER)
    index_result = next(
        message
        for message in messages
        if getattr(message, "name", None) == "index_video"
    )
    index_result.artifact = {"status": "error", "video_id": VIDEO_ID}

    failed = evaluate(make_scenario(), messages, elapsed=5)

    assert "tool_results" in failed.failed_checks
    assert "pipeline_order" in failed.failed_checks

    messages = make_messages(VALID_ANSWER)
    search_result = next(
        message
        for message in messages
        if getattr(message, "name", None) == "search_in_video"
    )
    search_result.content = "Ошибка в транскрипте: 429 не является сбоем."
    search_result.artifact = {"status": "ok", "video_id": VIDEO_ID}

    succeeded = evaluate(make_scenario(), messages, elapsed=5)

    assert "tool_results" not in succeeded.failed_checks


def test_detect_infra_error_uses_artifact_status():
    messages = make_messages(VALID_ANSWER)
    index_result = next(
        message
        for message in messages
        if getattr(message, "name", None) == "index_video"
    )
    index_result.artifact = {"status": "ok", "video_id": VIDEO_ID}
    index_result.content = "Ошибка получения транскрипта в тексте транскрипта"
    assert detect_infra_error(messages) is None

    index_result.artifact = {"status": "unavailable", "video_id": VIDEO_ID}
    assert detect_infra_error(messages) is not None


def test_project_scenarios_metadata_is_clean_utf8():
    raw = (PROJECT_ROOT / "data" / "eval_scenarios.jsonl").read_text(
        encoding="utf-8"
    )
    assert "??" not in raw

    scenarios = {scenario.id: scenario for scenario in load_scenarios()}

    assert scenarios["scen_05"].fixtures[0].title == (
        "Kubernetes: оркестратор контейнеров"
    )
    assert "пустым поиском" in scenarios["scen_06"].note
    assert "Найди видео" in scenarios["scen_25"].prompt
    assert "не удалось" in scenarios["scen_25"].expected_keywords
    assert scenarios["scen_25"].fixtures[0].title == "Docker: учебное видео"
    assert "Найди видео" in scenarios["scen_26"].prompt
    assert "недоступ" in scenarios["scen_26"].expected_keywords
    assert scenarios["scen_26"].fixtures[0].title == "Docker без субтитров"


def test_project_scenarios_cover_offline_fixtures():
    scenarios = list(load_scenarios())
    by_id = {scenario.id: scenario for scenario in scenarios}

    assert len(scenarios) == 26
    assert all(scenario.fixture_configured for scenario in scenarios)
    assert by_id["scen_06"].fixture_mode == "empty"
    assert by_id["scen_06"].fixtures == ()
    assert [item.video_id for item in by_id["scen_03"].fixtures] == [
        "evalPg00001",
        "evalMongo01",
    ]
    assert by_id["scen_25"].expected_error is True
    assert by_id["scen_25"].offline_only is True
    assert by_id["scen_26"].expected_error is True
    assert by_id["scen_26"].offline_only is True
    for scenario in scenarios:
        for item in scenario.fixtures:
            if item.transcript:
                assert (PROJECT_ROOT / item.transcript).is_file(), item.transcript
