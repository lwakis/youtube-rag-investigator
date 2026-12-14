"""Тесты последовательного сравнения моделей: без LM Studio и сети."""

import json

import pytest

from scripts import compare_models
from scripts.compare_models import (
    CANDIDATES,
    ModelRun,
    ResolvedModel,
    build_eval_command,
    match_score,
    parse_model_overrides,
    resolve_models,
    safe_dir_name,
    write_comparison,
)


def test_match_score_prefers_exact_id():
    candidate = CANDIDATES[0]

    assert match_score("qwen3.5-2b", candidate) == 100
    assert match_score("qwen/qwen3.5-2b", candidate) == 80
    assert match_score("org/qwen3.5-2b-instruct", candidate) == 50
    assert match_score("qwen/qwen3.5-9b", candidate) == 0


def test_resolve_models_finds_all_three_candidates():
    available = ["qwen/qwen3.5-2b", "qwen/qwen3-4b", "liquid/lfm3-1.7b"]

    models, missing = resolve_models(available)

    assert [(item.label, item.model_id) for item in models] == [
        ("qwen3.5-2b", "qwen/qwen3.5-2b"),
        ("qwen3-4b", "qwen/qwen3-4b"),
        ("lfm3-1.7b", "liquid/lfm3-1.7b"),
    ]
    assert missing == []


def test_resolve_models_reports_missing_and_only_filter():
    models, missing = resolve_models(["qwen/qwen3-4b"], only_labels=["qwen3-4b"])

    assert [item.label for item in models] == ["qwen3-4b"]
    assert missing == []

    models, missing = resolve_models(["qwen/qwen3-4b"])

    assert [item.label for item in models] == ["qwen3-4b"]
    assert [item.label for item in missing] == ["qwen3.5-2b", "lfm3-1.7b"]


def test_resolve_models_fallback_for_dry_run():
    models, missing = resolve_models([], allow_fallback=True)

    assert missing == []
    assert [item.model_id for item in models] == [
        candidate.fallback for candidate in CANDIDATES
    ]


def test_explicit_overrides_win_over_auto_search():
    models, missing = resolve_models(
        ["qwen/qwen3-4b"],
        {"custom": "org/some-model"},
        allow_fallback=True,
    )

    assert models == [ResolvedModel("custom", "org/some-model")]
    assert missing == []


def test_parse_model_overrides_accepts_label_and_plain_id():
    overrides = parse_model_overrides(
        ["qwen3.5-2b=qwen/qwen3.5-2b", "org/model"]
    )

    assert overrides == {
        "qwen3.5-2b": "qwen/qwen3.5-2b",
        "model": "org/model",
    }

    with pytest.raises(ValueError):
        parse_model_overrides(["=broken"])
    with pytest.raises(ValueError):
        parse_model_overrides(["a=one", "a=two"])


def test_safe_dir_name_strips_unsafe_characters():
    assert safe_dir_name("LFM3 1.7B/Instruct") == "lfm3-1.7b-instruct"
    assert safe_dir_name("///") == "model"


def test_build_eval_command_passes_filters_and_judge(tmp_path):
    command = build_eval_command(
        "qwen3-4b",
        tmp_path,
        only="scen_01,normal",
        limit=3,
        judge=True,
    )

    assert command[:4] == [compare_models.sys.executable, "-u", "-m", "scripts.run_eval"]
    assert "--outdir" in command
    assert command[command.index("--only") + 1] == "scen_01,normal"
    assert command[command.index("--limit") + 1] == "3"
    assert command[-1] == "--judge"


def test_read_report_reads_summary_and_failed_checks(tmp_path):
    run = ModelRun(
        entry=ResolvedModel("qwen3-4b", "qwen/qwen3-4b"),
        outdir=tmp_path,
    )
    (tmp_path / "summary.json").write_text(
        json.dumps({"pass_rate": 50.0, "passed": 1, "scored": 2}),
        encoding="utf-8",
    )
    (tmp_path / "results.json").write_text(
        json.dumps(
            {
                "results": [
                    {
                        "id": "scen_01",
                        "type": "normal",
                        "status": "PASS",
                        "quality": "PASS",
                        "judge_score": 5,
                        "checks": [{"name": "format", "passed": True}],
                    },
                    {
                        "id": "scen_02",
                        "type": "normal",
                        "status": "FAIL",
                        "quality": "NOT_RUN",
                        "checks": [
                            {"name": "format", "passed": True},
                            {"name": "keywords", "passed": False},
                        ],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    compare_models.read_report(run)

    assert run.error == ""
    assert run.summary["pass_rate"] == 50.0
    assert run.scenarios[1]["failed_checks"] == ["keywords"]
    assert compare_models._failed_scenarios(run) == ["scen_02=FAIL"]


def test_read_report_marks_missing_files(tmp_path):
    run = ModelRun(
        entry=ResolvedModel("qwen3-4b", "qwen/qwen3-4b"),
        outdir=tmp_path,
    )

    compare_models.read_report(run)

    assert "summary.json/results.json" in run.error


def test_write_comparison_creates_json_and_two_csv(tmp_path):
    run = ModelRun(
        entry=ResolvedModel("qwen3-4b", "qwen/qwen3-4b"),
        outdir=tmp_path / "qwen3-4b",
        seconds=12.5,
        summary={
            "pass_rate": 100.0,
            "passed": 1,
            "scored": 1,
            "judge_pass_rate": 100.0,
            "judge_passed": 1,
            "judged": 1,
            "judge_avg": 5.0,
            "combined_pass_rate": 100.0,
            "combined_passed": 1,
            "combined_scored": 1,
            "review": 0,
            "judge_errors": 0,
            "avg_seconds": 3.2,
        },
        scenarios=[
            {
                "id": "scen_01",
                "type": "normal",
                "status": "PASS",
                "quality": "PASS",
                "judge_score": 5,
                "failed_checks": [],
            }
        ],
    )

    paths = write_comparison([run], tmp_path)

    payload = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert payload["rows"][0]["label"] == "qwen3-4b"
    assert payload["scenarios"]["scen_01"]["qwen3-4b"]["status"] == "PASS"
    assert "rule_pass_rate" in paths["csv"].read_text(encoding="utf-8-sig")
    assert "scen_01" in paths["scenarios"].read_text(encoding="utf-8-sig")


def test_rate_formats_empty_and_value():
    assert compare_models._rate({}, "pass_rate", "passed", "scored") == "—"
    assert (
        compare_models._rate(
            {"pass_rate": 66.7, "passed": 2, "scored": 3},
            "pass_rate",
            "passed",
            "scored",
        )
        == "66.7% (2/3)"
    )
