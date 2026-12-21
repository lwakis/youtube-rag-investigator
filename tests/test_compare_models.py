"""Тесты последовательного сравнения моделей: без LM Studio и сети."""

import json

import pytest

from scripts import compare_models
from scripts.compare_models import (
    CANDIDATES,
    ModelRun,
    ResolvedModel,
    ResourceSample,
    build_eval_command,
    match_score,
    parse_model_overrides,
    parse_nvidia_smi,
    resolve_models,
    safe_dir_name,
    summarize_samples,
    write_comparison,
    write_resources_csv,
)


def test_match_score_prefers_exact_id():
    candidate = CANDIDATES[0]

    assert match_score("qwen3.5-2b", candidate) == 100
    assert match_score("qwen/qwen3.5-2b", candidate) == 80
    assert match_score("org/qwen3.5-2b-instruct", candidate) == 50
    assert match_score("qwen/qwen3.5-9b", candidate) == 0


def test_match_score_excludes_finetuned_qwen3_4b():
    candidate = next(item for item in CANDIDATES if item.label == "qwen3-4b")

    assert match_score("mi/qwen3-4b@q4_k_m", candidate) == 0
    assert match_score("qwen/qwen3-4b", candidate) == 100


def test_resolve_models_finds_all_four_candidates():
    available = [
        "qwen/qwen3.5-2b",
        "qwen/qwen3-4b",
        "qwen3.5-4b-unsloth",
        "liquid/lfm3-1.7b",
    ]

    models, missing = resolve_models(available)

    assert [(item.label, item.model_id) for item in models] == [
        ("qwen3.5-2b", "qwen/qwen3.5-2b"),
        ("qwen3-4b", "qwen/qwen3-4b"),
        ("qwen3.5-4b", "qwen3.5-4b-unsloth"),
        ("lfm3-1.7b", "liquid/lfm3-1.7b"),
    ]
    assert missing == []


def test_resolve_models_ignores_finetuned_qwen3_4b():
    models, missing = resolve_models(
        ["mi/qwen3-4b@q4_k_m", "qwen/qwen3-4b"],
        only_labels=["qwen3-4b"],
    )

    assert models == [ResolvedModel("qwen3-4b", "qwen/qwen3-4b")]
    assert missing == []

    models, missing = resolve_models(
        ["mi/qwen3-4b@q4_k_m"],
        only_labels=["qwen3-4b"],
    )

    assert models == []
    assert [item.label for item in missing] == ["qwen3-4b"]


def test_resolve_models_reports_missing_and_only_filter():
    models, missing = resolve_models(["qwen/qwen3-4b"], only_labels=["qwen3-4b"])

    assert [item.label for item in models] == ["qwen3-4b"]
    assert missing == []

    models, missing = resolve_models(["qwen/qwen3-4b"])

    assert [item.label for item in models] == ["qwen3-4b"]
    assert [item.label for item in missing] == [
        "qwen3.5-2b",
        "qwen3.5-4b",
        "lfm3-1.7b",
    ]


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
    assert command[-2] == "--judge"
    assert command[-1] == "--offline"


def test_build_eval_command_live_omits_offline(tmp_path):
    command = build_eval_command("qwen3-4b", tmp_path, offline=False)

    assert "--offline" not in command


def test_dry_run_defaults_to_offline_and_live_is_separate(monkeypatch, capsys):
    monkeypatch.setattr(compare_models, "fetch_available_models", lambda: [])

    monkeypatch.setattr(
        compare_models.sys,
        "argv",
        ["compare_models", "--quick", "--dry-run"],
    )
    assert compare_models.main() == 0
    offline_output = capsys.readouterr().out
    assert "офлайн-фикстуры" in offline_output
    assert "--offline" in offline_output
    assert "compare-" in offline_output

    monkeypatch.setattr(
        compare_models.sys,
        "argv",
        ["compare_models", "--live", "--dry-run"],
    )
    assert compare_models.main() == 0
    live_output = capsys.readouterr().out
    assert "LIVE smoke" in live_output
    assert "--offline" not in live_output
    assert "live-" in live_output
    assert "scen_01,scen_03,scen_05,scen_07" in live_output


def test_prod_candidates_pair_2b_with_finetuned_4b():
    candidates = compare_models.load_candidates(
        compare_models.DEFAULT_PROD_CANDIDATES_PATH
    )

    assert [candidate.label for candidate in candidates] == [
        "qwen3.5-2b",
        "mi-qwen3-4b",
    ]
    models, missing = resolve_models(
        ["qwen/qwen3.5-2b", "mi/qwen3-4b@q4_k_m"],
        candidates=candidates,
    )
    assert [(item.label, item.model_id) for item in models] == [
        ("qwen3.5-2b", "qwen/qwen3.5-2b"),
        ("mi-qwen3-4b", "mi/qwen3-4b@q4_k_m"),
    ]
    assert missing == []


def test_vs_prod_dry_run_uses_two_models_and_quick_offline(monkeypatch, capsys):
    monkeypatch.setattr(compare_models, "fetch_available_models", lambda: [])
    monkeypatch.setattr(
        compare_models.sys,
        "argv",
        ["compare_models", "--vs-prod", "--dry-run"],
    )

    assert compare_models.main() == 0
    output = capsys.readouterr().out

    assert "Моделей к сравнению: 2" in output
    assert "qwen_qwen3.5-2b" in output
    assert "mi/qwen3-4b" in output
    assert "lfm3" not in output
    assert "scen_01,scen_03,scen_05,scen_07,scen_10,scen_15,scen_16,scen_21" in output
    assert "--offline" in output
    assert output.count("scripts.run_eval") == 2


def test_write_live_report_is_not_comparison_matrix(tmp_path):
    run = ModelRun(
        entry=ResolvedModel("qwen3-4b", "qwen/qwen3-4b"),
        outdir=tmp_path / "qwen3-4b",
        scenarios=[
            {
                "id": "scen_01",
                "type": "normal",
                "status": "PASS",
                "quality": "SKIP",
                "infra_error": None,
                "failed_checks": [],
            }
        ],
    )

    paths = compare_models.write_live_report([run], tmp_path)

    assert set(paths) == {"json", "csv"}
    assert not (tmp_path / "comparison.json").exists()
    payload = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert payload["mode"] == "live"
    assert payload["scenarios"] == list(compare_models.LIVE_SCENARIO_IDS)
    assert len(payload["scenarios"]) == 4
    assert payload["rows"][0]["scenario"] == "scen_01"
    assert "scen_01" in paths["csv"].read_text(encoding="utf-8-sig")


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
                        "infra_error": "index_video: 429",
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
    assert run.scenarios[1]["infra_error"] == "index_video: 429"
    assert compare_models._failed_scenarios(run) == ["scen_02=FAIL(infra)"]


def test_read_report_keeps_guard_events_in_comparison(tmp_path):
    report_dir = tmp_path / "run"
    report_dir.mkdir()
    (report_dir / "summary.json").write_text(
        json.dumps(
            {
                "pass_rate": 100.0,
                "passed": 1,
                "scored": 1,
                "guard_events": 2,
                "guard_scenarios": 1,
                "guard_rate": 100.0,
                "pre_guard_tool_accuracy": 0.0,
            }
        ),
        encoding="utf-8",
    )
    (report_dir / "results.json").write_text(
        json.dumps(
            {
                "results": [
                    {
                        "id": "scen_01",
                        "type": "normal",
                        "status": "PASS",
                        "quality": "PASS",
                        "judge_score": None,
                        "checks": [],
                        "guard_events": [
                            {
                                "kind": "forced_search",
                                "tool": "search_videos",
                                "detail": "",
                                "forced": True,
                            },
                            {
                                "kind": "sources_filtered",
                                "tool": "",
                                "detail": "",
                                "forced": False,
                            },
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    run = ModelRun(
        entry=ResolvedModel("qwen3-4b", "qwen/qwen3-4b"),
        outdir=report_dir,
    )

    compare_models.read_report(run)
    paths = write_comparison([run], tmp_path / "out")

    assert run.scenarios[0]["guard_events"] == 2
    assert run.scenarios[0]["guard_kinds"] == "forced_search, sources_filtered"
    row = json.loads(paths["json"].read_text(encoding="utf-8"))["rows"][0]
    assert row["guard_events"] == 2
    assert row["guard_rate"] == 100.0
    assert row["pre_guard_tool_accuracy"] == 0.0
    assert "guard_events" in paths["csv"].read_text(encoding="utf-8-sig")
    assert "guard_kinds" in paths["scenarios"].read_text(encoding="utf-8-sig")


def test_read_report_marks_missing_files(tmp_path):
    run = ModelRun(
        entry=ResolvedModel("qwen3-4b", "qwen/qwen3-4b"),
        outdir=tmp_path,
    )

    compare_models.read_report(run)

    assert "summary.json/results.json" in run.error


def test_parse_nvidia_smi_reads_values_and_na_power():
    data = parse_nvidia_smi(
        "NVIDIA GeForce RTX 4060, 29, 1186, 8188, 37, [N/A]\n"
    )

    assert data == {
        "gpu_name": "NVIDIA GeForce RTX 4060",
        "gpu_util": 29.0,
        "gpu_mem_mb": 1186.0,
        "gpu_mem_total_mb": 8188.0,
        "gpu_temp_c": 37.0,
        "gpu_power_w": None,
    }
    assert parse_nvidia_smi("") is None
    assert parse_nvidia_smi("too,few,columns") is None


def test_summarize_samples_counts_averages_and_peaks():
    samples = [
        ResourceSample(
            0,
            gpu_util=10,
            gpu_mem_mb=1000,
            gpu_temp_c=40,
            gpu_power_w=50,
            cpu_percent=20,
            ram_used_mb=8000,
        ),
        ResourceSample(
            1,
            gpu_util=30,
            gpu_mem_mb=2048,
            gpu_temp_c=50,
            gpu_power_w=70,
            cpu_percent=40,
            ram_used_mb=9000,
        ),
    ]

    stats = summarize_samples(
        samples,
        gpu_name="RTX",
        gpu_mem_total_mb=8188,
        ram_total_mb=16384,
    )

    assert stats.samples == 2
    assert stats.gpu_util_avg == 20.0
    assert stats.gpu_util_max == 30.0
    assert stats.gpu_mem_peak_mb == 2048.0
    assert stats.gpu_mem_total_mb == 8188.0
    assert stats.gpu_temp_max_c == 50.0
    assert stats.gpu_power_avg_w == 60.0
    assert stats.cpu_avg == 30.0
    assert stats.cpu_max == 40.0
    assert stats.ram_used_peak_mb == 9000.0
    assert stats.ram_total_mb == 16384.0


def test_summarize_samples_keeps_missing_metrics_none():
    stats = summarize_samples([ResourceSample(0)])

    assert stats.samples == 1
    assert stats.gpu_util_avg is None
    assert stats.cpu_avg is None
    assert stats.ram_used_peak_mb is None


def test_write_resources_csv(tmp_path):
    path = tmp_path / "resources.csv"
    write_resources_csv(
        [
            ResourceSample(
                1.5,
                gpu_util=25,
                gpu_mem_mb=1024,
                cpu_percent=30,
                ram_used_mb=4096,
            )
        ],
        path,
    )

    text = path.read_text(encoding="utf-8-sig")
    assert "elapsed_sec,gpu_util,gpu_mem_mb" in text
    assert "1.5,25,1024" in text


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


def test_reranker_device_is_opt_in(monkeypatch):
    monkeypatch.setattr("sys.argv", ["compare_models"])
    assert compare_models.parse_args().reranker_device == ""

    monkeypatch.setattr("sys.argv", ["compare_models", "--reranker-device", "cuda"])
    assert compare_models.parse_args().reranker_device == "cuda"


def test_load_candidates_reads_json(tmp_path):
    path = tmp_path / "models.json"
    path.write_text(
        json.dumps(
            {
                "candidates": [
                    {
                        "label": "new-model",
                        "hints": ["new-model", "new_model"],
                        "fallback": "org/new-model",
                        "exclude": ["old/"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    candidates = compare_models.load_candidates(path)

    assert [candidate.label for candidate in candidates] == ["new-model"]
    assert candidates[0].hints == ("new-model", "new_model")
    assert candidates[0].fallback == "org/new-model"
    assert candidates[0].exclude == ("old/",)


def test_load_candidates_rejects_non_list_hints(tmp_path):
    path = tmp_path / "models.json"
    path.write_text(
        json.dumps({"candidates": [{"label": "x", "hints": "x", "fallback": "x"}]}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="списками"):
        compare_models.load_candidates(path)


def test_load_candidates_rejects_duplicate_labels(tmp_path):
    path = tmp_path / "models.json"
    path.write_text(
        json.dumps(
            [
                {"label": "x", "hints": ["x"], "fallback": "x"},
                {"label": "x", "hints": ["x2"], "fallback": "x2"},
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="повторяющаяся"):
        compare_models.load_candidates(path)


def test_load_candidates_requires_all_fields(tmp_path):
    path = tmp_path / "models.json"
    path.write_text(
        json.dumps({"candidates": [{"label": "x"}]}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="label, hints и fallback"):
        compare_models.load_candidates(path)


def test_default_candidates_come_from_json():
    assert [candidate.label for candidate in CANDIDATES] == [
        "qwen3.5-2b",
        "qwen3-4b",
        "qwen3.5-4b",
        "lfm3-1.7b",
    ]


def test_resolve_models_accepts_custom_candidates():
    custom = (compare_models.Candidate("new-model", ("new-model",), "org/new-model"),)

    models, missing = resolve_models(["org/new-model"], candidates=custom)

    assert [(item.label, item.model_id) for item in models] == [
        ("new-model", "org/new-model")
    ]
    assert missing == []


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


def test_prepare_chroma_dir_is_fresh_per_model(tmp_path):
    model_dir = tmp_path / "qwen3-4b"
    stale = model_dir / "chroma_db" / "old.sqlite"
    stale.parent.mkdir(parents=True)
    stale.write_text("old", encoding="utf-8")

    path = compare_models.prepare_chroma_dir(model_dir)

    assert path == model_dir / "chroma_db"
    assert path.is_dir()
    assert not stale.exists()


def test_write_comparison_includes_infra_and_stage_columns(tmp_path):
    run = ModelRun(
        entry=ResolvedModel("qwen3-4b", "qwen/qwen3-4b"),
        outdir=tmp_path / "qwen3-4b",
        summary={
            "pass_rate": 50.0,
            "passed": 1,
            "scored": 2,
            "pass_rate_no_infra": 100.0,
            "passed_no_infra": 1,
            "scored_no_infra": 1,
            "infra_failures": 1,
            "model_failures": 0,
            "stages": {
                "llm": {"seconds": 2.5, "calls": 2},
                "search_videos": {"seconds": 0.4, "calls": 1},
                "index_video": {"seconds": 1.2, "calls": 1},
                "vector_search": {"seconds": 0.1, "calls": 1},
                "rerank": {"seconds": 0.3, "calls": 1},
            },
        },
        scenarios=[
            {
                "id": "scen_05",
                "type": "injection",
                "status": "FAIL",
                "quality": "FAIL",
                "judge_score": None,
                "infra_error": "index_video: 429",
                "failed_checks": ["tools"],
            }
        ],
    )

    paths = write_comparison([run], tmp_path)

    payload = json.loads(paths["json"].read_text(encoding="utf-8"))
    row = payload["rows"][0]
    assert row["rule_pass_rate_no_infra"] == 100.0
    assert row["infra_failures"] == 1
    assert row["stage_llm_sec"] == 2.5
    assert row["stage_rerank_sec"] == 0.3
    assert (
        payload["scenarios"]["scen_05"]["qwen3-4b"]["infra_error"]
        == "index_video: 429"
    )
    assert "rule_pass_rate_no_infra" in paths["csv"].read_text(encoding="utf-8-sig")
    assert "429" in paths["scenarios"].read_text(encoding="utf-8-sig")
