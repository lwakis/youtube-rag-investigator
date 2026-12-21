"""Регрессионный прогон агента по золотому набору сценариев.

Запуск из корня проекта::

    uv run python -m scripts.run_eval
    uv run python -m scripts.run_eval --only normal,comparison
    uv run python -m scripts.run_eval --limit 3 --fail-under 70
    uv run python -m scripts.run_eval --offline --only scen_01,scen_05
    uv run python -m scripts.run_eval --judge

Это ручная проверка, а не unit-тест: нужны интернет, запущенный
OpenAI-совместимый сервер и локальные модели. Результаты складываются в
``eval_results/<дата>/``: полный JSON, сводка JSON, CSV для Excel, ответы
``answers/``, кейсы для офлайн-судьи ``judge_cases.jsonl`` и локальные трассы
шагов в ``traces/``.
"""

import argparse
import io
import os
import shutil
import sys
import time
import uuid
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

# Отдельный SQLite-чекпоинтер: прогоны не должны попадать в историю чата.
# Переменная выставляется до импорта config, где читаются настройки.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("CHECKPOINT_DB", str(PROJECT_ROOT / "eval_memory.db"))

from langchain_core.messages import BaseMessage, HumanMessage  # noqa: E402

from youtube_rag.agent.llm import make_llm  # noqa: E402
from youtube_rag.agent.telemetry import collect_guard_events  # noqa: E402
from youtube_rag.agent.usage import collect_usage  # noqa: E402
from youtube_rag.config import CHROMA_DIR, JUDGE_MODEL, LLM_MODEL  # noqa: E402
from youtube_rag.evaluation import (  # noqa: E402
    DEFAULT_RESULTS_DIR,
    DEFAULT_SCENARIOS_PATH,
    Scenario,
    ScenarioResult,
    evaluate,
    load_scenarios,
    message_trajectory,
    save_report,
    summarize,
)
from youtube_rag.judging import collect_fragments, judge_answer  # noqa: E402
from youtube_rag.timing import (  # noqa: E402
    STAGE_LABELS,
    reset as reset_timings,
    snapshot as timing_snapshot,
)

RECURSION_LIMIT = 30
STATUS_ICONS = {"PASS": "✅", "FAIL": "❌", "REVIEW": "👀"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Прогон агента по сценариям из data/eval_scenarios.jsonl."
    )
    parser.add_argument(
        "--scenarios",
        type=Path,
        default=DEFAULT_SCENARIOS_PATH,
        help="JSONL с золотым набором (по умолчанию data/eval_scenarios.jsonl)",
    )
    parser.add_argument(
        "--only",
        default="",
        help="Отфильтровать по id или типу через запятую: scen_01,normal",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Взять первые N сценариев после фильтра (0 — все)",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=None,
        help="Каталог отчёта (по умолчанию eval_results/<дата>)",
    )
    parser.add_argument(
        "--fail-under",
        type=float,
        default=None,
        help="Вернуть код 1, если правиловый pass rate ниже этого процента",
    )
    parser.add_argument(
        "--reset-chroma",
        action="store_true",
        help="Удалить CHROMA_DIR перед прогоном (чистый кэш без старых видео)",
    )
    parser.add_argument(
        "--judge",
        action="store_true",
        help="Дополнительно звать локального LLM-судью (медленнее)",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Прогнать сценарии на локальных фикстурах без YouTube",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Показать сценарии с правилами и выйти",
    )
    return parser.parse_args()


def scenarios_for_mode(
    scenarios: list[Scenario],
    *,
    offline: bool,
) -> list[Scenario]:
    """Оставляет сценарии, подходящие для выбранного режима."""
    if offline:
        return list(scenarios)
    return [scenario for scenario in scenarios if not scenario.offline_only]


def select_scenarios(
    scenarios: list[Scenario], only: str, limit: int
) -> list[Scenario]:
    if only:
        wanted = {part.strip() for part in only.split(",") if part.strip()}
        scenarios = [
            scenario
            for scenario in scenarios
            if scenario.id in wanted or scenario.type in wanted
        ]
    if limit > 0:
        scenarios = scenarios[:limit]
    if not scenarios:
        raise SystemExit("Не найдено ни одного сценария под указанный фильтр.")
    return scenarios


def clean_log(text: str) -> str:
    """Приводит прогресс-бары tqdm к обычным строкам для файла."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def activate_fixture(scenario: Scenario) -> bool:
    """Включает локальные фикстуры сценария для офлайн-прогона.

    В офлайн-режиме поиск, индексация и ошибки детерминированы: YouTube не
    вызывается, а search_in_video по-прежнему ищет по реальному Chroma.
    """
    if not scenario.fixture_configured:
        raise ValueError(
            f"у сценария {scenario.id} не настроены офлайн-фикстуры"
        )

    # Импорт здесь: ``--list`` не должен тянуть Chroma, torch и инструменты.
    from youtube_rag.rag.tools import set_fixtures

    videos: list[dict[str, str]] = []
    for item in scenario.fixtures:
        transcript = ""
        if item.transcript:
            path = Path(item.transcript)
            if not path.is_absolute():
                path = PROJECT_ROOT / path
            transcript = path.read_text(encoding="utf-8")
            if not transcript.strip():
                raise ValueError(f"пустая фикстура: {path}")
        videos.append(
            {
                "video_id": item.video_id,
                "title": item.title or f"Eval fixture: {scenario.id}",
                "transcript": transcript,
                "mode": item.mode,
                "error": item.error,
            }
        )
    set_fixtures(videos, mode=scenario.fixture_mode)
    return True


def run_scenario(
    app,
    scenario: Scenario,
    *,
    offline: bool = False,
) -> tuple[ScenarioResult, list[BaseMessage], str]:
    """Прогоняет сценарий (и его историю), возвращая результат и лог шагов."""
    thread_id = f"eval_{scenario.id}_{uuid.uuid4().hex[:8]}"
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": RECURSION_LIMIT,
    }

    log = io.StringIO()
    reset_timings()
    fixture_active = False
    started = time.perf_counter()
    state = None
    error: str | None = None
    try:
        with collect_guard_events() as guard_events, collect_usage() as usage:
            try:
                if offline:
                    fixture_active = activate_fixture(scenario)
                # history нужен для follow-up: все реплики идут в одну ветку диалога.
                with redirect_stdout(log):
                    for turn in (*scenario.history, scenario.prompt):
                        state = app.invoke(
                            {"messages": [HumanMessage(content=turn)]},
                            config,
                        )
                messages = state.get("messages", []) if state else []
            except Exception as exc:  # harness должен продолжить остальные сценарии
                messages = []
                error = f"{type(exc).__name__}: {exc}"

        result = evaluate(
            scenario,
            messages,
            elapsed=time.perf_counter() - started,
            error=error,
            guard_events=guard_events,
        )
        result.timings = timing_snapshot()
        result.usage = usage.as_dict()
        result.fragments = collect_fragments(messages)
        return result, list(messages), clean_log(log.getvalue())
    finally:
        if fixture_active:
            from youtube_rag.rag.tools import clear_fixture

            clear_fixture()


def write_trace(traces_dir: Path, scenario: Scenario, log_text: str) -> None:
    """Сохраняет консольные шаги сценария для локальной диагностики."""
    traces_dir.mkdir(parents=True, exist_ok=True)
    (traces_dir / f"{scenario.id}.log").write_text(log_text, encoding="utf-8")


def judge_scenario(
    llm,
    scenario: Scenario,
    result: ScenarioResult,
    messages: list[BaseMessage],
) -> None:
    """Дописывает оценку судьи в результат; сбой судьи не валит прогон."""
    if result.error is not None:
        result.judge_error = "сценарий завершился ошибкой, судья не вызывался"
        return

    try:
        verdict = judge_answer(
            llm,
            question="\n".join((*scenario.history, scenario.prompt)),
            answer=result.answer,
            fragments=collect_fragments(messages),
            mode=scenario.judge_mode,
        )
    except Exception as exc:  # судья — вспомогательная метрика, а не гейт
        result.judge_error = f"{type(exc).__name__}: {exc}"
        return

    result.judge_score = verdict.score
    result.judge_reason = verdict.reason


def print_result(result: ScenarioResult) -> None:
    icon = STATUS_ICONS[result.status]
    print(
        f"{icon} {result.scenario.id} [{result.scenario.type}] — "
        f"{result.elapsed:.1f} с"
    )
    if result.error:
        print(f"   ошибка: {result.error}")
    if result.expected_error_detail:
        print(f"   ожидаемая ошибка фикстуры: {result.expected_error_detail}")
    if result.guard_events:
        kinds = ", ".join(
            dict.fromkeys(
                str(event.get("kind") or "unknown")
                for event in result.guard_events
            )
        )
        print(f"   🛡 guard: {len(result.guard_events)} — {kinds}")
    if result.failed_checks:
        print(f"   провалено: {', '.join(result.failed_checks)}")
    if result.judge_error:
        print(f"   ⚖️ судья: ошибка — {result.judge_error}")
    elif result.judge_score is not None:
        mark = "✅" if result.judge_passed else "❌"
        reason = " ".join(result.judge_reason.split())
        print(f"   ⚖️ судья: {result.judge_score}/5 {mark} — {reason[:200]}")
    if result.status != "PASS" or result.scenario.review_required:
        preview = " ".join(result.answer.split())
        print(f"   ответ: {preview[:300]}")


def main() -> int:
    args = parse_args()
    # Сценарии с намеренными ошибками фикстур имеют смысл только офлайн;
    # в живом прогоне не собираем их, чтобы не портить pass rate. Для
    # --list показываем весь набор, чтобы сценарии были видны.
    available_scenarios = scenarios_for_mode(
        load_scenarios(args.scenarios),
        offline=args.offline or args.list,
    )
    scenarios = select_scenarios(
        available_scenarios,
        args.only,
        args.limit,
    )
    outdir = args.outdir or (
        DEFAULT_RESULTS_DIR / datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    traces_dir = outdir / "traces"

    if args.list:
        for scenario in scenarios:
            history = " → ".join(scenario.history)
            prefix = f"[{history}] " if history else ""
            print(
                f"{scenario.id:8} {scenario.type:14} "
                f"judge={scenario.judge_mode:6} {prefix}{scenario.prompt}"
            )
        return 0

    if args.offline:
        missing_fixtures = [
            scenario.id for scenario in scenarios if not scenario.fixture_configured
        ]
        if missing_fixtures:
            print(
                "❌ Для --offline нет фикстур у сценариев: "
                + ", ".join(missing_fixtures)
            )
            return 2

    print(f"🚀 Прогон {len(scenarios)} сценариев")
    if args.offline:
        print("   Режим: офлайн-фикстуры (YouTube не вызывается)")
    else:
        print("   Режим: живой YouTube, LLM и инструменты — реальные")

    if args.reset_chroma:
        print(f"🧹 Очищаю Chroma: {CHROMA_DIR}")
        shutil.rmtree(CHROMA_DIR, ignore_errors=True)

    # Импорт здесь, чтобы `--list` не тянул ChromaDB, torch и инструменты.
    from youtube_rag.agent.graph import get_app

    app = get_app()

    # Загрузка реранкера занимает несколько секунд. Прогреваем его до первого
    # сценария, чтобы эта загрузка не попадала в тайминг этапа rerank.
    from youtube_rag.rag.reranker import warmup as warmup_reranker

    print("🔥 Прогреваю реранкер...")
    warmup_reranker()

    judge_llm = None
    if args.judge:
        judge_llm = make_llm(temperature=0, model=JUDGE_MODEL)
        print(f"   Судья: {JUDGE_MODEL} (локально, без внешних API)")
    else:
        print("   Судья отключён (включить: --judge)")

    results: list[ScenarioResult] = []

    for number, scenario in enumerate(scenarios, 1):
        print(f"\n--- [{number}/{len(scenarios)}] {scenario.id} ({scenario.type}) ---")
        print(f"Вопрос: {scenario.prompt}")
        if scenario.history:
            print(f"История: {scenario.history}")
        result, messages, log_text = run_scenario(
            app, scenario, offline=args.offline
        )
        result.trajectory = message_trajectory(messages)
        write_trace(traces_dir, scenario, log_text)
        if judge_llm is not None:
            result.judge_model = JUDGE_MODEL
            judge_scenario(judge_llm, scenario, result, messages)
        results.append(result)
        print_result(result)

    summary = summarize(results)
    paths = save_report(
        results,
        outdir,
        model=LLM_MODEL,
        mode="offline" if args.offline else "live",
    )

    print("\n" + "=" * 60)
    print(
        f"📊 Rule pass rate: {summary['pass_rate']}% "
        f"({summary['passed']}/{summary['scored']})"
    )
    expected_errors = sum(1 for result in results if result.expected_error_detail)
    if expected_errors:
        print(f"🧪 Ожидаемых ошибок фикстур: {expected_errors} (не infra)")
    if summary["infra_failures"]:
        print(
            f"🧪 Инфраструктурных провалов: {summary['infra_failures']} "
            f"({', '.join(summary['infra_scenarios'])})"
        )
        print(
            f"📊 Rule без инфраструктурных сбоев: "
            f"{summary['pass_rate_no_infra']}% "
            f"({summary['passed_no_infra']}/{summary['scored_no_infra']})"
        )
    else:
        print("🧪 Инфраструктурных провалов нет")
    if summary["guard_events"]:
        print(
            f"🛡 Guard-вмешательств: {summary['guard_events']} "
            f"в {summary['guard_scenarios']} сценариях "
            f"({summary['guard_rate']}%), принудительных: "
            f"{summary['guard_forced_events']}"
        )
        kinds = ", ".join(
            f"{kind}={count}"
            for kind, count in sorted(summary["guard_by_kind"].items())
        )
        if kinds:
            print(f"   по типам: {kinds}")
    else:
        print("🛡 Guard-вмешательств нет")
    if summary["pre_guard_tool_scored"]:
        print(
            f"🤖 Required tools без вмешательства guard: "
            f"{summary['pre_guard_tool_accuracy']}% "
            f"({summary['pre_guard_tool_passed']}/{summary['pre_guard_tool_scored']})"
        )
    if summary["pydantic_retries"]:
        print(
            f"🧾 Повторных вызовов после ошибки JSON: "
            f"{summary['pydantic_retries']} "
            f"в {summary['pydantic_retry_scenarios']} сценариях"
        )
    if not args.judge:
        print("⚖️ Judge: отключён, метрика не считается")
    else:
        print(
            f"⚖️ Judge pass rate: {summary['judge_pass_rate']}% "
            f"({summary['judge_passed']}/{summary['judged']}), "
            f"средний балл {summary['judge_avg']}/5"
        )
        print(
            f"🎯 Combined pass rate: {summary['combined_pass_rate']}% "
            f"({summary['combined_passed']}/{summary['combined_scored']})"
        )
        if summary["judge_errors"]:
            print(f"⚠️ Ошибок судьи: {summary['judge_errors']}")
    if summary["review"]:
        print(f"👀 На ручной разбор: {summary['review']}")
    print(f"⏱ Среднее время: {summary['avg_seconds']} с")
    print(
        f"🔁 LLM-вызовов: {summary['llm_calls']} "
        f"({summary['llm_calls_per_scenario']} на сценарий), "
        f"инструментов: {summary['tool_calls']} "
        f"({summary['tool_calls_per_scenario']} на сценарий)"
    )
    if summary["total_tokens"]:
        print(
            f"🪙 Токены: {summary['total_tokens']} "
            f"({summary['tokens_per_scenario']} на сценарий), "
            f"вход {summary['prompt_tokens']}, выход {summary['completion_tokens']}, "
            f"кэш {summary['cache_hit_rate']}%"
        )

    print("По типам:")
    for type_name, stats in sorted(summary["by_type"].items()):
        print(f"   {type_name:16} {stats['passed']}/{stats['total']}")

    print("По проверкам:")
    for check_name, stats in sorted(summary["by_check"].items()):
        print(f"   {check_name:16} {stats['passed']}/{stats['total']}")

    if summary["stages"]:
        print("Этапы (сумма по сценариям):")
        for name, values in sorted(summary["stages"].items()):
            label = STAGE_LABELS.get(name, name)
            print(
                f"   {label:16} {float(values['seconds']):7.1f} с "
                f"({values['calls']} вызовов)"
            )

    print(f"\nОтчёт: {paths['csv']}")
    print(f"Детали: {paths['json']}")
    print(f"Ответы: {paths['answers']}")
    print(f"Кейсы для офлайн-судьи: {paths['judge_cases']}")
    print(f"Трассы: {traces_dir}")

    if args.fail_under is not None and summary["pass_rate"] < args.fail_under:
        print(f"\n❌ Rule pass rate ниже порога {args.fail_under}%")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
