"""Регрессионный прогон агента по золотому набору сценариев.

Запуск из корня проекта::

    uv run python -m scripts.run_eval
    uv run python -m scripts.run_eval --only normal,comparison
    uv run python -m scripts.run_eval --limit 3 --fail-under 70

Это ручная проверка, а не unit-тест: нужны интернет, запущенный
OpenAI-совместимый сервер и локальные модели. Результаты складываются в
``eval_results/<дата>/``: полный JSON, сводка JSON и CSV для Excel.
"""

import argparse
import os
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

# Отдельный SQLite-чекпоинтер: прогоны не должны попадать в историю чата.
# Переменная выставляется до импорта config, где читаются настройки.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("CHECKPOINT_DB", str(PROJECT_ROOT / "eval_memory.db"))

from langchain_core.messages import HumanMessage  # noqa: E402

from youtube_rag.evaluation import (  # noqa: E402
    DEFAULT_RESULTS_DIR,
    DEFAULT_SCENARIOS_PATH,
    Scenario,
    ScenarioResult,
    evaluate,
    load_scenarios,
    save_report,
    summarize,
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
        help="Вернуть код 1, если pass rate ниже этого процента",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Показать сценарии с правилами и выйти",
    )
    return parser.parse_args()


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


def run_scenario(app, scenario: Scenario) -> ScenarioResult:
    """Прогоняет сценарий (и его историю) в отдельном thread_id."""
    thread_id = f"eval_{scenario.id}_{uuid.uuid4().hex[:8]}"
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": RECURSION_LIMIT,
    }

    started = time.perf_counter()
    state = None
    error: str | None = None
    try:
        # history нужен для follow-up: все реплики идут в одну ветку диалога.
        for turn in (*scenario.history, scenario.prompt):
            state = app.invoke(
                {"messages": [HumanMessage(content=turn)]},
                config,
            )
        messages = state.get("messages", []) if state else []
    except Exception as exc:  # harness должен продолжить остальные сценарии
        messages = []
        error = f"{type(exc).__name__}: {exc}"

    return evaluate(
        scenario,
        messages,
        elapsed=time.perf_counter() - started,
        error=error,
    )


def print_result(result: ScenarioResult) -> None:
    icon = STATUS_ICONS[result.status]
    print(
        f"{icon} {result.scenario.id} [{result.scenario.type}] — "
        f"{result.elapsed:.1f} с"
    )
    if result.error:
        print(f"   ошибка: {result.error}")
    if result.failed_checks:
        print(f"   провалено: {', '.join(result.failed_checks)}")
    if result.status != "PASS" or result.scenario.review_required:
        preview = " ".join(result.answer.split())
        print(f"   ответ: {preview[:300]}")


def main() -> int:
    args = parse_args()
    scenarios = select_scenarios(
        load_scenarios(args.scenarios),
        args.only,
        args.limit,
    )
    outdir = args.outdir or (
        DEFAULT_RESULTS_DIR / datetime.now().strftime("%Y%m%d-%H%M%S")
    )

    if args.list:
        for scenario in scenarios:
            history = " → ".join(scenario.history)
            prefix = f"[{history}] " if history else ""
            print(f"{scenario.id:8} {scenario.type:14} {prefix}{scenario.prompt}")
        return 0

    print(f"🚀 Прогон {len(scenarios)} сценариев")
    print("   LLM и инструменты — реальные, без моков")

    # Импорт здесь, чтобы `--list` не тянул ChromaDB, torch и инструменты.
    from youtube_rag.agent.graph import get_app

    app = get_app()
    results: list[ScenarioResult] = []

    for number, scenario in enumerate(scenarios, 1):
        print(f"\n--- [{number}/{len(scenarios)}] {scenario.id} ({scenario.type}) ---")
        print(f"Вопрос: {scenario.prompt}")
        if scenario.history:
            print(f"История: {scenario.history}")
        result = run_scenario(app, scenario)
        results.append(result)
        print_result(result)

    summary = summarize(results)
    paths = save_report(results, outdir)

    print("\n" + "=" * 60)
    print(
        f"📊 Pass rate: {summary['pass_rate']}% "
        f"({summary['passed']}/{summary['scored']})"
    )
    if summary["review"]:
        print(f"👀 На ручной разбор: {summary['review']}")
    print(f"⏱ Среднее время: {summary['avg_seconds']} с")

    print("По типам:")
    for type_name, stats in sorted(summary["by_type"].items()):
        print(f"   {type_name:16} {stats['passed']}/{stats['total']}")

    print("По проверкам:")
    for check_name, stats in sorted(summary["by_check"].items()):
        print(f"   {check_name:16} {stats['passed']}/{stats['total']}")

    print(f"\nОтчёт: {paths['csv']}")
    print(f"Детали: {paths['json']}")

    if args.fail_under is not None and summary["pass_rate"] < args.fail_under:
        print(f"\n❌ Pass rate ниже порога {args.fail_under}%")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
