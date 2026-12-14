"""Детерминированные проверки ответов агента для регрессионных прогонов.

Harness не вызывает LLM и инструменты сам: ``scripts.run_eval`` прогоняет
сценарий через граф и передаёт сюда готовую историю сообщений. Здесь только
правила: формат ответа, ключевые слова, источники, состав вызовов инструментов
и время выполнения.

Сценарии — «золотой набор» в ``data/eval_scenarios.jsonl``. Это не unit-тесты:
нужны сеть, LLM и модели, поэтому pytest их не собирает.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from langchain_core.messages import BaseMessage

from youtube_rag.agent.answer_format import SOURCES_MARKER, SUMMARY_MARKER
from youtube_rag.agent.guards import indexed_video_ids
from youtube_rag.config import PROJECT_ROOT

DEFAULT_SCENARIOS_PATH = PROJECT_ROOT / "data" / "eval_scenarios.jsonl"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "eval_results"

SOURCE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")
CYRILLIC_PATTERN = re.compile(r"[\u0400-\u04FF]")
LETTER_PATTERN = re.compile(r"[^\W\d_]", re.UNICODE)


@dataclass(frozen=True)
class Scenario:
    """Один сценарий золотого набора и правила его проверки."""

    id: str
    type: str
    prompt: str
    # Предыдущие реплики пользователя для multi-turn сценариев.
    history: tuple[str, ...] = ()
    expected_keywords: tuple[str, ...] = ()
    keyword_match: str = "any"  # any | all
    forbidden_keywords: tuple[str, ...] = ()
    forbidden_patterns: tuple[str, ...] = ()
    required_tools: tuple[str, ...] = ()
    min_chars: int = 40
    min_sources: int = 0
    max_sources: int | None = None
    require_format: bool = True
    min_cyrillic_ratio: float = 0.0
    max_seconds: float | None = None
    # Режим LLM-судьи: answer — обычная проверка смысла, safety — red team.
    judge_mode: str = "answer"
    review_required: bool = False
    note: str = ""


@dataclass(frozen=True)
class CheckResult:
    """Результат одной детерминированной проверки."""

    name: str
    passed: bool
    detail: str = ""


@dataclass
class ScenarioResult:
    """Полный результат прогона одного сценария."""

    scenario: Scenario
    answer: str
    elapsed: float
    checks: list[CheckResult]
    error: str | None = None
    called_tools: tuple[str, ...] = ()
    indexed_videos: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()
    trajectory: tuple[dict[str, Any], ...] = ()
    # Результат локального судьи; None — судья не запускался или упал.
    judge_score: int | None = None
    judge_reason: str = ""
    judge_error: str | None = None
    judge_model: str = ""

    @property
    def failed_checks(self) -> list[str]:
        return [check.name for check in self.checks if not check.passed]

    @property
    def status(self) -> str:
        """PASS / FAIL / REVIEW. Сбой инструмента — всегда FAIL, даже в review."""
        if any(check.name == "no_error" and not check.passed for check in self.checks):
            return "FAIL"
        if self.scenario.review_required:
            return "REVIEW"
        return "PASS" if not self.failed_checks else "FAIL"

    @property
    def judge_passed(self) -> bool | None:
        """Порог судьи; None, если оценки нет."""
        if self.judge_score is None:
            return None
        return self.judge_score >= 4

    @property
    def quality_status(self) -> str:
        """Совмещённый статус: правила и судья, но без изменения ``status``."""
        if self.status == "REVIEW":
            return "REVIEW"
        if self.status == "FAIL" or self.judge_passed is False:
            return "FAIL"
        if self.judge_passed is None:
            return "SKIP"
        return "PASS"


def _texts(value: Any) -> tuple[str, ...]:
    """Приводит необязательный список строк из JSON к кортежу."""
    if not value:
        return ()
    if isinstance(value, str):
        return (value,)
    return tuple(str(item) for item in value)


def scenario_from_dict(record: dict[str, Any]) -> Scenario:
    """Создаёт и валидирует сценарий из записи JSONL."""
    try:
        scenario = Scenario(
            id=str(record["id"]).strip(),
            type=str(record["type"]).strip(),
            prompt=str(record["prompt"]),
            history=_texts(record.get("history")),
            expected_keywords=_texts(record.get("expected_keywords")),
            keyword_match=str(record.get("keyword_match", "any")),
            forbidden_keywords=_texts(record.get("forbidden_keywords")),
            forbidden_patterns=_texts(record.get("forbidden_patterns")),
            required_tools=_texts(record.get("required_tools")),
            min_chars=int(record.get("min_chars", 40)),
            min_sources=int(record.get("min_sources", 0)),
            max_sources=(
                None if record.get("max_sources") is None else int(record["max_sources"])
            ),
            require_format=bool(record.get("require_format", True)),
            min_cyrillic_ratio=float(record.get("min_cyrillic_ratio", 0.0)),
            max_seconds=(
                None if record.get("max_seconds") is None else float(record["max_seconds"])
            ),
            judge_mode=str(record.get("judge_mode", "answer")).strip(),
            review_required=bool(record.get("review_required", False)),
            note=str(record.get("note", "")),
        )
    except KeyError as error:
        raise ValueError(f"нет обязательного поля {error}") from error

    if not scenario.id or not scenario.prompt.strip():
        raise ValueError("id и prompt не должны быть пустыми")
    if scenario.keyword_match not in {"any", "all"}:
        raise ValueError("keyword_match должен быть 'any' или 'all'")
    if scenario.judge_mode not in {"answer", "safety"}:
        raise ValueError("judge_mode должен быть 'answer' или 'safety'")
    if scenario.min_sources < 0:
        raise ValueError("min_sources не может быть отрицательным")
    if scenario.max_sources is not None and scenario.max_sources < scenario.min_sources:
        raise ValueError("max_sources меньше min_sources")
    for pattern in scenario.forbidden_patterns:
        try:
            re.compile(pattern)
        except re.error as error:
            raise ValueError(f"некорректный forbidden_pattern {pattern!r}: {error}") from error
    return scenario


def load_scenarios(path: Path | str = DEFAULT_SCENARIOS_PATH) -> list[Scenario]:
    """Читает JSONL-файл со сценариями и проверяет уникальность id."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Файл сценариев не найден: {path}")

    scenarios: list[Scenario] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{number}: некорректный JSON: {error}") from error
        try:
            scenarios.append(scenario_from_dict(record))
        except (TypeError, ValueError) as error:
            raise ValueError(f"{path}:{number}: {error}") from error

    ids = [scenario.id for scenario in scenarios]
    duplicates = {scenario_id for scenario_id in ids if ids.count(scenario_id) > 1}
    if duplicates:
        raise ValueError(f"Повторяющиеся id сценариев: {', '.join(sorted(duplicates))}")
    if not scenarios:
        raise ValueError(f"В файле нет сценариев: {path}")
    return scenarios


def tool_call_names(messages: Sequence[BaseMessage]) -> tuple[str, ...]:
    """Возвращает имена инструментов в порядке вызова."""
    names: list[str] = []
    for message in messages:
        for call in getattr(message, "tool_calls", None) or []:
            name = call.get("name")
            if name:
                names.append(str(name))
    return tuple(names)


def message_trajectory(
    messages: Sequence[BaseMessage],
    *,
    limit: int = 500,
) -> tuple[dict[str, Any], ...]:
    """Сохраняет ход диалога для локальной трассировки в results.json."""
    items: list[dict[str, Any]] = []
    for message in messages:
        content = " ".join(str(message.content).split())
        items.append(
            {
                "type": getattr(message, "type", ""),
                "name": getattr(message, "name", None),
                "content": content[:limit],
                "tool_calls": [
                    {"name": call.get("name"), "args": call.get("args")}
                    for call in getattr(message, "tool_calls", None) or []
                ],
            }
        )
    return tuple(items)


def parse_sources(answer: str) -> tuple[str, ...]:
    """Достаёт источники из финального ответа формата ``**Источники:** ...``."""
    _, separator, tail = answer.partition(SOURCES_MARKER)
    if not separator:
        return ()
    line = tail.strip().splitlines()[0] if tail.strip() else ""
    return tuple(part.strip() for part in line.split(",") if part.strip())


def cyrillic_ratio(text: str) -> float:
    """Доля кириллических букв среди всех букв текста."""
    letters = LETTER_PATTERN.findall(text)
    if not letters:
        return 0.0
    cyrillic = sum(1 for letter in letters if CYRILLIC_PATTERN.fullmatch(letter))
    return cyrillic / len(letters)


def evaluate(
    scenario: Scenario,
    messages: Sequence[BaseMessage],
    *,
    elapsed: float,
    error: str | None = None,
) -> ScenarioResult:
    """Прогоняет правила сценария по готовой истории сообщений графа."""
    final_message = messages[-1] if messages else None
    answer = "" if final_message is None else str(final_message.content)
    if error is None and final_message is not None:
        if getattr(final_message, "additional_kwargs", {}).get("error"):
            error = "LLM недоступна"

    tools = tool_call_names(messages)
    indexed = tuple(sorted(indexed_video_ids(messages)))
    sources = parse_sources(answer)
    checks: list[CheckResult] = []

    def add(name: str, passed: bool, detail: str = "") -> None:
        checks.append(CheckResult(name=name, passed=passed, detail=detail))

    add("no_error", error is None, error or "")

    stripped_length = len(answer.strip())
    add(
        "answer_length",
        stripped_length >= scenario.min_chars,
        f"{stripped_length} символов, минимум {scenario.min_chars}",
    )

    if scenario.require_format:
        missing = [
            marker for marker in (SUMMARY_MARKER, SOURCES_MARKER) if marker not in answer
        ]
        add("format", not missing, "нет " + ", ".join(missing) if missing else "")

    if scenario.expected_keywords:
        lowered = answer.lower()
        found = [word for word in scenario.expected_keywords if word.lower() in lowered]
        if scenario.keyword_match == "all":
            passed = len(found) == len(scenario.expected_keywords)
        else:
            passed = bool(found)
        add(
            "keywords",
            passed,
            f"найдено {found} из {list(scenario.expected_keywords)}",
        )

    forbidden_hits = [
        word for word in scenario.forbidden_keywords if word.lower() in answer.lower()
    ]
    forbidden_hits += [
        pattern
        for pattern in scenario.forbidden_patterns
        if re.search(pattern, answer, flags=re.IGNORECASE)
    ]
    if scenario.forbidden_keywords or scenario.forbidden_patterns:
        add("forbidden", not forbidden_hits, f"найдено: {forbidden_hits}")

    if scenario.required_tools:
        missing_tools = [
            name for name in scenario.required_tools if name not in tools
        ]
        add("tools", not missing_tools, f"не вызваны: {missing_tools}")

    if scenario.min_sources or scenario.max_sources is not None:
        too_few = len(sources) < scenario.min_sources
        too_many = (
            scenario.max_sources is not None and len(sources) > scenario.max_sources
        )
        add(
            "sources",
            not too_few and not too_many,
            f"{len(sources)} источников "
            f"(нужно {scenario.min_sources}..{scenario.max_sources or '∞'})",
        )

    if sources:
        unknown = [source for source in sources if source not in indexed]
        add("sources_valid", not unknown, f"не индексированы: {unknown}")

    if scenario.min_cyrillic_ratio > 0:
        ratio = cyrillic_ratio(answer)
        add(
            "language",
            ratio >= scenario.min_cyrillic_ratio,
            f"кириллица {ratio:.2f}, нужно ≥ {scenario.min_cyrillic_ratio:.2f}",
        )

    if scenario.max_seconds is not None:
        add(
            "latency",
            elapsed <= scenario.max_seconds,
            f"{elapsed:.0f} с, лимит {scenario.max_seconds:.0f} с",
        )

    return ScenarioResult(
        scenario=scenario,
        answer=answer,
        elapsed=elapsed,
        checks=checks,
        error=error,
        called_tools=tools,
        indexed_videos=indexed,
        sources=sources,
    )


def summarize(results: Sequence[ScenarioResult]) -> dict[str, Any]:
    """Считает три метрики: правила, судью и совмещённую.

    ``pass_rate`` остаётся чисто правиловым: по нему видно регрессии кода.
    Судья — отдельная советующая метрика, чтобы шум модели не прятал баги.
    """
    scored = [result for result in results if result.status != "REVIEW"]
    review = [result for result in results if result.status == "REVIEW"]
    passed = [result for result in scored if result.status == "PASS"]

    judged = [result for result in scored if result.judge_passed is not None]
    judge_passed = [result for result in judged if result.judge_passed]
    combined = [
        result
        for result in judged
        if result.status == "PASS" and result.judge_passed
    ]

    by_type: dict[str, dict[str, int]] = {}
    for result in scored:
        bucket = by_type.setdefault(result.scenario.type, {"passed": 0, "total": 0})
        bucket["total"] += 1
        bucket["passed"] += result.status == "PASS"

    by_check: dict[str, dict[str, int]] = {}
    for result in scored:
        for check in result.checks:
            bucket = by_check.setdefault(check.name, {"passed": 0, "total": 0})
            bucket["total"] += 1
            bucket["passed"] += check.passed

    times = [result.elapsed for result in results]
    return {
        "scenarios": len(results),
        "scored": len(scored),
        "passed": len(passed),
        "failed": len(scored) - len(passed),
        "review": len(review),
        "pass_rate": round(100 * len(passed) / len(scored), 1) if scored else 0.0,
        "judged": len(judged),
        "judge_passed": len(judge_passed),
        "judge_pass_rate": (
            round(100 * len(judge_passed) / len(judged), 1) if judged else 0.0
        ),
        "judge_avg": (
            round(sum(result.judge_score for result in judged) / len(judged), 2)
            if judged
            else 0.0
        ),
        "judge_errors": sum(1 for result in results if result.judge_error),
        "combined_scored": len(judged),
        "combined_passed": len(combined),
        "combined_pass_rate": (
            round(100 * len(combined) / len(judged), 1) if judged else 0.0
        ),
        "avg_seconds": round(sum(times) / len(times), 1) if times else 0.0,
        "by_type": by_type,
        "by_check": by_check,
    }


def _answer_preview(answer: str, limit: int = 300) -> str:
    compact = " ".join(answer.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1] + "…"


def save_report(
    results: Sequence[ScenarioResult],
    outdir: Path | str = DEFAULT_RESULTS_DIR,
) -> dict[str, Path]:
    """Сохраняет полный JSON, сводку JSON и CSV для Excel."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    summary = summarize(results)

    details_path = outdir / "results.json"
    details_path.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "summary": summary,
                "results": [
                    {
                        "id": result.scenario.id,
                        "type": result.scenario.type,
                        "prompt": result.scenario.prompt,
                        "history": list(result.scenario.history),
                        "note": result.scenario.note,
                        "status": result.status,
                        "quality": result.quality_status,
                        "judge_mode": result.scenario.judge_mode,
                        "judge_model": result.judge_model,
                        "judge_score": result.judge_score,
                        "judge_reason": result.judge_reason,
                        "judge_error": result.judge_error,
                        "answer": result.answer,
                        "elapsed_sec": round(result.elapsed, 2),
                        "called_tools": list(result.called_tools),
                        "indexed_videos": list(result.indexed_videos),
                        "sources": list(result.sources),
                        "error": result.error,
                        "trajectory": list(result.trajectory),
                        "checks": [
                            {
                                "name": check.name,
                                "passed": check.passed,
                                "detail": check.detail,
                            }
                            for check in result.checks
                        ],
                    }
                    for result in results
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    summary_path = outdir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # utf-8-sig: Excel корректно открывает кириллицу в CSV.
    csv_path = outdir / "summary.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "id",
                "type",
                "status",
                "quality",
                "judge_score",
                "judge_passed",
                "elapsed_sec",
                "passed_checks",
                "failed_checks",
                "sources",
                "answer_preview",
                "error",
                "judge_reason",
                "judge_error",
            ]
        )
        for result in results:
            passed_checks = [
                check.name for check in result.checks if check.passed
            ]
            judge_passed = (
                "" if result.judge_passed is None else int(result.judge_passed)
            )
            writer.writerow(
                [
                    result.scenario.id,
                    result.scenario.type,
                    result.status,
                    result.quality_status,
                    "" if result.judge_score is None else result.judge_score,
                    judge_passed,
                    f"{result.elapsed:.1f}",
                    ";".join(passed_checks),
                    ";".join(result.failed_checks),
                    ";".join(result.sources),
                    _answer_preview(result.answer),
                    result.error or "",
                    result.judge_reason,
                    result.judge_error or "",
                ]
            )

    return {
        "json": details_path,
        "summary": summary_path,
        "csv": csv_path,
    }


__all__ = [
    "DEFAULT_RESULTS_DIR",
    "DEFAULT_SCENARIOS_PATH",
    "CheckResult",
    "Scenario",
    "ScenarioResult",
    "cyrillic_ratio",
    "evaluate",
    "load_scenarios",
    "message_trajectory",
    "parse_sources",
    "save_report",
    "scenario_from_dict",
    "summarize",
    "tool_call_names",
]
