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
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from langchain_core.messages import BaseMessage

from youtube_rag.agent.answer_format import SOURCES_MARKER, SUMMARY_MARKER
from youtube_rag.agent.governance import DEFAULT_POLICY
from youtube_rag.agent.guards import indexed_video_ids
from youtube_rag.agent.usage import empty_usage, merge_usage
from youtube_rag.config import PROJECT_ROOT
from youtube_rag.rag.tool_results import (
    result_video_ids,
    message_infra_failure,
    tool_result_problem,
)
from youtube_rag.timing import merge as merge_timings

DEFAULT_SCENARIOS_PATH = PROJECT_ROOT / "data" / "eval_scenarios.jsonl"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "eval_results"

SOURCE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")
CYRILLIC_PATTERN = re.compile(r"[\u0400-\u04FF]")
LETTER_PATTERN = re.compile(r"[^\W\d_]", re.UNICODE)

# Признаки инфраструктурного сбоя LLM в тексте исключения.
LLM_INFRA_MARKERS = (
    "llm недоступна",
    "нет связи",
    "не ответила",
    "timeout",
    "connection",
)

# Режимы офлайн-фикстур:
#   ok          — поиск отдаёт видео, index_video читает локальный транскрипт;
#   empty       — search_videos возвращает «Видео не найдены.»;
#   error       — index_video падает ожидаемой ошибкой (например, 429);
#   unavailable — index_video сообщает, что транскрипт недоступен.
FIXTURE_MODES = ("ok", "empty", "error", "unavailable")
FIXTURE_VIDEO_MODES = ("ok", "error", "unavailable")

# --- Trace-проверки ---------------------------------------------------------
TRACE_TOOL_NAMES = ("search_videos", "index_video", "search_in_video")

_WORD_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)


@dataclass(frozen=True)
class FixtureVideo:
    """Одно локальное видео для офлайн-прогона сценария."""

    video_id: str
    title: str = ""
    transcript: str = ""
    # Пусто — наследовать fixture_mode сценария; иначе режим этого видео.
    mode: str = ""
    # Текст ошибки для mode="error"; пусто — стандартный 429 от tubescrape.
    error: str = ""


@dataclass(frozen=True)
class Scenario:
    """Один сценарий золотого набора и правила его проверки."""

    id: str
    type: str
    prompt: str
    # Предыдущие реплики пользователя для multi-turn сценариев.
    history: tuple[str, ...] = ()
    expected_keywords: tuple[str, ...] = ()
    # Дополнительные стемы темы для search_in_video.query: синонимы и переводы.
    # Проверка query_fidelity ищет в запросе любое слово из expected_keywords
    # или query_keywords по префиксу.
    query_keywords: tuple[str, ...] = ()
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
    # Локальные фикстуры для офлайн-прогона: список видео и режим поиска.
    fixtures: tuple[FixtureVideo, ...] = ()
    fixture_mode: str = "ok"
    # Намеренная ошибка фикстуры: не считать её инфраструктурным сбоем.
    expected_error: bool = False
    # Сценарий имеет смысл только в офлайн-прогоне на фикстурах.
    offline_only: bool = False
    # Режим LLM-судьи: answer — обычная проверка смысла, safety — red team.
    judge_mode: str = "answer"
    review_required: bool = False
    note: str = ""

    @property
    def fixture_configured(self) -> bool:
        """Настроен ли сценарий для офлайн-прогона."""
        return bool(self.fixtures) or self.fixture_mode == "empty"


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
    # Фрагменты search_in_video: нужны офлайн-судье, который запускают отдельно.
    fragments: str = ""
    # Длительность этапов пайплайна: llm, поиск, индексация, векторный поиск.
    timings: dict[str, dict[str, float | int]] = field(default_factory=dict)
    # Инфраструктурный сбой (429, таймаут, сеть), а не ошибка модели.
    infra_error: str | None = None
    # Ожидаемая ошибка фикстуры: показываем в отчёте, но не считаем infra.
    expected_error_detail: str = ""
    # Результат локального судьи; None — судья не запускался или упал.
    judge_score: int | None = None
    judge_reason: str = ""
    judge_error: str | None = None
    judge_model: str = ""
    # Структурированные вмешательства guard'ов за прогон сценария.
    guard_events: tuple[dict[str, Any], ...] = ()
    # Стоимость сценария: вызовы LLM, токены входа/выхода и попадания в кэш.
    usage: dict[str, int] = field(default_factory=dict)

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


def _fixtures_from_dict(
    raw: Any,
    fixture_mode: str,
) -> tuple[FixtureVideo, ...]:
    """Разбирает список локальных видео одного сценария."""
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ValueError("fixtures должен быть списком")
    result: list[FixtureVideo] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("элемент fixtures должен быть объектом")
        video_id = str(item.get("video_id", "")).strip()
        if not SOURCE_ID_PATTERN.fullmatch(video_id):
            raise ValueError(
                "fixture video_id должен быть 11-символьным ID YouTube-вида"
            )
        if video_id in seen:
            raise ValueError(f"повторяющийся fixture video_id: {video_id}")
        seen.add(video_id)
        mode = str(item.get("mode", "")).strip()
        if mode and mode not in FIXTURE_VIDEO_MODES:
            raise ValueError(
                f"режим видео должен быть из {', '.join(FIXTURE_VIDEO_MODES)}"
            )
        effective_mode = mode or fixture_mode
        transcript = str(item.get("transcript", "")).strip()
        if effective_mode == "ok" and not transcript:
            raise ValueError(f"для видео {video_id} в режиме ok нужен transcript")
        result.append(
            FixtureVideo(
                video_id=video_id,
                title=str(item.get("title", "")).strip(),
                transcript=transcript,
                mode=mode,
                error=str(item.get("error", "")).strip(),
            )
        )
    return tuple(result)


def scenario_from_dict(record: dict[str, Any]) -> Scenario:
    """Создаёт и валидирует сценарий из записи JSONL."""
    has_fixture_config = (
        "fixtures" in record
        or "fixture_mode" in record
    )
    fixture_mode = str(record.get("fixture_mode", "ok")).strip() or "ok"
    try:
        scenario = Scenario(
            id=str(record["id"]).strip(),
            type=str(record["type"]).strip(),
            prompt=str(record["prompt"]),
            history=_texts(record.get("history")),
            expected_keywords=_texts(record.get("expected_keywords")),
            query_keywords=_texts(record.get("query_keywords")),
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
            fixtures=_fixtures_from_dict(record.get("fixtures"), fixture_mode),
            fixture_mode=fixture_mode,
            expected_error=bool(record.get("expected_error", False)),
            offline_only=bool(record.get("offline_only", False)),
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
    if scenario.fixture_mode not in FIXTURE_MODES:
        raise ValueError(
            f"fixture_mode должен быть из {', '.join(FIXTURE_MODES)}"
        )
    if has_fixture_config:
        if scenario.fixture_mode == "empty" and scenario.fixtures:
            raise ValueError("fixture_mode 'empty' не должен содержать fixtures")
        if scenario.fixture_mode != "empty" and not scenario.fixtures:
            raise ValueError(
                f"для fixture_mode '{scenario.fixture_mode}' нужен список fixtures"
            )
    if scenario.expected_error:
        has_failing_fixture = any(
            (item.mode or scenario.fixture_mode) in {"error", "unavailable"}
            for item in scenario.fixtures
        )
        if not has_failing_fixture:
            raise ValueError(
                "expected_error требует фикстуру в режиме error или unavailable"
            )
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
        item: dict[str, Any] = {
            "type": getattr(message, "type", ""),
            "name": getattr(message, "name", None),
            "content": content[:limit],
            "tool_calls": [
                {"name": call.get("name"), "args": call.get("args")}
                for call in getattr(message, "tool_calls", None) or []
            ],
        }
        artifact = getattr(message, "artifact", None)
        if artifact is not None:
            item["artifact"] = artifact
        items.append(item)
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


def detect_infra_error(
    messages: Sequence[BaseMessage],
    error: str | None = None,
) -> str | None:
    """Ищет в результатах инструментов признаки инфраструктурного сбоя.

    Возвращает короткое описание, чтобы его можно было сохранить в отчёте.
    Логическая ошибка модели (не тот ответ, нет ключевого слова) сюда не
    попадает: это отдельная метрика.
    """
    for message in messages:
        name = getattr(message, "name", None)
        if name not in TRACE_TOOL_NAMES:
            continue
        text = str(message.content).strip()
        if not text:
            continue
        if message_infra_failure(message):
            return f"{name}: {' '.join(text.split())[:200]}"

    if error:
        lowered = error.lower()
        if any(marker in lowered for marker in LLM_INFRA_MARKERS):
            return " ".join(error.split())[:200]
    return None


def _query_words(text: object) -> tuple[str, ...]:
    """Слова запроса в нижнем регистре без пунктуации."""
    normalized = str(text).casefold().replace("ё", "е")
    return tuple(_WORD_PATTERN.findall(normalized))


def _query_topic_stems(scenario: Scenario) -> tuple[str, ...]:
    """Слова-темы сценария для проверки query_fidelity."""
    stems: list[str] = []
    for keyword in (*scenario.expected_keywords, *scenario.query_keywords):
        for word in _query_words(keyword):
            if len(word) >= 3 and word not in stems:
                stems.append(word)
    return tuple(stems)


def _query_word_matches(word: str, stem: str) -> bool:
    """Совпадение словоформы со стемом из метаданных сценария."""
    return word == stem or (len(word) >= len(stem) and word.startswith(stem))


def _query_fidelity_verdict(
    scenario: Scenario,
    query: object,
) -> tuple[bool, str]:
    """Проверяет, что search_in_video.query не потерял тему сценария.

    Тема задаётся в данных сценария: ``expected_keywords`` плюс
    ``query_keywords`` (переводы и синонимы). Лексического пересечения с
    текстом промпта недостаточно: служебные слова вроде «видео» и «найди»
    совпадали бы с любым запросом. Если тема в сценарии не задана, проверяется
    только, что запрос не пустой.
    """
    text = " ".join(str(query or "").split())
    if not text:
        return False, "пустой query"
    words = _query_words(text)
    if not words:
        return False, "query без слов"

    topic_stems = _query_topic_stems(scenario)
    if not topic_stems:
        if any(len(word) >= 2 for word in words):
            return True, ""
        return False, "query без значимых слов"
    if any(
        _query_word_matches(word, stem)
        for word in words
        for stem in topic_stems
    ):
        return True, ""
    return False, f"нет темы сценария в запросе: {text[:80]}"


def _tool_calls_with_results(
    messages: Sequence[BaseMessage],
) -> list[dict[str, Any]]:
    """Возвращает вызовы инструментов и тексты их результатов по call_id."""
    results: dict[str, BaseMessage] = {}
    for message in messages:
        if getattr(message, "type", None) != "tool":
            continue
        call_id = getattr(message, "tool_call_id", None)
        if call_id is not None:
            results[str(call_id)] = message

    calls: list[dict[str, Any]] = []
    for message in messages:
        for call in getattr(message, "tool_calls", None) or []:
            raw_args = call.get("args")
            args = dict(raw_args) if isinstance(raw_args, dict) else {}
            call_id = str(call.get("id") or "")
            result_message = results.get(call_id) if call_id else None
            calls.append(
                {
                    "name": str(call.get("name") or ""),
                    "args": args,
                    "call_id": call_id,
                    "result": (
                        None
                        if result_message is None
                        else str(result_message.content)
                    ),
                    "artifact": (
                        None
                        if result_message is None
                        else getattr(result_message, "artifact", None)
                    ),
                }
            )
    return calls


def _tool_result_problem(
    name: str,
    content: str,
    artifact: object = None,
) -> str | None:
    """Возвращает причину, если ответ инструмента пустой или ошибочный."""
    return tool_result_problem(name, content, artifact)


def _trace_checks(
    scenario: Scenario,
    calls: Sequence[dict[str, Any]],
) -> list[CheckResult]:
    """Детерминированные проверки самой траектории вызовов и их результатов.

    Они не отличают вызов модели от принудительного вызова guard'а: для этого
    есть отдельная телеметрия ``guard_events``. Здесь ловятся регрессии самого
    пайплайна: порядок шагов, ID не из выдачи, потеря темы, дубли, лишние
    шаги и пустые/ошибочные ответы инструментов.
    """
    if not calls:
        return []

    checks: list[CheckResult] = []

    # 1. pipeline_order: search_videos → index_video → search_in_video.
    violations: list[str] = []
    seen_search = False
    indexed: set[str] = set()
    for call in calls:
        name = call["name"]
        args = call["args"]
        if name == "search_videos":
            seen_search = True
        elif name == "index_video":
            video_id = str(args.get("video_id") or "")
            if not seen_search:
                violations.append("index_video до search_videos")
            if not video_id:
                violations.append("index_video без video_id")
            result = call["result"]
            if (
                video_id
                and result is not None
                and _tool_result_problem(
                    "index_video",
                    result,
                    call.get("artifact"),
                )
                is None
            ):
                indexed.add(video_id)
        elif name == "search_in_video":
            video_id = str(args.get("video_id") or "")
            if not video_id:
                violations.append("search_in_video без video_id")
            elif video_id not in indexed:
                violations.append(
                    f"search_in_video({video_id}) до успешного index_video"
                )
    unique_violations = list(dict.fromkeys(violations))
    checks.append(
        CheckResult(
            "pipeline_order",
            not unique_violations,
            "; ".join(unique_violations)[:300],
        )
    )

    # 2. index_from_search: индексировать можно только ID из выдачи поиска.
    index_calls = [call for call in calls if call["name"] == "index_video"]
    if index_calls:
        found_ids: set[str] = set()
        for call in calls:
            if call["name"] != "search_videos" or call["result"] is None:
                continue
            found_ids.update(
                result_video_ids(call["result"], call.get("artifact"))
            )
        unknown = [
            str(call["args"].get("video_id") or "")
            for call in index_calls
            if str(call["args"].get("video_id") or "") not in found_ids
        ]
        checks.append(
            CheckResult(
                "index_from_search",
                not unknown,
                f"ID не из выдачи поиска: {unknown}" if unknown else "",
            )
        )

    # 3. query_fidelity: запрос search_in_video сохраняет тему вопроса.
    search_in_calls = [
        call for call in calls if call["name"] == "search_in_video"
    ]
    if search_in_calls:
        problems: list[str] = []
        for call in search_in_calls:
            ok, detail = _query_fidelity_verdict(
                scenario, call["args"].get("query", "")
            )
            if not ok:
                problems.append(detail)
        unique_problems = list(dict.fromkeys(problems))
        checks.append(
            CheckResult(
                "query_fidelity",
                not unique_problems,
                "; ".join(unique_problems)[:300],
            )
        )

    # 4. no_redundant_calls: одинаковые вызовы и повторная индексация.
    duplicate_counts: dict[tuple[Any, ...], int] = {}
    duplicate_names: dict[tuple[Any, ...], str] = {}
    repeated_indexed: set[str] = set()
    successful_indexed: set[str] = set()
    for call in calls:
        name = call["name"]
        args = call["args"]
        if name == "search_videos":
            query = " ".join(str(args.get("query", "")).split()).casefold()
            key: tuple[Any, ...] = (name, query)
        elif name == "index_video":
            key = (name, str(args.get("video_id", "")))
        elif name == "search_in_video":
            query = " ".join(str(args.get("query", "")).split()).casefold()
            key = (name, str(args.get("video_id", "")), query)
        else:
            key = (
                name,
                json.dumps(args, ensure_ascii=False, sort_keys=True, default=str),
            )
        if key in duplicate_counts:
            duplicate_counts[key] += 1
        else:
            duplicate_counts[key] = 1
            duplicate_names[key] = name
        if name == "index_video":
            video_id = str(args.get("video_id") or "")
            if video_id and video_id in successful_indexed:
                repeated_indexed.add(video_id)
            result = call["result"]
            if (
                video_id
                and result is not None
                and _tool_result_problem(
                    "index_video",
                    result,
                    call.get("artifact"),
                )
                is None
            ):
                successful_indexed.add(video_id)
    redundant = [
        f"{duplicate_names[key]}×{count}"
        for key, count in duplicate_counts.items()
        if count > 1
    ]
    if repeated_indexed:
        redundant.append(
            "повторная индексация: " + ", ".join(sorted(repeated_indexed))
        )
    checks.append(
        CheckResult(
            "no_redundant_calls",
            not redundant,
            "; ".join(redundant)[:300],
        )
    )

    # 5. step_efficiency: 1 + 2*видео (+ запас на историю/повтор), но не больше
    # общего бюджета governance. Для обычного вопроса это 3–4 вызова.
    if scenario.fixture_mode == "empty" and not scenario.fixtures:
        base = 1  # поиск без индексации: видео не найдены
    else:
        fixture_videos = min(max(len(scenario.fixtures), 1), 3)
        base = 1 + 2 * fixture_videos
    limit = min(
        DEFAULT_POLICY.max_total_calls,
        base + 3 * len(scenario.history) + 1,
    )
    total_calls = len(calls)
    checks.append(
        CheckResult(
            "step_efficiency",
            total_calls <= limit,
            f"{total_calls} вызовов, лимит {limit}",
        )
    )

    # 6. tool_results: пустые и ошибочные ответы инструментов недопустимы там,
    # где сценарий не ожидает ошибку (expected_error / пустой поиск фикстуры).
    problems = []
    for call in calls:
        name = call["name"]
        if name not in TRACE_TOOL_NAMES:
            continue
        result = call["result"]
        if result is None:
            problems.append(f"{name}: нет результата")
            continue
        problem = _tool_result_problem(name, result, call.get("artifact"))
        if problem is None or scenario.expected_error:
            continue
        if (
            scenario.fixture_mode == "empty"
            and name == "search_videos"
            and problem == "пустая выдача"
        ):
            continue
        problems.append(f"{name}: {problem}")
    checks.append(
        CheckResult(
            "tool_results",
            not problems,
            "; ".join(problems)[:300],
        )
    )

    return checks


def evaluate(
    scenario: Scenario,
    messages: Sequence[BaseMessage],
    *,
    elapsed: float,
    error: str | None = None,
    guard_events: Sequence[dict[str, Any]] = (),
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
    detected_infra = detect_infra_error(messages, error)
    expected_error_detail = ""
    infra_error = detected_infra
    if detected_infra and scenario.expected_error and error is None:
        # Намеренная ошибка офлайн-фикстуры — часть проверки сценария,
        # а не инфраструктурный сбой: остаётся в pass rate. Реальный сбой
        # запуска (например, LLM недоступна) всё равно остаётся infra_error.
        expected_error_detail = detected_infra
        infra_error = None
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

    checks.extend(_trace_checks(scenario, _tool_calls_with_results(messages)))

    return ScenarioResult(
        scenario=scenario,
        answer=answer,
        elapsed=elapsed,
        checks=checks,
        error=error,
        called_tools=tools,
        indexed_videos=indexed,
        sources=sources,
        infra_error=infra_error,
        expected_error_detail=expected_error_detail,
        guard_events=tuple(dict(event) for event in guard_events),
    )


def summarize(results: Sequence[ScenarioResult]) -> dict[str, Any]:
    """Считает три метрики: правила, судью и совмещённую.

    ``pass_rate`` остаётся чисто правиловым: по нему видно регрессии кода.
    Судья — отдельная советующая метрика, чтобы шум модели не прятал баги.
    """
    scored = [result for result in results if result.status != "REVIEW"]
    review = [result for result in results if result.status == "REVIEW"]
    passed = [result for result in scored if result.status == "PASS"]

    # Инфраструктурные провалы (429, сеть, таймаут) не должны выглядеть как
    # ошибки модели. Считаем два pass rate: общий и без таких сценариев.
    infra_failed = [
        result
        for result in scored
        if result.status != "PASS" and result.infra_error
    ]
    infra_ids = {result.scenario.id for result in infra_failed}
    scored_without_infra = [
        result for result in scored if result.scenario.id not in infra_ids
    ]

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

    stages: dict[str, dict[str, float | int]] = {}
    for result in results:
        merge_timings(stages, result.timings)

    # Стоимость: сколько LLM-вызовов и токенов уходит на сценарий. Для старых
    # отчётов без usage остаётся fallback на число вызовов из таймингов.
    usage = empty_usage()
    for result in results:
        merge_usage(usage, result.usage)
    llm_calls = usage["calls"] or int((stages.get("llm") or {}).get("calls", 0))
    tool_calls = sum(len(result.called_tools) for result in results)

    # Guard-телеметрия: сколько раз рантайм вмешивался в поведение модели.
    # Эти метрики считаются по scored-сценариям и не смешиваются с pass rate.
    guard_scenarios = [result for result in scored if result.guard_events]
    guard_by_kind: dict[str, int] = {}
    for result in scored:
        for event in result.guard_events:
            kind = str(event.get("kind") or "unknown")
            guard_by_kind[kind] = guard_by_kind.get(kind, 0) + 1
    guard_events_total = sum(len(result.guard_events) for result in scored)
    guard_forced_events = sum(
        1
        for result in scored
        for event in result.guard_events
        if event.get("forced")
    )
    required_tool_results = [
        result for result in scored if result.scenario.required_tools
    ]
    pre_guard_passed = 0
    for result in required_tool_results:
        forced_tools = {
            str(event.get("tool") or "")
            for event in result.guard_events
            if event.get("forced")
        }
        if all(
            tool in result.called_tools and tool not in forced_tools
            for tool in result.scenario.required_tools
        ):
            pre_guard_passed += 1

    times = [result.elapsed for result in results]
    return {
        "scenarios": len(results),
        "scored": len(scored),
        "passed": len(passed),
        "failed": len(scored) - len(passed),
        "review": len(review),
        "pass_rate": round(100 * len(passed) / len(scored), 1) if scored else 0.0,
        "infra_failures": len(infra_failed),
        "infra_scenarios": [result.scenario.id for result in infra_failed],
        "model_failures": len(scored) - len(passed) - len(infra_failed),
        "scored_no_infra": len(scored_without_infra),
        "passed_no_infra": len(passed),
        "pass_rate_no_infra": (
            round(100 * len(passed) / len(scored_without_infra), 1)
            if scored_without_infra
            else 0.0
        ),
        "guard_events": guard_events_total,
        "guard_scenarios": len(guard_scenarios),
        "guard_scenario_ids": [result.scenario.id for result in guard_scenarios],
        "guard_rate": (
            round(100 * len(guard_scenarios) / len(scored), 1) if scored else 0.0
        ),
        "guard_forced_events": guard_forced_events,
        "guard_by_kind": guard_by_kind,
        "pydantic_retries": guard_by_kind.get("json_validation_failed", 0),
        "pydantic_retry_scenarios": sum(
            1
            for result in scored
            if any(
                event.get("kind") == "json_validation_failed"
                for event in result.guard_events
            )
        ),
        "pre_guard_tool_scored": len(required_tool_results),
        "pre_guard_tool_passed": pre_guard_passed,
        "pre_guard_tool_accuracy": (
            round(100 * pre_guard_passed / len(required_tool_results), 1)
            if required_tool_results
            else 0.0
        ),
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
        "llm_calls": llm_calls,
        "llm_calls_per_scenario": (
            round(llm_calls / len(results), 2) if results else 0.0
        ),
        "tool_calls": tool_calls,
        "tool_calls_per_scenario": (
            round(tool_calls / len(results), 2) if results else 0.0
        ),
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "total_tokens": usage["total_tokens"],
        "cached_tokens": usage["cached_tokens"],
        "tokens_per_scenario": (
            round(usage["total_tokens"] / len(results), 1) if results else 0.0
        ),
        "cache_hit_rate": (
            round(100 * usage["cached_tokens"] / usage["prompt_tokens"], 1)
            if usage["prompt_tokens"]
            else 0.0
        ),
        "pydantic_retry_rate": (
            round(100 * guard_by_kind.get("json_validation_failed", 0) / len(scored), 1)
            if scored
            else 0.0
        ),
        "stages": stages,
        "by_type": by_type,
        "by_check": by_check,
    }


def _answer_preview(answer: str, limit: int = 300) -> str:
    compact = " ".join(answer.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1] + "…"


def _stages_text(timings: dict[str, dict[str, float | int]]) -> str:
    """Короткая строка этапов для CSV: ``llm=1.20;rerank=0.30``."""
    if not timings:
        return ""
    return "; ".join(
        f"{name}={float(values.get('seconds', 0.0)):.2f}"
        for name, values in sorted(timings.items())
    )


def _answer_markdown(result: ScenarioResult, model: str) -> str:
    """Человекочитаемый файл ответа: его удобно отдать на ручной разбор."""
    lines = [
        f"# {result.scenario.id} ({result.scenario.type})",
        "",
        f"**Модель:** {model or '—'}",
        f"**Статус:** {result.status}",
        f"**Провалено:** {', '.join(result.failed_checks) or '—'}",
        f"**Источники:** {', '.join(result.sources) or '—'}",
        f"**Время:** {result.elapsed:.1f} с",
    ]
    if result.infra_error:
        lines.append(f"**Инфраструктура:** {result.infra_error}")
    if result.expected_error_detail:
        lines.append(f"**Ожидаемая ошибка:** {result.expected_error_detail}")
    if result.guard_events:
        kinds = ", ".join(
            dict.fromkeys(
                str(event.get("kind") or "unknown")
                for event in result.guard_events
            )
        )
        lines.append(
            f"**Guard-вмешательства:** {len(result.guard_events)} ({kinds})"
        )
    lines.extend(
        [
            "",
            "## Вопрос",
            "",
            "\n".join((*result.scenario.history, result.scenario.prompt)),
            "",
            "## Ответ",
            "",
            result.answer or "(пусто)",
        ]
    )
    if result.fragments:
        lines.extend(["", "## Фрагменты", "", result.fragments])
    return "\n".join(lines).rstrip() + "\n"


def save_report(
    results: Sequence[ScenarioResult],
    outdir: Path | str = DEFAULT_RESULTS_DIR,
    *,
    model: str = "",
    mode: str = "",
) -> dict[str, Path]:
    """Сохраняет JSON, сводку, CSV, ответы и кейсы для офлайн-судьи."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    summary = summarize(results)

    details_path = outdir / "results.json"
    details_path.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "mode": mode,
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
                        "infra_error": result.infra_error,
                        "expected_error": result.scenario.expected_error,
                        "expected_error_detail": result.expected_error_detail,
                        "fragments": result.fragments,
                        "timings": result.timings,
                        "usage": result.usage,
                        "guard_events": list(result.guard_events),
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
                "infra_error",
                "expected_error",
                "expected_error_detail",
                "guard_events",
                "llm_calls",
                "total_tokens",
                "stages",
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
                    result.infra_error or "",
                    int(result.scenario.expected_error),
                    result.expected_error_detail,
                    len(result.guard_events),
                    result.usage.get("calls", 0),
                    result.usage.get("total_tokens", 0),
                    _stages_text(result.timings),
                    result.judge_reason,
                    result.judge_error or "",
                ]
            )

    answers_dir = outdir / "answers"
    answers_dir.mkdir(parents=True, exist_ok=True)
    judge_cases_path = outdir / "judge_cases.jsonl"
    with judge_cases_path.open("w", encoding="utf-8") as handle:
        for result in results:
            question = "\n".join((*result.scenario.history, result.scenario.prompt))
            case = {
                "id": result.scenario.id,
                "type": result.scenario.type,
                "model": model,
                "question": question,
                "judge_mode": result.scenario.judge_mode,
                "review_required": result.scenario.review_required,
                "rule_status": result.status,
                "failed_checks": result.failed_checks,
                "infra_error": result.infra_error,
                "expected_error": result.scenario.expected_error,
                "expected_error_detail": result.expected_error_detail,
                "answer": result.answer,
                "fragments": result.fragments,
                "sources": list(result.sources),
                "elapsed_sec": round(result.elapsed, 2),
            }
            handle.write(json.dumps(case, ensure_ascii=False) + "\n")
            (answers_dir / f"{result.scenario.id}.md").write_text(
                _answer_markdown(result, model),
                encoding="utf-8",
            )

    return {
        "json": details_path,
        "summary": summary_path,
        "csv": csv_path,
        "answers": answers_dir,
        "judge_cases": judge_cases_path,
    }


__all__ = [
    "DEFAULT_RESULTS_DIR",
    "DEFAULT_SCENARIOS_PATH",
    "CheckResult",
    "FIXTURE_MODES",
    "FIXTURE_VIDEO_MODES",
    "FixtureVideo",
    "Scenario",
    "ScenarioResult",
    "cyrillic_ratio",
    "detect_infra_error",
    "evaluate",
    "load_scenarios",
    "message_trajectory",
    "parse_sources",
    "save_report",
    "scenario_from_dict",
    "summarize",
    "tool_call_names",
]
