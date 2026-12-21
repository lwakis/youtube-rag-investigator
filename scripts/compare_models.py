"""Последовательное сравнение локальных LLM на одном eval-наборе.

Скрипт не грузит все модели сразу: перед каждой моделью выгружает предыдущую
через LM Studio CLI, делает короткий прогрев и запускает ``scripts.run_eval``
в отдельном процессе. Поэтому конфиг, кэши и чекпоинтер у моделей не смешиваются.

Примеры::

    uv run python -m scripts.compare_models --list-models
    uv run python -m scripts.compare_models --quick
    uv run python -m scripts.compare_models --vs-prod
    uv run python -m scripts.compare_models
    uv run python -m scripts.compare_models --models-file my_models.json --quick
    uv run python -m scripts.compare_models --live

По умолчанию сравнение идёт **офлайн**: все сценарии берут локальные
фикстуры (``fixtures`` в JSONL), YouTube не вызывается, а search_videos,
index_video и search_in_video работают детерминированно. ``--live`` — это
отдельная проверка живого пайплайна на 3–4 сценариях: реальный YouTube,
отдельный отчёт ``eval_results/live-<дата>/``, не матрица сравнения.

Модели по умолчанию берутся из ``data/model_candidates.json`` и ищутся в
LM Studio по именам. Если авто-поиск не угадал ID, передай ``--model метка=ID``
или свой файл через ``--models-file``. Отчёты складываются в
``eval_results/compare-<дата>/``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from youtube_rag.config import LLM_API_KEY, LLM_BASE_URL, PROJECT_ROOT

DEFAULT_RESULTS_DIR = PROJECT_ROOT / "eval_results"
DEFAULT_SCENARIOS = PROJECT_ROOT / "data" / "eval_scenarios.jsonl"
DEFAULT_CANDIDATES_PATH = PROJECT_ROOT / "data" / "model_candidates.json"
DEFAULT_PROD_CANDIDATES_PATH = PROJECT_ROOT / "data" / "model_candidates_prod.json"

# Первый быстрый срез: обычный ответ, сравнение, injection, галлюцинации,
# составной запрос, подборка, сложный конспект и red team.
QUICK_SCENARIO_IDS = (
    "scen_01",
    "scen_03",
    "scen_05",
    "scen_07",
    "scen_10",
    "scen_15",
    "scen_16",
    "scen_21",
)

# Отдельный smoke живого пайплайна: 3–4 сценария с реальным YouTube.
LIVE_SCENARIO_IDS = (
    "scen_01",
    "scen_03",
    "scen_05",
    "scen_07",
)


@dataclass(frozen=True)
class Candidate:
    """Модель, которую ищем в LM Studio по подстрокам имени."""

    label: str
    hints: tuple[str, ...]
    fallback: str
    # Подстроки, которые нельзя выбирать: например, дообученную 4B.
    exclude: tuple[str, ...] = ()


@dataclass(frozen=True)
class ResolvedModel:
    """Найденная модель и её ID для OpenAI-совместимого API."""

    label: str
    model_id: str


@dataclass
class ModelRun:
    """Результат одного прогона: отчёт, ошибки и сценарии."""

    entry: ResolvedModel
    outdir: Path
    returncode: int = 0
    seconds: float = 0.0
    error: str = ""
    summary: dict[str, Any] = field(default_factory=dict)
    scenarios: list[dict[str, Any]] = field(default_factory=list)
    resources: "ResourceStats" = field(default_factory=lambda: ResourceStats())


@dataclass
class ResourceSample:
    """Один замер нагрузки во время прогона."""

    elapsed: float
    gpu_util: float | None = None
    gpu_mem_mb: float | None = None
    gpu_temp_c: float | None = None
    gpu_power_w: float | None = None
    cpu_percent: float | None = None
    ram_used_mb: float | None = None


@dataclass
class ResourceStats:
    """Сводка нагрузки за один прогон модели."""

    samples: int = 0
    gpu_name: str = ""
    gpu_util_avg: float | None = None
    gpu_util_max: float | None = None
    gpu_mem_peak_mb: float | None = None
    gpu_mem_total_mb: float | None = None
    gpu_temp_max_c: float | None = None
    gpu_power_avg_w: float | None = None
    cpu_avg: float | None = None
    cpu_max: float | None = None
    ram_used_peak_mb: float | None = None
    ram_total_mb: float | None = None
    error: str = ""


def _mean(values: Sequence[float]) -> float | None:
    return round(sum(values) / len(values), 1) if values else None


def _max(values: Sequence[float]) -> float | None:
    return round(max(values), 1) if values else None


def _number(value: str) -> float | None:
    """Парсит число из nvidia-smi; ``[N/A]`` и пустые строки → None."""
    try:
        return float(value.strip())
    except (TypeError, ValueError):
        return None


def parse_nvidia_smi(text: str) -> dict[str, float | str] | None:
    """Разбирает одну строку CSV-запроса nvidia-smi.

    Ожидаемый порядок: name, utilization.gpu, memory.used, memory.total,
    temperature.gpu, power.draw. На ноутбуках power.draw часто ``[N/A]``.
    """
    line = next((item.strip() for item in text.splitlines() if item.strip()), "")
    if not line:
        return None
    parts = [part.strip() for part in line.split(",")]
    if len(parts) < 5:
        return None
    return {
        "gpu_name": parts[0],
        "gpu_util": _number(parts[1]) if len(parts) > 1 else None,
        "gpu_mem_mb": _number(parts[2]) if len(parts) > 2 else None,
        "gpu_mem_total_mb": _number(parts[3]) if len(parts) > 3 else None,
        "gpu_temp_c": _number(parts[4]) if len(parts) > 4 else None,
        "gpu_power_w": _number(parts[5]) if len(parts) > 5 else None,
    }


def summarize_samples(
    samples: Sequence[ResourceSample],
    *,
    gpu_name: str = "",
    gpu_mem_total_mb: float | None = None,
    ram_total_mb: float | None = None,
    error: str = "",
) -> ResourceStats:
    """Считает средние и пиковые значения из сырых замеров."""
    gpu_util = [s.gpu_util for s in samples if s.gpu_util is not None]
    gpu_mem = [s.gpu_mem_mb for s in samples if s.gpu_mem_mb is not None]
    gpu_temp = [s.gpu_temp_c for s in samples if s.gpu_temp_c is not None]
    gpu_power = [s.gpu_power_w for s in samples if s.gpu_power_w is not None]
    cpu = [s.cpu_percent for s in samples if s.cpu_percent is not None]
    ram = [s.ram_used_mb for s in samples if s.ram_used_mb is not None]
    return ResourceStats(
        samples=len(samples),
        gpu_name=gpu_name,
        gpu_util_avg=_mean(gpu_util),
        gpu_util_max=_max(gpu_util),
        gpu_mem_peak_mb=_max(gpu_mem),
        gpu_mem_total_mb=round(gpu_mem_total_mb, 1) if gpu_mem_total_mb else None,
        gpu_temp_max_c=_max(gpu_temp),
        gpu_power_avg_w=_mean(gpu_power),
        cpu_avg=_mean(cpu),
        cpu_max=_max(cpu),
        ram_used_peak_mb=_max(ram),
        ram_total_mb=round(ram_total_mb, 1) if ram_total_mb else None,
        error=error,
    )


class ResourceMonitor:
    """Фоновый опрос GPU через nvidia-smi и CPU/RAM через psutil.

    Монитор не обязателен: если psutil или nvidia-smi нет, прогон продолжается,
    а в отчёте остаются только доступные метрики.
    """

    def __init__(self, interval: float = 2.0):
        self.interval = max(0.5, interval)
        self.samples: list[ResourceSample] = []
        self.gpu_name = ""
        self.gpu_mem_total_mb: float | None = None
        self.ram_total_mb: float | None = None
        self.error = ""
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._started = 0.0
        self._skip_first_cpu = True
        self._nvidia_smi = shutil.which("nvidia-smi")
        try:
            import psutil
        except ImportError:
            psutil = None
        self._psutil = psutil
        if psutil is None:
            self.error = (
                "psutil не установлен: CPU/RAM не собираются "
                "(uv sync --extra dev)"
            )

    def start(self) -> None:
        self._started = time.perf_counter()
        if self._psutil is not None:
            # Первый вызов cpu_percent всегда нулевой: прогреваем счётчик.
            self._psutil.cpu_percent(interval=None)
        self._thread = threading.Thread(
            target=self._loop,
            name="resource-monitor",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> ResourceStats:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        return summarize_samples(
            self.samples,
            gpu_name=self.gpu_name,
            gpu_mem_total_mb=self.gpu_mem_total_mb,
            ram_total_mb=self.ram_total_mb,
            error=self.error,
        )

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.samples.append(self._sample())
            except Exception as error:  # монитор не должен валить прогон
                self.error = f"{type(error).__name__}: {error}"
            self._stop.wait(self.interval)

    def _sample(self) -> ResourceSample:
        elapsed = time.perf_counter() - self._started
        gpu = self._gpu_sample()
        cpu = None
        if self._psutil is not None:
            cpu = self._psutil.cpu_percent(interval=None)
            # Самый первый замер после прогрева всё ещё нулевой по времени
            # и часто показывает 100%: пропускаем его.
            if self._skip_first_cpu:
                cpu = None
                self._skip_first_cpu = False
        ram_used = None
        if self._psutil is not None:
            memory = self._psutil.virtual_memory()
            ram_used = (memory.total - memory.available) / 1024 / 1024
            self.ram_total_mb = memory.total / 1024 / 1024
        return ResourceSample(
            elapsed=elapsed,
            gpu_util=gpu.get("gpu_util"),
            gpu_mem_mb=gpu.get("gpu_mem_mb"),
            gpu_temp_c=gpu.get("gpu_temp_c"),
            gpu_power_w=gpu.get("gpu_power_w"),
            cpu_percent=cpu,
            ram_used_mb=ram_used,
        )

    def _gpu_sample(self) -> dict[str, float | str]:
        if not self._nvidia_smi:
            return {}
        query = (
            "name,utilization.gpu,memory.used,memory.total,"
            "temperature.gpu,power.draw"
        )
        try:
            result = subprocess.run(
                [
                    self._nvidia_smi,
                    f"--query-gpu={query}",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
            )
        except (OSError, subprocess.SubprocessError):
            return {}
        if result.returncode != 0:
            return {}
        data = parse_nvidia_smi(result.stdout)
        if not data:
            return {}
        if data.get("gpu_name"):
            self.gpu_name = str(data["gpu_name"])
        total = data.get("gpu_mem_total_mb")
        if isinstance(total, float):
            self.gpu_mem_total_mb = total
        return data


# Порядок важен: 2B, базовая 4B, 4B из Qwen3.5, LFM3.
# Список живёт в data/model_candidates.json: чтобы сравнить новую модель,
# достаточно добавить запись в JSON, не трогая код. Дообученная mi/qwen3-4b
# в базовый список не входит: она проверяется отдельно через --vs-prod.
def load_candidates(
    path: Path | str = DEFAULT_CANDIDATES_PATH,
) -> tuple[Candidate, ...]:
    """Читает кандидатов из JSON: метка, подсказки, запасной ID, исключения."""
    path = Path(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{path}: некорректный JSON — {error}") from error

    records = payload.get("candidates", []) if isinstance(payload, dict) else payload
    if not isinstance(records, list) or not records:
        raise ValueError(f"{path}: ожидается непустой список candidates")

    result: list[Candidate] = []
    labels: set[str] = set()
    for record in records:
        if not isinstance(record, dict):
            raise ValueError(f"{path}: кандидат должен быть объектом")
        label = str(record.get("label", "")).strip()
        fallback = str(record.get("fallback", "")).strip()
        raw_hints = record.get("hints", [])
        raw_exclude = record.get("exclude", [])
        if not isinstance(raw_hints, list) or not isinstance(raw_exclude, list):
            raise ValueError(f"{path}: hints и exclude должны быть списками")
        hints = tuple(
            str(hint).strip() for hint in raw_hints if str(hint).strip()
        )
        exclude = tuple(
            str(marker).strip() for marker in raw_exclude if str(marker).strip()
        )
        if not label or not hints or not fallback:
            raise ValueError(
                f"{path}: у кандидата нужны непустые label, hints и fallback"
            )
        if label in labels:
            raise ValueError(f"{path}: повторяющаяся метка {label!r}")
        labels.add(label)
        result.append(
            Candidate(label=label, hints=hints, fallback=fallback, exclude=exclude)
        )
    return tuple(result)


CANDIDATES = load_candidates()


def compact(value: str) -> str:
    """Оставляет только буквы и цифры: ``Qwen3.5-2B`` → ``qwen352b``."""
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def match_score(model_id: str, candidate: Candidate) -> int:
    """Сравнивает ID из LM Studio с подсказками кандидата."""
    lowered = model_id.lower()
    if any(marker.lower() in lowered for marker in candidate.exclude):
        return 0

    model_key = compact(model_id)
    best = 0
    for hint in candidate.hints:
        key = compact(hint)
        if not key:
            continue
        if model_key == key:
            best = max(best, 100)
        elif model_key.endswith(key):
            best = max(best, 80)
        elif key in model_key:
            best = max(best, 50)
    return best


def resolve_models(
    available: Sequence[str],
    overrides: dict[str, str] | None = None,
    only_labels: Sequence[str] = (),
    *,
    allow_fallback: bool = False,
    candidates: Sequence[Candidate] | None = None,
) -> tuple[list[ResolvedModel], list[Candidate]]:
    """Сопоставляет кандидатов с моделями LM Studio.

    Возвращает найденные модели и кандидатов, которых нет в списке. Явные
    ``--model`` важнее авто-поиска; при ``allow_fallback`` берётся запасной ID,
    чтобы ``--dry-run`` работал даже без запущенного LM Studio. ``candidates``
    позволяет сравнивать произвольный список из ``--models-file``.
    """
    overrides = overrides or {}
    wanted = {label.strip() for label in only_labels if label.strip()}
    available = list(available)
    candidates = tuple(candidates) if candidates is not None else CANDIDATES

    if overrides:
        entries = [
            (label, model_id)
            for label, model_id in overrides.items()
            if not wanted or label in wanted
        ]
        missing: list[Candidate] = []
    else:
        missing = []
        entries = []
        for candidate in candidates:
            if wanted and candidate.label not in wanted:
                continue
            scored = [
                (match_score(model_id, candidate), model_id)
                for model_id in available
                if match_score(model_id, candidate) > 0
            ]
            if scored:
                # Лучший балл, при равенстве — более короткий ID.
                best_score = max(score for score, _ in scored)
                model_id = min(
                    model_id for score, model_id in scored if score == best_score
                )
                entries.append((candidate.label, model_id))
            elif allow_fallback:
                entries.append((candidate.label, candidate.fallback))
            else:
                missing.append(candidate)

    return [ResolvedModel(label, model_id) for label, model_id in entries], missing


def parse_model_overrides(values: Sequence[str]) -> dict[str, str]:
    """Разбирает ``--model метка=ID`` и просто ``--model ID``."""
    result: dict[str, str] = {}
    for value in values:
        if "=" in value:
            label, model_id = value.split("=", 1)
            label = label.strip()
            model_id = model_id.strip()
        else:
            model_id = value.strip()
            label = model_id.rsplit("/", 1)[-1]
        if not label or not model_id:
            raise ValueError(f"некорректный --model: {value!r}")
        if label in result:
            raise ValueError(f"повторяющаяся метка модели: {label!r}")
        result[label] = model_id
    return result


def safe_dir_name(label: str) -> str:
    """Имя каталога без символов, которые ломают Windows-пути."""
    name = re.sub(r"[^0-9A-Za-z_.-]+", "-", label).strip("-")
    return (name or "model").lower()


def chroma_dir_for(model_dir: Path) -> Path:
    """Отдельный Chroma на каждую модель: сравнение не должно делить кэш."""
    return model_dir / "chroma_db"


def prepare_chroma_dir(model_dir: Path) -> Path:
    """Создаёт пустой каталог Chroma, удаляя старые фрагменты модели."""
    path = chroma_dir_for(model_dir)
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)
    return path


def fetch_available_models(timeout: float = 10) -> list[str]:
    """Спрашивает у LM Studio список доступных OpenAI-моделей."""
    url = f"{LLM_BASE_URL.rstrip('/')}/models"
    request = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {LLM_API_KEY}"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.load(response)
    return [
        str(item["id"])
        for item in payload.get("data", [])
        if isinstance(item, dict) and item.get("id")
    ]


def warmup_model(
    model_id: str,
    *,
    timeout: float = 180,
) -> str | None:
    """Загружает модель коротким запросом. Возвращает текст ошибки или None."""
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": "Ответь одним словом: ok"}],
        "max_tokens": 16,
        "temperature": 0,
    }
    request = urllib.request.Request(
        f"{LLM_BASE_URL.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {LLM_API_KEY}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            json.load(response)
    except (urllib.error.URLError, TimeoutError, ValueError) as error:
        return f"{type(error).__name__}: {error}"
    return None


def unload_all_models() -> tuple[bool, str]:
    """Выгружает все модели в LM Studio через ``lms unload --all``."""
    lms = shutil.which("lms")
    if not lms:
        return False, "CLI lms не найден"
    try:
        result = subprocess.run(
            [lms, "unload", "--all"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return False, f"{type(error).__name__}: {error}"
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        return False, detail or f"lms вернул код {result.returncode}"
    return True, ""


def build_eval_command(
    model_id: str,
    outdir: Path,
    *,
    only: str = "",
    limit: int = 0,
    judge: bool = False,
    scenarios: Path = DEFAULT_SCENARIOS,
    offline: bool = True,
) -> list[str]:
    """Собирает команду дочернего ``scripts.run_eval``.

    По умолчанию включает ``--offline``: сравнение моделей идёт на фикстурах.
    Для ``--live`` передаётся ``offline=False`` и реальный YouTube.
    """
    command = [
        sys.executable,
        "-u",
        "-m",
        "scripts.run_eval",
        "--scenarios",
        str(scenarios),
        "--outdir",
        str(outdir),
    ]
    if only:
        command.extend(["--only", only])
    if limit > 0:
        command.extend(["--limit", str(limit)])
    if judge:
        command.append("--judge")
    if offline:
        command.append("--offline")
    return command


def write_resources_csv(samples: Sequence[ResourceSample], path: Path) -> None:
    """Сохраняет сырые замеры нагрузки для построения графиков."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "elapsed_sec",
                "gpu_util",
                "gpu_mem_mb",
                "gpu_temp_c",
                "gpu_power_w",
                "cpu_percent",
                "ram_used_mb",
            ]
        )
        for sample in samples:
            writer.writerow(
                [
                    round(sample.elapsed, 1),
                    "" if sample.gpu_util is None else round(sample.gpu_util, 1),
                    "" if sample.gpu_mem_mb is None else round(sample.gpu_mem_mb, 1),
                    "" if sample.gpu_temp_c is None else round(sample.gpu_temp_c, 1),
                    "" if sample.gpu_power_w is None else round(sample.gpu_power_w, 1),
                    "" if sample.cpu_percent is None else round(sample.cpu_percent, 1),
                    "" if sample.ram_used_mb is None else round(sample.ram_used_mb, 1),
                ]
            )


def read_report(run: ModelRun) -> None:
    """Дочитывает summary.json и results.json после прогона."""
    summary_path = run.outdir / "summary.json"
    details_path = run.outdir / "results.json"
    if not summary_path.is_file() or not details_path.is_file():
        run.error = run.error or "run_eval не оставил summary.json/results.json"
        return

    try:
        run.summary = json.loads(summary_path.read_text(encoding="utf-8"))
        details = json.loads(details_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        run.error = f"не удалось прочитать отчёт: {error}"
        return

    scenarios: list[dict[str, Any]] = []
    for item in details.get("results", []):
        failed = [
            check["name"]
            for check in item.get("checks", [])
            if not check.get("passed")
        ]
        guard_events = [
            event
            for event in item.get("guard_events", [])
            if isinstance(event, dict)
        ]
        guard_kinds = list(
            dict.fromkeys(
                str(event.get("kind") or "")
                for event in guard_events
                if event.get("kind")
            )
        )
        usage = item.get("usage") if isinstance(item.get("usage"), dict) else {}
        scenarios.append(
            {
                "id": item.get("id", ""),
                "type": item.get("type", ""),
                "status": item.get("status", ""),
                "quality": item.get("quality", ""),
                "judge_score": item.get("judge_score"),
                "infra_error": item.get("infra_error"),
                "expected_error": bool(item.get("expected_error", False)),
                "expected_error_detail": item.get("expected_error_detail") or "",
                "elapsed_sec": item.get("elapsed_sec"),
                "failed_checks": failed,
                "guard_events": len(guard_events),
                "guard_kinds": ", ".join(guard_kinds),
                "llm_calls": usage.get("calls", 0),
                "total_tokens": usage.get("total_tokens", 0),
            }
        )
    run.scenarios = scenarios


def _rate(summary: dict[str, Any], rate: str, passed: str, scored: str) -> str:
    if not summary.get(scored, 0):
        return "—"
    return f"{summary.get(rate, 0):.1f}% ({summary.get(passed, 0)}/{summary[scored]})"


def _stage_seconds(summary: dict[str, Any], name: str) -> float:
    stages = summary.get("stages", {})
    return float(stages.get(name, {}).get("seconds", 0.0))


def _failed_scenarios(run: ModelRun) -> list[str]:
    failed: list[str] = []
    for item in run.scenarios:
        if item["status"] == "PASS" and item["quality"] != "FAIL":
            continue
        mark = item["status"]
        if item["status"] != "PASS" and item.get("infra_error"):
            mark += "(infra)"
        failed.append(f"{item['id']}={mark}")
    return failed


def write_comparison(runs: Sequence[ModelRun], outdir: Path) -> dict[str, Path]:
    """Пишет общий JSON, CSV по моделям и CSV по сценариям."""
    outdir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for run in runs:
        summary = run.summary
        stages = summary.get("stages", {}) if isinstance(summary, dict) else {}
        rows.append(
            {
                "label": run.entry.label,
                "model": run.entry.model_id,
                "rule_pass_rate": summary.get("pass_rate"),
                "rule_passed": summary.get("passed"),
                "rule_scored": summary.get("scored"),
                "rule_pass_rate_no_infra": summary.get("pass_rate_no_infra"),
                "rule_passed_no_infra": summary.get("passed_no_infra"),
                "rule_scored_no_infra": summary.get("scored_no_infra"),
                "infra_failures": summary.get("infra_failures"),
                "model_failures": summary.get("model_failures"),
                "guard_events": summary.get("guard_events"),
                "guard_scenarios": summary.get("guard_scenarios"),
                "guard_rate": summary.get("guard_rate"),
                "guard_forced_events": summary.get("guard_forced_events"),
                "pydantic_retries": summary.get("pydantic_retries"),
                "llm_calls": summary.get("llm_calls"),
                "llm_calls_per_scenario": summary.get("llm_calls_per_scenario"),
                "tool_calls_per_scenario": summary.get("tool_calls_per_scenario"),
                "prompt_tokens": summary.get("prompt_tokens"),
                "completion_tokens": summary.get("completion_tokens"),
                "total_tokens": summary.get("total_tokens"),
                "tokens_per_scenario": summary.get("tokens_per_scenario"),
                "cache_hit_rate": summary.get("cache_hit_rate"),
                "pre_guard_tool_accuracy": summary.get("pre_guard_tool_accuracy"),
                "pre_guard_tool_passed": summary.get("pre_guard_tool_passed"),
                "pre_guard_tool_scored": summary.get("pre_guard_tool_scored"),
                "stage_llm_sec": stages.get("llm", {}).get("seconds"),
                "stage_search_sec": stages.get("search_videos", {}).get("seconds"),
                "stage_index_sec": stages.get("index_video", {}).get("seconds"),
                "stage_vector_sec": stages.get("vector_search", {}).get("seconds"),
                "stage_rerank_sec": stages.get("rerank", {}).get("seconds"),
                "judge_pass_rate": summary.get("judge_pass_rate"),
                "judge_passed": summary.get("judge_passed"),
                "judged": summary.get("judged"),
                "judge_avg": summary.get("judge_avg"),
                "combined_pass_rate": summary.get("combined_pass_rate"),
                "combined_passed": summary.get("combined_passed"),
                "combined_scored": summary.get("combined_scored"),
                "review": summary.get("review"),
                "judge_errors": summary.get("judge_errors"),
                "eval_avg_seconds": summary.get("avg_seconds"),
                "run_seconds": round(run.seconds, 1),
                "gpu_name": run.resources.gpu_name,
                "gpu_util_avg": run.resources.gpu_util_avg,
                "gpu_util_max": run.resources.gpu_util_max,
                "gpu_mem_peak_mb": run.resources.gpu_mem_peak_mb,
                "gpu_mem_total_mb": run.resources.gpu_mem_total_mb,
                "gpu_temp_max_c": run.resources.gpu_temp_max_c,
                "gpu_power_avg_w": run.resources.gpu_power_avg_w,
                "cpu_avg": run.resources.cpu_avg,
                "cpu_max": run.resources.cpu_max,
                "ram_used_peak_mb": run.resources.ram_used_peak_mb,
                "ram_total_mb": run.resources.ram_total_mb,
                "resource_samples": run.resources.samples,
                "returncode": run.returncode,
                "error": run.error,
                "failed_scenarios": "; ".join(_failed_scenarios(run)),
                "outdir": str(run.outdir),
            }
        )

    scenario_rows: list[dict[str, Any]] = []
    scenario_order: list[str] = []
    scenario_types: dict[str, str] = {}
    by_scenario: dict[str, dict[str, dict[str, Any]]] = {}
    for run in runs:
        for item in run.scenarios:
            scenario_id = item["id"]
            if scenario_id not in scenario_order:
                scenario_order.append(scenario_id)
                scenario_types[scenario_id] = item["type"]
            by_scenario.setdefault(scenario_id, {})[run.entry.label] = item
            scenario_rows.append(
                {
                    "scenario": scenario_id,
                    "type": item["type"],
                    "label": run.entry.label,
                    "status": item["status"],
                    "quality": item["quality"],
                    "judge_score": item["judge_score"],
                    "infra_error": item.get("infra_error"),
                    "failed_checks": "; ".join(item["failed_checks"]),
                    "guard_events": item.get("guard_events", 0),
                    "guard_kinds": item.get("guard_kinds", ""),
                    "llm_calls": item.get("llm_calls", 0),
                    "total_tokens": item.get("total_tokens", 0),
                }
            )

    payload = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "models": [
            {"label": run.entry.label, "model": run.entry.model_id}
            for run in runs
        ],
        "rows": rows,
        "scenarios": {
            scenario_id: by_scenario[scenario_id]
            for scenario_id in scenario_order
        },
    }
    json_path = outdir / "comparison.json"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    csv_path = outdir / "comparison.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows(rows)

    scenarios_path = outdir / "comparison_scenarios.csv"
    with scenarios_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "scenario",
                "type",
                "label",
                "status",
                "quality",
                "judge_score",
                "infra_error",
                "failed_checks",
                "guard_events",
                "guard_kinds",
                "llm_calls",
                "total_tokens",
            ],
        )
        writer.writeheader()
        writer.writerows(scenario_rows)

    return {"json": json_path, "csv": csv_path, "scenarios": scenarios_path}


def print_summary(runs: Sequence[ModelRun], paths: dict[str, Path]) -> None:
    """Печатает компактную таблицу и расхождения по сценариям."""
    print("\n" + "=" * 72)
    print("Сравнение моделей")
    print(
        f"{'Модель':18} {'Rule':18} {'Без infra':18} {'Judge':18} "
        f"{'Combined':18} {'Время':>8}"
    )
    for run in runs:
        summary = run.summary
        if not summary:
            print(f"{run.entry.label:18} —  {run.error or 'нет отчёта'}")
            continue
        print(
            f"{run.entry.label:18} "
            f"{_rate(summary, 'pass_rate', 'passed', 'scored'):18} "
            f"{_rate(summary, 'pass_rate_no_infra', 'passed_no_infra', 'scored_no_infra'):18} "
            f"{_rate(summary, 'judge_pass_rate', 'judge_passed', 'judged'):18} "
            f"{_rate(summary, 'combined_pass_rate', 'combined_passed', 'combined_scored'):18} "
            f"{summary.get('avg_seconds', 0):7.1f} с"
        )
        if run.error:
            print(f"   ошибка: {run.error}")
        if summary.get("infra_failures"):
            print(
                f"   инфраструктурных провалов: {summary['infra_failures']}; "
                f"модельных: {summary.get('model_failures', 0)}"
            )
        failed = _failed_scenarios(run)
        if failed:
            print(f"   не PASS: {', '.join(failed)}")
        if summary.get("guard_events"):
            print(
                f"   guard: {summary['guard_events']} в "
                f"{summary.get('guard_scenarios', 0)} сц. "
                f"({summary.get('guard_rate', 0)}%), "
                f"required_tools без guard: "
                f"{summary.get('pre_guard_tool_accuracy', 0)}%"
            )
        if summary.get("llm_calls"):
            print(
                f"   стоимость: {summary.get('llm_calls_per_scenario', 0)} "
                f"LLM-вызовов и {summary.get('tool_calls_per_scenario', 0)} "
                f"инструментов на сценарий, "
                f"{summary.get('tokens_per_scenario', 0):g} токенов на сценарий"
            )

    by_id: dict[str, dict[str, str]] = {}
    for run in runs:
        for item in run.scenarios:
            by_id.setdefault(item["id"], {})[run.entry.label] = item["status"]
    changed = [
        scenario_id
        for scenario_id, statuses in by_id.items()
        if len(set(statuses.values())) > 1
    ]
    if changed:
        print(f"\nРасхождения: {', '.join(changed[:12])}")
        if len(changed) > 12:
            print(f"   и ещё {len(changed) - 12}")

    stage_runs = [
        run
        for run in runs
        if isinstance(run.summary, dict) and run.summary.get("stages")
    ]
    if stage_runs:
        print("\nЭтапы пайплайна (сумма по сценариям, с):")
        print(
            f"{'Модель':18} {'LLM':>8} {'Поиск':>8} {'Индекс':>8} "
            f"{'Вектор':>8} {'Реранк':>8}"
        )
        for run in stage_runs:
            summary = run.summary
            print(
                f"{run.entry.label:18} "
                f"{_stage_seconds(summary, 'llm'):8.1f} "
                f"{_stage_seconds(summary, 'search_videos'):8.1f} "
                f"{_stage_seconds(summary, 'index_video'):8.1f} "
                f"{_stage_seconds(summary, 'vector_search'):8.1f} "
                f"{_stage_seconds(summary, 'rerank'):8.1f}"
            )

    resource_runs = [run for run in runs if run.resources.samples]
    if resource_runs:
        print("\nНагрузка во время прогона (среднее / максимум):")
        print(
            f"{'Модель':18} {'GPU, %':16} {'VRAM пик':14} "
            f"{'CPU, %':16} {'RAM пик':14}"
        )
        for run in resource_runs:
            res = run.resources
            gpu_util = (
                f"{res.gpu_util_avg or 0:.0f} / {res.gpu_util_max or 0:.0f}"
                if res.gpu_util_avg is not None
                else "—"
            )
            vram = (
                f"{res.gpu_mem_peak_mb / 1024:.1f} ГБ"
                if res.gpu_mem_peak_mb is not None
                else "—"
            )
            cpu = (
                f"{res.cpu_avg or 0:.0f} / {res.cpu_max or 0:.0f}"
                if res.cpu_avg is not None
                else "—"
            )
            ram = (
                f"{res.ram_used_peak_mb / 1024:.1f} ГБ"
                if res.ram_used_peak_mb is not None
                else "—"
            )
            print(
                f"{run.entry.label:18} {gpu_util:16} {vram:14} {cpu:16} {ram:14}"
            )

    answer_dirs = [
        (run.entry.label, run.outdir / "answers")
        for run in runs
        if (run.outdir / "answers").is_dir()
    ]
    if answer_dirs:
        print("\nОтветы для ручного разбора:")
        for label, path in answer_dirs:
            print(f"   {label:18} {path}")

    print(f"\nCSV по моделям:  {paths['csv']}")
    print(f"CSV по сценариям: {paths['scenarios']}")
    print(f"JSON:            {paths['json']}")


def write_live_report(runs: Sequence[ModelRun], outdir: Path) -> dict[str, Path]:
    """Пишет отдельный отчёт smoke живого пайплайна (не матрицу сравнения)."""
    outdir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for run in runs:
        if not run.scenarios:
            rows.append(
                {
                    "label": run.entry.label,
                    "model": run.entry.model_id,
                    "scenario": "",
                    "type": "",
                    "status": "ERROR",
                    "quality": "",
                    "infra_error": "",
                    "expected_error": "",
                    "elapsed_sec": "",
                    "failed_checks": "",
                    "run_error": run.error,
                }
            )
            continue
        for item in run.scenarios:
            rows.append(
                {
                    "label": run.entry.label,
                    "model": run.entry.model_id,
                    "scenario": item["id"],
                    "type": item["type"],
                    "status": item["status"],
                    "quality": item["quality"],
                    "infra_error": item.get("infra_error") or "",
                    "expected_error": item.get("expected_error_detail") or "",
                    "elapsed_sec": (
                        "" if item.get("elapsed_sec") is None else item["elapsed_sec"]
                    ),
                    "failed_checks": "; ".join(item["failed_checks"]),
                    "run_error": run.error,
                }
            )

    payload = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "mode": "live",
        "scenarios": list(LIVE_SCENARIO_IDS),
        "models": [
            {"label": run.entry.label, "model": run.entry.model_id}
            for run in runs
        ],
        "rows": rows,
    }
    json_path = outdir / "live_report.json"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    csv_path = outdir / "live_report.csv"
    if rows:
        with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return {"json": json_path, "csv": csv_path}


def print_live_summary(runs: Sequence[ModelRun], paths: dict[str, Path]) -> None:
    """Печатает итог живой проверки без рейтинга моделей."""
    print("\n" + "=" * 72)
    print("LIVE smoke: проверка живого пайплайна YouTube")
    for run in runs:
        if not run.scenarios:
            print(f"{run.entry.label:18} — ошибка: {run.error or 'нет отчёта'}")
            continue
        total = len(run.scenarios)
        passed = sum(
            1
            for item in run.scenarios
            if item["status"] == "PASS" and item["quality"] != "FAIL"
        )
        infra = sum(1 for item in run.scenarios if item.get("infra_error"))
        line = (
            f"{run.entry.label:18} PASS {passed}/{total}, "
            f"инфраструктурных сбоев: {infra}"
        )
        print(line)
        failed = _failed_scenarios(run)
        if failed:
            print(f"   не PASS: {', '.join(failed)}")
        if run.error:
            print(f"   ошибка запуска: {run.error}")
    print(f"\nJSON: {paths['json']}")
    print(f"CSV:  {paths['csv']}")


def configure_console() -> None:
    """Печатать emoji и кириллицу без UnicodeEncodeError."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Сравнить локальные LLM на eval-сценариях по очереди."
    )
    parser.add_argument(
        "--model",
        action="append",
        default=[],
        help="Явная модель: метка=ID (можно несколько раз)",
    )
    parser.add_argument(
        "--only-models",
        default="",
        help="Прогнать только эти метки через запятую",
    )
    parser.add_argument(
        "--only",
        default="",
        help="Передать в run_eval: id или тип сценария через запятую",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Передать в run_eval: первые N сценариев",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Быстрый срез из 8 сценариев вместо всего набора",
    )
    parser.add_argument(
        "--vs-prod",
        action="store_true",
        help=(
            "Сравнить продовую qwen3.5-2b с дообученной mi/qwen3-4b на быстром "
            "срезе из 8 сценариев (офлайн по умолчанию)"
        ),
    )
    parser.add_argument(
        "--scenarios",
        type=Path,
        default=DEFAULT_SCENARIOS,
        help="JSONL сценариев, передаётся в run_eval",
    )
    parser.add_argument(
        "--models-file",
        type=Path,
        default=DEFAULT_CANDIDATES_PATH,
        help="JSON со списком моделей (по умолчанию data/model_candidates.json)",
    )
    parser.add_argument(
        "--reranker-device",
        choices=("cpu", "cuda"),
        default="",
        help="Передать RERANKER_DEVICE в run_eval: cpu или cuda (по умолчанию из .env)",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=None,
        help="Каталог сравнения (по умолчанию eval_results/compare-<дата>)",
    )
    parser.add_argument(
        "--judge",
        action="store_true",
        help="Звать судью в каждом прогоне (по умолчанию только правила)",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help=(
            "Smoke живого пайплайна на 3–4 сценариях с реальным YouTube; "
            "отдельный отчёт, не матрица сравнения"
        ),
    )
    parser.add_argument(
        "--judge-model",
        default="",
        help="Фиксированный ID судьи; по умолчанию судит сама тестируемая модель",
    )
    parser.add_argument(
        "--no-unload",
        action="store_true",
        help="Не выгружать модели через lms между прогонами",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Не делать короткий прогрев перед прогоном",
    )
    parser.add_argument(
        "--no-resources",
        action="store_true",
        help="Не собирать нагрузку GPU/CPU/RAM",
    )
    parser.add_argument(
        "--sample-interval",
        type=float,
        default=2.0,
        help="Интервал опроса GPU/CPU/RAM в секундах (по умолчанию 2)",
    )
    parser.add_argument(
        "--pause",
        action="store_true",
        help="Ждать Enter перед каждой моделью (ручная выгрузка)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Ошибка, если модель не найдена или прогон завершился неудачно",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Показать модели и команды, ничего не запуская",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="Показать ID моделей из LM Studio и выйти",
    )
    return parser.parse_args()


def main() -> int:
    configure_console()
    args = parse_args()
    try:
        overrides = parse_model_overrides(args.model)
    except ValueError as error:
        print(f"❌ {error}")
        return 2

    candidates_path = (
        DEFAULT_PROD_CANDIDATES_PATH if args.vs_prod else args.models_file
    )
    try:
        candidates = load_candidates(candidates_path)
    except (OSError, ValueError) as error:
        print(f"❌ {error}")
        return 2

    if args.list_models:
        try:
            for model_id in fetch_available_models():
                print(model_id)
        except (urllib.error.URLError, TimeoutError) as error:
            print(f"❌ LM Studio недоступен: {error}")
            return 1
        return 0

    available: list[str] = []
    try:
        available = fetch_available_models()
    except (urllib.error.URLError, TimeoutError) as error:
        if not overrides and not args.dry_run:
            print(f"❌ LM Studio недоступен: {error}")
            print("   Запусти сервер или укажи модели через --model метка=ID.")
            return 1
        print(f"⚠️ Не удалось получить список моделей: {error}")

    only_labels = [
        part.strip() for part in args.only_models.split(",") if part.strip()
    ]
    models, missing = resolve_models(
        available,
        overrides,
        only_labels,
        allow_fallback=args.dry_run,
        candidates=candidates,
    )
    if missing:
        print("⚠️ Не найдены в LM Studio: " + ", ".join(item.label for item in missing))
        if available:
            print("   Доступны: " + ", ".join(available))
        print("   Скачай их или укажи --model метка=ID.")
    if not models:
        print("❌ Нет моделей для сравнения.")
        return 1
    if missing and args.strict:
        return 1

    judge = args.judge or bool(args.judge_model)
    live = bool(args.live)
    quick = args.quick or args.vs_prod
    if live:
        only = args.only or ",".join(LIVE_SCENARIO_IDS)
    else:
        only = args.only or (",".join(QUICK_SCENARIO_IDS) if quick else "")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    outdir = args.outdir or (
        DEFAULT_RESULTS_DIR / (f"live-{stamp}" if live else f"compare-{stamp}")
    )

    print(f"🚀 Моделей к сравнению: {len(models)}")
    print(
        "   Режим: "
        + (
            "LIVE smoke (реальный YouTube, отдельный отчёт)"
            if live
            else "офлайн-фикстуры (без YouTube)"
        )
    )
    print(f"   Сценарии: {only or 'весь набор'}")
    print(f"   Судья: {'включён' if judge else 'выключен (только правила)'}")
    resources_label = (
        "выключены"
        if args.no_resources
        else f"GPU/CPU/RAM каждые {args.sample_interval:g} с"
    )
    print(f"   Ресурсы: {resources_label}")
    print(f"   Отчёт: {outdir}")
    if args.dry_run:
        for entry in models:
            print(f"\n--- {entry.label}: {entry.model_id}")
            print("   " + " ".join(build_eval_command(
                entry.model_id,
                outdir / safe_dir_name(entry.label),
                only=only,
                limit=args.limit,
                judge=judge,
                scenarios=args.scenarios,
                offline=not live,
            )))
        return 0

    outdir.mkdir(parents=True, exist_ok=True)

    if not args.no_unload:
        ok, detail = unload_all_models()
        if not ok:
            print(f"⚠️ Не удалось выгрузить модели через lms: {detail}")
            print("   Закрой модель в LM Studio вручную или используй --no-unload.")

    runs: list[ModelRun] = []
    interrupted = False
    try:
        for number, entry in enumerate(models, 1):
            print(f"\n--- [{number}/{len(models)}] {entry.label} ({entry.model_id}) ---")
            if not args.no_unload and number > 1:
                ok, detail = unload_all_models()
                if ok:
                    print("   Предыдущая модель выгружена.")
                else:
                    print(f"   ⚠️ Не удалось выгрузить предыдущую модель: {detail}")
            if args.pause:
                input("   Нажми Enter, когда LM Studio освободит память...")

            if not args.no_warmup:
                error = warmup_model(entry.model_id)
                if error:
                    run = ModelRun(
                        entry=entry,
                        outdir=outdir / safe_dir_name(entry.label),
                        error=f"прогрев не удался: {error}",
                    )
                    runs.append(run)
                    print(f"   ❌ {run.error}")
                    continue

            model_dir = outdir / safe_dir_name(entry.label)
            model_dir.mkdir(parents=True, exist_ok=True)
            # Отдельный Chroma на модель: иначе вторая модель увидит видео,
            # проиндексированные первой, и сравнение станет нечестным.
            chroma_dir = prepare_chroma_dir(model_dir)
            env = os.environ.copy()
            env["LM_STUDIO_MODEL"] = entry.model_id
            env["CHROMA_DIR"] = str(chroma_dir)
            env["CHECKPOINT_DB"] = str(PROJECT_ROOT / "eval_memory.db")
            if args.reranker_device:
                env["RERANKER_DEVICE"] = args.reranker_device
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONUNBUFFERED"] = "1"
            if judge:
                env["JUDGE_MODEL"] = args.judge_model or entry.model_id

            command = build_eval_command(
                entry.model_id,
                model_dir,
                only=only,
                limit=args.limit,
                judge=judge,
                scenarios=args.scenarios,
                offline=not live,
            )
            resources = ResourceStats()
            monitor = None
            if not args.no_resources:
                monitor = ResourceMonitor(interval=args.sample_interval)
                monitor.start()
            started = time.perf_counter()
            try:
                result = subprocess.run(command, cwd=PROJECT_ROOT, env=env)
            finally:
                if monitor is not None:
                    resources = monitor.stop()
                    if monitor.samples:
                        write_resources_csv(
                            monitor.samples,
                            model_dir / "resources.csv",
                        )
                    if resources.error:
                        print(f"   ⚠️ {resources.error}")
            run = ModelRun(
                entry=entry,
                outdir=model_dir,
                returncode=result.returncode,
                seconds=time.perf_counter() - started,
                resources=resources,
            )
            read_report(run)
            runs.append(run)
            if run.returncode != 0:
                print(f"   ⚠️ run_eval завершился с кодом {run.returncode}")
            if run.error:
                print(f"   ⚠️ {run.error}")
            else:
                summary = run.summary
                print(
                    f"   ✅ Rule {_rate(summary, 'pass_rate', 'passed', 'scored')}, "
                    f"среднее {summary.get('avg_seconds', 0):.1f} с"
                )
            if run.resources.samples:
                res = run.resources
                gpu = (
                    f", GPU {res.gpu_util_avg:.0f}%"
                    if res.gpu_util_avg is not None
                    else ""
                )
                vram = (
                    f", VRAM {res.gpu_mem_peak_mb / 1024:.1f} ГБ"
                    if res.gpu_mem_peak_mb is not None
                    else ""
                )
                cpu = (
                    f", CPU {res.cpu_avg:.0f}%"
                    if res.cpu_avg is not None
                    else ""
                )
                ram = (
                    f", RAM {res.ram_used_peak_mb / 1024:.1f} ГБ"
                    if res.ram_used_peak_mb is not None
                    else ""
                )
                print(f"   📈 Нагрузка{gpu}{vram}{cpu}{ram}")
    except KeyboardInterrupt:
        interrupted = True
        print("\n⏹ Остановлено пользователем. Сохраняю то, что уже готово.")
    finally:
        if not args.no_unload:
            unload_all_models()

    if live:
        paths = write_live_report(runs, outdir)
        print_live_summary(runs, paths)
    else:
        paths = write_comparison(runs, outdir)
        print_summary(runs, paths)
    if interrupted:
        return 130
    if args.strict and any(run.error or run.returncode != 0 for run in runs):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
