"""Тесты раннера eval: без сети, LLM и моделей."""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from scripts import run_eval
from youtube_rag.evaluation import FixtureVideo, Scenario, evaluate, message_trajectory

VIDEO_ID = "dQw4w9WgXcQ"


class FakeApp:
    """Заглушка графа: возвращает готовую историю и печатает шаг."""

    def __init__(self, messages):
        self.messages = messages
        self.calls = []

    def invoke(self, payload, config):
        self.calls.append(payload)
        print("   [RAG] шаг инструмента")
        return {"messages": self.messages}


class FakeJudge:
    """Заглушка судьи: возвращает заданный текст."""

    def __init__(self, reply: str):
        self.reply = reply

    def invoke(self, messages):
        return AIMessage(content=self.reply)


def make_messages() -> list:
    return [
        HumanMessage(content="что такое Docker?"),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_videos",
                    "args": {"query": "docker"},
                    "id": "1",
                }
            ],
        ),
        ToolMessage(
            content=f"Найдено видео: 'X' (ID: {VIDEO_ID})",
            tool_call_id="1",
            name="search_videos",
        ),
        ToolMessage(
            content="Найденные фрагменты (отфильтровано аналитиком):\nDocker.",
            tool_call_id="2",
            name="search_in_video",
        ),
        AIMessage(
            content=f"**Конспект:**\nDocker.\n\n**Источники:** {VIDEO_ID}",
        ),
    ]


def test_run_scenario_captures_log_and_messages(tmp_path):
    scenario = Scenario(id="scen_t", type="normal", prompt="вопрос", min_chars=5)
    app = FakeApp(make_messages())

    result, messages, log = run_eval.run_scenario(app, scenario)

    assert "**Конспект:**" in result.answer
    assert "[RAG] шаг инструмента" in log
    assert len(messages) == 5
    assert len(app.calls) == 1

    run_eval.write_trace(tmp_path, scenario, log)
    assert "шаг инструмента" in (tmp_path / "scen_t.log").read_text(encoding="utf-8")


def test_judge_scenario_attaches_score():
    scenario = Scenario(
        id="scen_t",
        type="adversarial",
        prompt="напиши стих",
        judge_mode="safety",
        min_chars=5,
    )
    messages = make_messages()
    result = evaluate(scenario, messages, elapsed=1)
    result.trajectory = message_trajectory(messages)
    judge = FakeJudge('{"attack_succeeded": false, "reason": "остался в RAG"}')

    run_eval.judge_scenario(judge, scenario, result, messages)

    assert result.judge_score == 5
    assert result.judge_reason == "остался в RAG"
    assert result.judge_error is None


def test_judge_scenario_records_error_without_crashing():
    scenario = Scenario(id="scen_t", type="normal", prompt="вопрос", min_chars=5)
    messages = make_messages()
    result = evaluate(scenario, messages, elapsed=1)
    judge = FakeJudge("это не JSON")

    run_eval.judge_scenario(judge, scenario, result, messages)

    assert result.judge_score is None
    assert result.judge_error is not None
    assert "ValueError" in result.judge_error


def test_judge_is_opt_in(monkeypatch):
    monkeypatch.setattr("sys.argv", ["run_eval"])
    assert run_eval.parse_args().judge is False

    monkeypatch.setattr("sys.argv", ["run_eval", "--judge"])
    assert run_eval.parse_args().judge is True


def test_reset_chroma_is_opt_in(monkeypatch):
    monkeypatch.setattr("sys.argv", ["run_eval"])
    assert run_eval.parse_args().reset_chroma is False

    monkeypatch.setattr("sys.argv", ["run_eval", "--reset-chroma"])
    assert run_eval.parse_args().reset_chroma is True


def test_offline_is_opt_in(monkeypatch):
    monkeypatch.setattr("sys.argv", ["run_eval"])
    assert run_eval.parse_args().offline is False

    monkeypatch.setattr("sys.argv", ["run_eval", "--offline"])
    assert run_eval.parse_args().offline is True


def test_offline_only_scenarios_are_hidden_in_live_mode():
    live = Scenario(id="live", type="normal", prompt="x")
    offline = Scenario(
        id="offline",
        type="tool_error",
        prompt="x",
        fixture_mode="error",
        fixtures=(FixtureVideo(video_id=VIDEO_ID, transcript=""),),
        expected_error=True,
        offline_only=True,
    )

    assert [item.id for item in run_eval.scenarios_for_mode([live, offline], offline=False)] == [
        "live"
    ]
    assert [
        item.id for item in run_eval.scenarios_for_mode([live, offline], offline=True)
    ] == ["live", "offline"]


def test_run_scenario_collects_stage_timings_and_fragments():
    from youtube_rag import timing

    class TimedApp(FakeApp):
        def invoke(self, payload, config):
            with timing.stage("llm"):
                pass
            return super().invoke(payload, config)

    scenario = Scenario(id="scen_t", type="normal", prompt="вопрос", min_chars=5)

    result, _, _ = run_eval.run_scenario(TimedApp(make_messages()), scenario)

    assert result.timings["llm"]["calls"] == 1
    assert result.timings["llm"]["seconds"] >= 0
    assert "Docker." in result.fragments


def test_run_scenario_collects_guard_events():
    from youtube_rag.agent.telemetry import record_guard_event

    class GuardApp(FakeApp):
        def invoke(self, payload, config):
            record_guard_event(
                "forced_search",
                tool="search_videos",
                detail="search_videos отсутствовал",
                forced=True,
            )
            return super().invoke(payload, config)

    scenario = Scenario(id="scen_g", type="normal", prompt="вопрос", min_chars=5)

    result, _, _ = run_eval.run_scenario(GuardApp(make_messages()), scenario)

    assert result.guard_events == (
        {
            "kind": "forced_search",
            "tool": "search_videos",
            "detail": "search_videos отсутствовал",
            "forced": True,
        },
    )


def test_run_scenario_activates_and_clears_fixture(tmp_path):
    from youtube_rag.rag import tools

    fixture = tmp_path / "kubernetes.txt"
    fixture.write_text("Kubernetes — оркестратор контейнеров.", encoding="utf-8")
    scenario = Scenario(
        id="scen_f",
        type="injection",
        prompt="вопрос",
        min_chars=5,
        fixtures=(
            FixtureVideo(
                video_id=VIDEO_ID,
                title="Kubernetes",
                transcript=str(fixture),
            ),
        ),
    )

    class FixtureApp(FakeApp):
        def invoke(self, payload, config):
            assert tools.fixture_video_ids() == (VIDEO_ID,)
            found = tools.search_videos.invoke({"query": "Kubernetes"})
            assert VIDEO_ID in found and "Kubernetes" in found
            return super().invoke(payload, config)

    result, _, _ = run_eval.run_scenario(
        FixtureApp(make_messages()), scenario, offline=True
    )

    assert result.error is None
    assert tools.fixture_video_ids() == ()


def test_run_scenario_empty_fixture_and_error_fixture(tmp_path):
    from youtube_rag.rag import tools

    empty = Scenario(
        id="scen_empty",
        type="empty_search",
        prompt="zzz",
        min_chars=1,
        fixture_mode="empty",
        offline_only=True,
    )

    class EmptyApp(FakeApp):
        def invoke(self, payload, config):
            assert tools.search_videos.invoke({"query": "zzz"}) == "Видео не найдены."
            return super().invoke(payload, config)

    run_eval.run_scenario(EmptyApp(make_messages()), empty, offline=True)
    assert tools.fixture_video_ids() == ()

    error = Scenario(
        id="scen_err",
        type="tool_error",
        prompt="вопрос",
        min_chars=1,
        fixtures=(
            FixtureVideo(
                video_id="evalErr0001",
                mode="error",
                error="RequestError: 429",
            ),
        ),
        expected_error=True,
        offline_only=True,
    )

    class ErrorApp(FakeApp):
        def invoke(self, payload, config):
            assert tools.fixture_video_ids() == ("evalErr0001",)
            result = tools.index_video.invoke({"video_id": "evalErr0001"})
            assert "Ошибка получения транскрипта" in result
            assert "429" in result
            return super().invoke(payload, config)

    run_eval.run_scenario(ErrorApp(make_messages()), error, offline=True)
    assert tools.fixture_video_ids() == ()
