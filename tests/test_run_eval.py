"""Тесты раннера eval: без сети, LLM и моделей."""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from scripts import run_eval
from youtube_rag.evaluation import Scenario, evaluate, message_trajectory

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
