"""Тесты деградации при недоступном сервере LLM."""

import httpx
import openai
import pytest
from langchain_core.messages import HumanMessage

from youtube_rag.agent.llm import (
    LLMUnavailableError,
    invoke_llm,
    make_llm,
)
from youtube_rag.config import LLM_BASE_URL, LLM_MAX_RETRIES, LLM_MODEL, LLM_TIMEOUT


class FailingLLM:
    """Заглушка, которая бросает заранее заданное исключение."""

    def __init__(self, error: Exception):
        self.error = error

    def invoke(self, messages):
        raise self.error


def _request() -> httpx.Request:
    return httpx.Request("POST", "http://localhost:1234/v1/chat/completions")


def _raises(error: Exception, expected: str) -> str:
    with pytest.raises(LLMUnavailableError) as excinfo:
        invoke_llm(FailingLLM(error), [])
    message = str(excinfo.value)
    assert expected in message
    return message


def test_connection_error_becomes_friendly_message():
    message = _raises(
        openai.APIConnectionError(request=_request()),
        "Нет связи с сервером LLM",
    )
    assert LLM_BASE_URL in message


def test_timeout_is_reported_before_connection_error():
    message = _raises(openai.APITimeoutError(request=_request()), "не ответила")
    assert f"{LLM_TIMEOUT:.0f}" in message


def test_missing_model_is_reported():
    response = httpx.Response(404, request=_request())
    error = openai.NotFoundError("model not found", response=response, body=None)
    message = _raises(error, "не найдена")
    assert LLM_MODEL in message


def test_rejected_api_key_is_reported():
    response = httpx.Response(401, request=_request())
    error = openai.AuthenticationError("unauthorized", response=response, body=None)
    _raises(error, "API-ключ")


def test_server_status_error_is_reported():
    response = httpx.Response(500, request=_request())
    error = openai.InternalServerError("boom", response=response, body=None)
    _raises(error, "500")


def test_langchain_wrapped_connection_error_is_mapped():
    """LangChain переупаковывает ошибки openai в свои подклассы."""
    from langchain_openai.chat_models.base import OpenAIConnectionError

    _raises(OpenAIConnectionError(request=_request()), "Нет связи с сервером LLM")


def test_unknown_errors_are_not_hidden():
    """Баг в коде не должен выглядеть как «сервер недоступен»."""
    with pytest.raises(ValueError, match="bug"):
        invoke_llm(FailingLLM(ValueError("bug")), [])


def test_make_llm_sets_timeout_and_retries():
    llm = make_llm()
    assert llm.request_timeout == LLM_TIMEOUT
    assert llm.max_retries == LLM_MAX_RETRIES


def test_make_llm_accepts_model_override():
    llm = make_llm(model="judge-model")

    assert llm.model_name == "judge-model"


def test_agent_node_turns_llm_failure_into_message(monkeypatch):
    from youtube_rag.agent import graph

    monkeypatch.setattr(
        graph,
        "get_llm",
        lambda: FailingLLM(openai.APIConnectionError(request=_request())),
    )

    result = graph.agent_node({"messages": [HumanMessage(content="привет")]})

    message = result["messages"][0]
    assert "Нет связи с сервером LLM" in message.content
    assert message.additional_kwargs["error"] is True
    assert not getattr(message, "tool_calls", None)
