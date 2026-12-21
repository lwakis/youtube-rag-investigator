"""Тесты учёта LLM-вызовов и токенов: без сети, LLM и Chroma."""

import pytest
from langchain_core.messages import AIMessage

from youtube_rag.agent.llm import invoke_llm
from youtube_rag.agent.usage import (
    collect_usage,
    empty_usage,
    extract_usage,
    merge_usage,
    record_llm_usage,
)


def test_extract_usage_reads_langchain_usage_metadata():
    message = AIMessage(
        content="ok",
        usage_metadata={
            "input_tokens": 100,
            "output_tokens": 20,
            "total_tokens": 120,
            "input_token_details": {"cache_read": 40},
        },
    )

    assert extract_usage(message) == {
        "calls": 1,
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "total_tokens": 120,
        "cached_tokens": 40,
    }


def test_extract_usage_falls_back_to_response_metadata():
    message = AIMessage(
        content="ok",
        response_metadata={
            "token_usage": {
                "prompt_tokens": 12,
                "completion_tokens": 3,
                "total_tokens": 15,
                "prompt_tokens_details": {"cached_tokens": 4},
            }
        },
    )

    assert extract_usage(message) == {
        "calls": 1,
        "prompt_tokens": 12,
        "completion_tokens": 3,
        "total_tokens": 15,
        "cached_tokens": 4,
    }


def test_extract_usage_counts_call_without_token_metadata():
    assert extract_usage(AIMessage(content="ok")) == {**empty_usage(), "calls": 1}
    assert extract_usage(None) == {**empty_usage(), "calls": 1}


def test_collect_usage_sums_calls_and_tokens_inside_context_only():
    message = AIMessage(
        content="ok",
        usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
    )

    record_llm_usage(message)  # вне сбора — no-op

    with collect_usage() as totals:
        record_llm_usage(message)
        record_llm_usage(None)

    assert totals.as_dict() == {
        "calls": 2,
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
        "cached_tokens": 0,
    }


def test_invoke_llm_records_successful_and_failed_calls():
    class FakeLLM:
        def invoke(self, messages):
            return AIMessage(
                content="ok",
                usage_metadata={
                    "input_tokens": 7,
                    "output_tokens": 3,
                    "total_tokens": 10,
                },
            )

    class FailingLLM:
        def invoke(self, messages):
            raise ValueError("bug")

    with collect_usage() as totals:
        invoke_llm(FakeLLM(), [])
        with pytest.raises(ValueError):
            invoke_llm(FailingLLM(), [])

    assert totals.calls == 2
    assert totals.prompt_tokens == 7
    assert totals.completion_tokens == 3
    assert totals.total_tokens == 10


def test_merge_usage_sums_scenarios():
    target = empty_usage()
    merge_usage(
        target,
        {
            "calls": 3,
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
            "cached_tokens": 40,
        },
    )
    merge_usage(target, {"calls": 2, "total_tokens": 30})

    assert target["calls"] == 5
    assert target["prompt_tokens"] == 100
    assert target["total_tokens"] == 150
    assert target["cached_tokens"] == 40
