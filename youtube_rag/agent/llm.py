"""Фабрика LLM-клиента для OpenAI-совместимых серверов."""

from langchain_openai import ChatOpenAI

from youtube_rag.config import (
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MODEL,
    LLM_TEMPERATURE,
)


def make_llm(temperature: float = LLM_TEMPERATURE) -> ChatOpenAI:
    """Создаёт клиент к LM Studio, Ollama, vLLM или другому OpenAI-совместимому API."""
    return ChatOpenAI(
        model=LLM_MODEL,
        base_url=LLM_BASE_URL,
        api_key=LLM_API_KEY,
        temperature=temperature,
    )
