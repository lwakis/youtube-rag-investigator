"""Фабрика LLM-клиента и безопасный вызов модели."""

from typing import Any

import openai
from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI

from youtube_rag.config import (
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MAX_RETRIES,
    LLM_MODEL,
    LLM_TEMPERATURE,
    LLM_TIMEOUT,
)
from youtube_rag.agent.usage import record_llm_usage
from youtube_rag.timing import stage


class LLMUnavailableError(RuntimeError):
    """Сервер LLM недоступен или не может обработать запрос."""


def make_llm(
    temperature: float = LLM_TEMPERATURE,
    *,
    model: str | None = None,
) -> ChatOpenAI:
    """Создаёт клиент к LM Studio, Ollama, vLLM или другому OpenAI-совместимому API.

    ``model`` позволяет взять другую локальную модель (например, для судьи),
    не меняя настройки агента.
    """
    return ChatOpenAI(
        model=model or LLM_MODEL,
        base_url=LLM_BASE_URL,
        api_key=LLM_API_KEY,
        temperature=temperature,
        timeout=LLM_TIMEOUT,
        max_retries=LLM_MAX_RETRIES,
    )


def invoke_llm(llm: Any, messages: list[BaseMessage]) -> BaseMessage:
    """Вызывает модель и переводит сетевые ошибки в понятный текст.

    Ловятся только ошибки OpenAI-клиента. Остальные исключения должны всплывать:
    иначе баг в коде выглядел бы как «сервер недоступен», и его было бы не найти.
    """
    response: BaseMessage | None = None
    try:
        with stage("llm"):
            response = llm.invoke(messages)
            return response
    # APITimeoutError — наследник APIConnectionError, поэтому идёт первым.
    except openai.APITimeoutError as error:
        raise LLMUnavailableError(
            f"⚠️ Модель не ответила за {LLM_TIMEOUT:.0f} с. "
            "Скорее всего, она ещё загружается — попробуйте повторить запрос."
        ) from error
    except openai.APIConnectionError as error:
        raise LLMUnavailableError(
            f"⚠️ Нет связи с сервером LLM ({LLM_BASE_URL}). "
            "Проверьте, что он запущен и локальный сервер включён."
        ) from error
    # AuthenticationError, NotFoundError и остальные статусы — наследники
    # APIStatusError, поэтому общий обработчик идёт после них.
    except openai.AuthenticationError as error:
        raise LLMUnavailableError(
            "⚠️ Сервер LLM отклонил API-ключ. Проверьте LM_STUDIO_API_KEY."
        ) from error
    except openai.NotFoundError as error:
        raise LLMUnavailableError(
            f"⚠️ Модель «{LLM_MODEL}» не найдена. "
            "Загрузите её на сервере или проверьте LM_STUDIO_MODEL."
        ) from error
    except openai.APIStatusError as error:
        raise LLMUnavailableError(
            f"⚠️ Сервер LLM вернул ошибку {error.status_code}. Повторите позже."
        ) from error
    finally:
        # Считаем и успешные ответы, и неудачные попытки: для стоимости важно,
        # сколько раз модель вообще вызывали. Токены есть только у ответа.
        record_llm_usage(response)
