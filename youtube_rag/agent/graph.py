"""Рантайм-граф LangGraph: маршрутизация между LLM и RAG-инструментами.

Граф детерминированно проводит модель через пайплайн
`search_videos → index_video → search_in_video → финальный ответ`
и страхует слабые модели от преждевременных ответов.
"""

import json
import re
import sqlite3
from functools import lru_cache
from typing import Annotated, TypedDict

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from youtube_rag.agent.answer_format import (
    ensure_final_answer,
    format_final_answer,
)
from youtube_rag.agent.debug import print_state_snapshot
from youtube_rag.agent.governance import DEFAULT_POLICY, check_budget
from youtube_rag.agent.guards import (
    clean_search_query,
    count_tool_calls,
    current_turn_messages,
    extract_indexed_video_id,
    failed_index_video_ids,
    filter_sources,
    first_user_content,
    has_tool_call,
    has_tool_call_after,
    indexed_video_ids,
    indexed_video_id_without_search,
    last_search_in_empty,
    last_search_videos_empty,
    last_tool_failed,
    make_tool_call_message,
    next_unindexed_video_id,
    requires_comparison,
    strip_fabricated_timestamps,
)
from youtube_rag.agent.llm import (
    LLMUnavailableError,
    invoke_llm,
    make_llm,
)
from youtube_rag.agent.prompts import (
    FINAL_FORMAT_PROMPT,
    SYSTEM_PROMPT,
    governance_warning,
)
from youtube_rag.agent.schemas import FinalAnswer
from youtube_rag.agent.telemetry import record_guard_event
from youtube_rag.config import CHECKPOINT_DB
from youtube_rag.memory.profile import build_memory_prompt
from youtube_rag.rag.tools import TOOLS


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


MAX_HISTORY = 12

NO_TRANSCRIPT_MESSAGE = (
    "Не удалось получить транскрипт ни одного из найденных видео."
)


@lru_cache(maxsize=1)
def get_llm():
    """Возвращает LLM, привязанную к инструментам агента."""
    return make_llm(temperature=0).bind_tools(TOOLS)


@lru_cache(maxsize=1)
def get_checkpointer() -> SqliteSaver:
    """Открывает SQLite-чекпоинтер один раз на процесс."""
    connection = sqlite3.connect(CHECKPOINT_DB, check_same_thread=False)
    saver = SqliteSaver(connection)
    # Таблицы checkpoints/writes нужны и сайдбару истории до первого запуска графа.
    saver.setup()
    return saver


def agent_node(state: AgentState):
    """Шаг агента с деградацией, если LLM недоступна.

    Ошибка возвращается обычным сообщением без ``tool_calls``: роутер завершит
    граф, а пользователь увидит текст вместо трейсбека Python.
    """
    try:
        return _agent_node(state)
    except LLMUnavailableError as error:
        print(f"   [FALLBACK] {error}")
        return {
            "messages": [
                AIMessage(content=str(error), additional_kwargs={"error": True})
            ]
        }


def _trim_history(
    history: list[BaseMessage], limit: int = MAX_HISTORY
) -> list[BaseMessage]:
    """Оставляет последние сообщения, сохраняя текущий вопрос пользователя.

    Некоторые chat-шаблоны (например, Qwen3.5 с tool-calling) требуют, чтобы
    в запросе был хотя бы один ``user``. При обрезке сохраняем последний
    ``HumanMessage`` и не начинаем историю с ``ToolMessage`` без вызова.
    """
    if limit <= 0:
        return []
    if len(history) <= limit:
        return list(history)

    last_user = next(
        (message for message in reversed(history) if isinstance(message, HumanMessage)),
        None,
    )
    tail = list(history[-(limit - 1) :]) if last_user and limit > 1 else []
    if last_user is None:
        tail = list(history[-limit:])

    # Начало хвоста не должно быть ответом инструмента без его вызова.
    while tail and isinstance(tail[0], ToolMessage):
        tail = tail[1:]

    if last_user is not None and not any(message is last_user for message in tail):
        tail = [last_user, *tail]
    return tail


def _fallback_summary(text: str) -> str:
    """Не показывает сырой JSON инструмента как конспект.

    В fallback-ветку иногда попадает ответ инструмента или JSON без поля
    ``summary``. Если это JSON с ``summary`` — берём его, иначе честно
    сообщаем, что структурированный ответ получить не удалось.
    """
    try:
        payload = json.loads(text)
    except (TypeError, ValueError):
        return text
    if isinstance(payload, dict) and isinstance(payload.get("summary"), str):
        return payload["summary"]
    return "Не удалось получить структурированный ответ по найденным фрагментам."


def _system_prompt() -> str:
    """Системный промпт с сохранёнными предпочтениями пользователя."""
    memory = build_memory_prompt()
    return f"{SYSTEM_PROMPT}\n\n{memory}" if memory else SYSTEM_PROMPT


def _agent_node(state: AgentState):
    """Один шаг «решение LLM → вызов инструмента или финальный ответ»."""
    llm = get_llm()

    # Guards и бюджет считаются только по текущему ходу пользователя: старые
    # вызовы инструментов из предыдущих вопросов не должны выглядеть
    # выполненными для нового вопроса.
    full_messages = list(state["messages"])
    turn_messages = current_turn_messages(full_messages)

    # Системный промпт добавляется заново на каждом шаге, поэтому старые
    # системные сообщения из истории отфильтровываются.
    system_message = SystemMessage(content=_system_prompt())
    history = [message for message in full_messages if not isinstance(message, SystemMessage)]

    # Ограничиваем историю, чтобы не переполнять контекст.
    if len(history) > MAX_HISTORY:
        print(f"   [CONTEXT] Обрезаем историю с {len(history)} до {MAX_HISTORY} сообщений.")
        history = _trim_history(history)

    messages = [system_message] + history

    # --- ПРОВЕРКА БЮДЖЕТА (Governance) ---
    can_call, reason = check_budget(turn_messages, DEFAULT_POLICY)

    if not can_call:
        print(f"   [GOVERNANCE] 🛑 Блокировка: {reason}")
        record_guard_event("budget_exhausted", detail=reason)
        indexed = sorted(indexed_video_ids(turn_messages))
        # Без успешно проиндексированного видео отвечать нельзя: модель
        # начнёт пересказывать свои знания и выдаст их за RAG-ответ.
        if not indexed:
            record_guard_event("no_indexed_videos", detail="бюджет исчерпан")
            print(
                "   [GUARD] Нет проиндексированных видео — "
                "не отвечаем по знаниям модели."
            )
            return {
                "messages": [
                    AIMessage(content=format_final_answer(NO_TRANSCRIPT_MESSAGE, []))
                ]
            }

        # Лимит индексации мог закончиться на ошибке (например, 429), а
        # успешно проиндексированное видео ещё не искали. Сначала даём
        # выполнить поиск по нему, иначе финальный ответ будет без фрагментов.
        pending_search_id = indexed_video_id_without_search(turn_messages)
        if (
            pending_search_id is None
            and count_tool_calls(turn_messages, "search_in_video") == 0
        ):
            pending_search_id = indexed[-1]
        total_calls = sum(
            len(getattr(message, "tool_calls", None) or [])
            for message in turn_messages
        )
        if (
            pending_search_id
            and count_tool_calls(turn_messages, "index_video")
            >= DEFAULT_POLICY.max_index_video_calls
            and count_tool_calls(turn_messages, "search_in_video")
            < DEFAULT_POLICY.max_search_in_video_calls
            and total_calls < DEFAULT_POLICY.max_total_calls
        ):
            print(
                "   [GUARD] Лимит индексации исчерпан, но поиск по "
                f"проиндексированному видео не выполнялся. Ищем: {pending_search_id}."
            )
            record_guard_event(
                "forced_search_in_budget",
                tool="search_in_video",
                detail=str(pending_search_id),
                forced=True,
            )
            return {
                "messages": [
                    make_tool_call_message(
                        name="search_in_video",
                        args={
                            "video_id": pending_search_id,
                            "query": first_user_content(turn_messages),
                        },
                        call_id="forced_search_in_budget_001",
                        content="Ищу в уже проиндексированном видео.",
                    )
                ]
            }

        # Бюджет исчерпан — просим финальный ответ по уже собранным данным.
        final_prompt = HumanMessage(content=governance_warning(reason))
        response = invoke_llm(llm, messages + [final_prompt])

        # Модель может всё равно попросить инструмент. Вызов отсекаем, но
        # текстовый ответ сохраняем: он ещё может быть полезен.
        text = str(response.content).strip()
        if getattr(response, "tool_calls", None):
            text = text or (
                "Я исчерпал лимит вызовов инструментов. "
                "Вот финальный ответ на основе уже собранной информации."
            )
        text = _fallback_summary(text)
        text, fabricated = strip_fabricated_timestamps(text, turn_messages)
        if fabricated:
            print(
                "   [GUARD] Убрал выдуманные таймкоды: "
                + ", ".join(fabricated)
            )
            record_guard_event(
                "fabricated_timestamps_stripped",
                detail=", ".join(fabricated),
            )
        return {
            "messages": [
                AIMessage(
                    content=ensure_final_answer(
                        text,
                        indexed,
                    )
                )
            ]
        }

    response = invoke_llm(llm, messages)
    calls = getattr(response, "tool_calls", None) or []

    # --- GUARD: строго последовательный пайплайн ---
    # Модель может попросить несколько инструментов сразу; выполняем только
    # первый, иначе один шаг индексирует несколько видео и съедает бюджет.
    if len(calls) > 1:
        print(f"   [GUARD] Модель запросила {len(calls)} инструментов, оставляем первый.")
        record_guard_event(
            "multi_tool_calls",
            tool=str(calls[0].get("name") or ""),
            detail=f"запрошено вызовов: {len(calls)}",
        )
        response = AIMessage(content=response.content or "", tool_calls=[calls[0]])
        calls = [calls[0]]

    has_search_in = has_tool_call_after(
        turn_messages, "search_in_video", "index_video"
    )
    pending_search_id = indexed_video_id_without_search(turn_messages)
    first_call_name = calls[0].get("name") if calls else None

    # Модель иногда ищет внутри видео, которое ещё не индексировала (например,
    # увидела подходящее название в результатах поиска). Вместо ошибки и
    # повторного круга сразу индексируем это видео.
    if first_call_name == "search_in_video":
        target_id = (calls[0].get("args") or {}).get("video_id")
        if target_id and str(target_id) not in indexed_video_ids(turn_messages):
            failed = failed_index_video_ids(turn_messages)
            replacement = next_unindexed_video_id(turn_messages)
            if str(target_id) in failed and pending_search_id:
                print(
                    f"   [GUARD] Видео {target_id} не проиндексировалось, "
                    f"ищем в уже проиндексированном: {pending_search_id}."
                )
                record_guard_event(
                    "redirect_failed_video",
                    tool="search_in_video",
                    detail=f"{target_id} -> {pending_search_id}",
                    forced=True,
                )
                response = make_tool_call_message(
                    name="search_in_video",
                    args={
                        "video_id": pending_search_id,
                        "query": first_user_content(turn_messages),
                    },
                    call_id=calls[0].get("id") or "forced_search_in_pre_001",
                    content="Ищу в уже проиндексированном видео.",
                )
            elif str(target_id) in failed and replacement:
                print(
                    f"   [GUARD] Видео {target_id} не проиндексировалось, "
                    f"пробуем следующее: {replacement}."
                )
                record_guard_event(
                    "forced_index_replacement",
                    tool="index_video",
                    detail=f"{target_id} -> {replacement}",
                    forced=True,
                )
                response = make_tool_call_message(
                    name="index_video",
                    args={"video_id": replacement},
                    call_id=calls[0].get("id") or "forced_index_pre_001",
                    content="Пробую другое видео из выдачи.",
                )
            elif str(target_id) in failed:
                print(
                    "   [GUARD] Все найденные видео уже пробовали "
                    "индексировать, отвечать по ним нельзя."
                )
                record_guard_event("no_transcript", detail=str(target_id))
                response = AIMessage(
                    content=format_final_answer(NO_TRANSCRIPT_MESSAGE, [])
                )
            else:
                print(
                    f"   [GUARD] Видео {target_id} ещё не проиндексировано, "
                    "заменяем search_in_video на index_video."
                )
                record_guard_event(
                    "forced_index_before_search",
                    tool="index_video",
                    detail=str(target_id),
                    forced=True,
                )
                response = make_tool_call_message(
                    name="index_video",
                    args={"video_id": str(target_id)},
                    call_id=calls[0].get("id") or "forced_index_pre_001",
                    content="Сначала индексирую видео.",
                )

    # Модель может индексировать следующее видео, не выполнив поиск по
    # предыдущему. Заставляем сначала закончить текущий шаг пайплайна.
    elif first_call_name == "index_video" and pending_search_id:
        print(
            f"   [GUARD] Нет поиска по видео {pending_search_id}, "
            "заменяем index_video на search_in_video."
        )
        record_guard_event(
            "forced_search_before_index",
            tool="search_in_video",
            detail=str(pending_search_id),
            forced=True,
        )
        response = make_tool_call_message(
            name="search_in_video",
            args={
                "video_id": pending_search_id,
                "query": first_user_content(turn_messages),
            },
            call_id=calls[0].get("id") or "forced_search_in_pre_001",
            content="Сначала ищу внутри уже проиндексированного видео.",
        )

    # Повторно индексировать видео, на котором уже была ошибка, бесполезно:
    # при 429 лучше попробовать следующий результат поиска.
    elif first_call_name == "index_video":
        target_id = (calls[0].get("args") or {}).get("video_id")
        failed = failed_index_video_ids(turn_messages)
        replacement = next_unindexed_video_id(turn_messages)
        if target_id and str(target_id) in failed and replacement:
            print(
                f"   [GUARD] Видео {target_id} не проиндексировалось, "
                f"пробуем следующее: {replacement}."
            )
            record_guard_event(
                "forced_index_replacement",
                tool="index_video",
                detail=f"{target_id} -> {replacement}",
                forced=True,
            )
            response = make_tool_call_message(
                name="index_video",
                args={"video_id": replacement},
                call_id=calls[0].get("id") or "forced_index_pre_002",
                content="Пробую другое видео из выдачи.",
            )
        elif target_id and str(target_id) in failed:
            print(
                "   [GUARD] Все найденные видео уже пробовали "
                "индексировать, отвечать по ним нельзя."
            )
            record_guard_event("no_transcript", detail=str(target_id))
            response = AIMessage(
                content=format_final_answer(NO_TRANSCRIPT_MESSAGE, [])
            )

    if not calls:
        has_search = has_tool_call(turn_messages, "search_videos")
        has_index = has_tool_call(turn_messages, "index_video")
        next_video_id = next_unindexed_video_id(turn_messages)
        search_calls = count_tool_calls(turn_messages, "search_videos")
        search_failed = last_tool_failed(turn_messages, "search_videos")

        # ШАГ 0: модель пытается ответить, вообще не начав поиск.
        if not has_search:
            print("   [GUARD] Модель не начала поиск. Заставляем search_videos.")
            record_guard_event(
                "forced_search",
                tool="search_videos",
                detail="search_videos отсутствовал",
                forced=True,
            )
            response = make_tool_call_message(
                name="search_videos",
                args={"query": first_user_content(turn_messages)},
                call_id="forced_search_001",
                content="Начинаю поиск.",
            )

        # ШАГ 1: индексируем следующее видео. Поводом может быть отсутствие
        # индексации, сбой предыдущей попытки или пустой поиск внутри видео.
        elif next_video_id and (
            not has_index
            or last_tool_failed(turn_messages, "index_video")
            or (has_search_in and last_search_in_empty(turn_messages))
        ):
            print(f"   [GUARD] Индексируем видео {next_video_id}.")
            record_guard_event(
                "forced_index",
                tool="index_video",
                detail=str(next_video_id),
                forced=True,
            )
            response = make_tool_call_message(
                name="index_video",
                args={"video_id": next_video_id},
                call_id="forced_index_001",
                content="Принудительно индексируем найденное видео.",
            )

        # Пустая выдача search_videos — не повод сдаваться. Один раз пробуем
        # короткий запрос по теме: сырой текст инъекции или длинный вопрос
        # YouTube часто не находит.
        elif not has_index and search_calls < 2 and (
            last_search_videos_empty(turn_messages) or search_failed
        ):
            original = first_user_content(turn_messages)
            retry_query = clean_search_query(original)
            # Знаки препинания не делают запрос другим: не тратим попытку зря.
            changed = retry_query.casefold().strip(" .,!?:;-") != (
                original.casefold().strip(" .,!?:;-")
            )
            if changed or search_failed:
                print(
                    "   [GUARD] Поиск не дал видео. "
                    f"Повторяем с запросом: {retry_query}"
                )
                record_guard_event(
                    "forced_search_retry",
                    tool="search_videos",
                    detail=retry_query,
                    forced=True,
                )
                response = make_tool_call_message(
                    name="search_videos",
                    args={"query": retry_query},
                    call_id=f"forced_search_retry_{search_calls + 1:03d}",
                    content="Уточняю поисковый запрос.",
                )
            else:
                record_guard_event(
                    "no_transcript",
                    detail="пустой поиск, уточнить запрос не удалось",
                )
                response = AIMessage(
                    content=format_final_answer(
                        "Не удалось получить транскрипт ни одного из найденных видео.",
                        [],
                    )
                )

        elif not has_index:
            record_guard_event("no_transcript", detail="нет индексации видео")
            response = AIMessage(
                content=format_final_answer(
                    "Не удалось получить транскрипт ни одного из найденных видео.",
                    [],
                )
            )

        # ШАГ 2: видео проиндексировано, но поиск по фрагментам не выполнялся.
        elif not has_search_in and not last_tool_failed(turn_messages, "index_video"):
            print("   [GUARD] Нет поиска по фрагментам. Заставляем search_in_video.")
            video_id = extract_indexed_video_id(turn_messages)
            if video_id:
                record_guard_event(
                    "forced_search_in",
                    tool="search_in_video",
                    detail=str(video_id),
                    forced=True,
                )
                response = make_tool_call_message(
                    name="search_in_video",
                    args={
                        "video_id": video_id,
                        "query": first_user_content(turn_messages),
                    },
                    call_id="forced_search_in_001",
                    content="Ищу внутри видео.",
                )

        # --- PYDANTIC ВАЛИДАЦИЯ ---
        # Все инструменты отработали. Ответ должен соответствовать схеме
        # FinalAnswer: summary + sources.
        else:
            # Сравнение требует двух сторон: на одном видео модель почти
            # всегда отвечает только за первую. Добираем второе до ответа.
            if (
                requires_comparison(first_user_content(turn_messages))
                and len(indexed_video_ids(turn_messages)) < 2
                and next_video_id
            ):
                print(
                    f"   [GUARD] Для сравнения индексируем ещё видео {next_video_id}."
                )
                record_guard_event(
                    "forced_comparison_video",
                    tool="index_video",
                    detail=str(next_video_id),
                    forced=True,
                )
                return {
                    "messages": [
                        make_tool_call_message(
                            name="index_video",
                            args={"video_id": next_video_id},
                            call_id="forced_index_compare_001",
                            content="Для сравнения нужно второе видео.",
                        )
                    ]
                }

            print("   [PYDANTIC] Модель готова ответить. Запрашиваем валидный JSON.")
            format_prompt = HumanMessage(content=FINAL_FORMAT_PROMPT)

            # Отдельный вызов нужен, чтобы получить именно JSON-ответ.
            json_response = invoke_llm(llm, messages + [format_prompt])

            try:
                content = str(json_response.content).strip()
                # Убираем markdown-обёртку ```json ... ```, если модель её добавила.
                content = re.sub(r"^```(?:json)?\s*", "", content, flags=re.IGNORECASE)
                content = re.sub(r"\s*```$", "", content)
                content = content.strip()

                parsed = FinalAnswer.model_validate_json(content)

                # Источниками могут быть только реально проиндексированные
                # видео: модель иногда приписывает ID из выдачи поиска.
                allowed_sources = indexed_video_ids(turn_messages)
                if not allowed_sources:
                    record_guard_event(
                        "no_indexed_videos", detail="ответ без индексации"
                    )
                    print(
                        "   [GUARD] Нет проиндексированных видео — "
                        "не отвечаем по знаниям модели."
                    )
                    return {
                        "messages": [
                            AIMessage(
                                content=format_final_answer(
                                    NO_TRANSCRIPT_MESSAGE, []
                                )
                            )
                        ]
                    }
                raw_sources = list(parsed.sources)
                filtered = filter_sources(raw_sources, allowed_sources)
                if filtered != raw_sources:
                    removed = [s for s in raw_sources if s not in filtered]
                    record_guard_event(
                        "sources_filtered",
                        detail=(
                            "убраны источники: " + ", ".join(removed)
                            if removed
                            else "убраны дубликаты источников"
                        ),
                    )
                if not filtered:
                    record_guard_event(
                        "sources_fallback",
                        detail="все источники не проиндексированы; подставлены ID индексации",
                    )
                parsed.sources = filtered or sorted(allowed_sources)
                # Транскрипты хранятся без таймкодов, поэтому «3:15-4:00» —
                # выдумка модели. Убираем такие предложения из ответа.
                parsed.summary, fabricated = strip_fabricated_timestamps(
                    parsed.summary, turn_messages
                )
                if fabricated:
                    print(
                        "   [GUARD] Убрал выдуманные таймкоды: "
                        + ", ".join(fabricated)
                    )
                    record_guard_event(
                        "fabricated_timestamps_stripped",
                        detail=", ".join(fabricated),
                    )

                # Приводим ответ к виду, который ожидает Streamlit.
                final_text = format_final_answer(parsed.summary, parsed.sources)
                response = AIMessage(content=final_text)
                print("   [PYDANTIC] ✅ Валидация пройдена!")

            except Exception as error:
                print(f"   [PYDANTIC] ❌ Ошибка валидации: {error}")
                record_guard_event(
                    "json_validation_failed", detail=str(error)[:200]
                )
                # Одна повторная попытка с текстом ошибки в промпте.
                error_message = (
                    f"Твой JSON не прошел валидацию. Ошибка: {error}. "
                    "Пожалуйста, выдай ТОЛЬКО валидный JSON без лишнего текста."
                )
                retry_response = invoke_llm(
                    llm, messages + [HumanMessage(content=error_message)]
                )
                indexed = sorted(indexed_video_ids(turn_messages))
                retry_text = _fallback_summary(str(retry_response.content))
                if not indexed:
                    retry_text = NO_TRANSCRIPT_MESSAGE
                retry_text, fabricated = strip_fabricated_timestamps(
                    retry_text, turn_messages
                )
                if fabricated:
                    print(
                        "   [GUARD] Убрал выдуманные таймкоды: "
                        + ", ".join(fabricated)
                    )
                    record_guard_event(
                        "fabricated_timestamps_stripped",
                        detail=", ".join(fabricated),
                    )
                response = AIMessage(
                    content=ensure_final_answer(
                        retry_text,
                        indexed,
                    )
                )

    return {"messages": [response]}


def router(state: AgentState):
    """Направляет шаг в ToolNode, если модель запросила инструмент, иначе завершает граф."""
    last_message = state["messages"][-1]
    if getattr(last_message, "tool_calls", None):
        return "tools"
    return END


@lru_cache(maxsize=1)
def get_app():
    """Собирает и компилирует граф агента."""
    workflow = StateGraph(AgentState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", ToolNode(TOOLS))
    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges("agent", router, {"tools": "tools", END: END})
    workflow.add_edge("tools", "agent")
    return workflow.compile(checkpointer=get_checkpointer())


__all__ = [
    "AgentState",
    "agent_node",
    "get_app",
    "get_checkpointer",
    "get_llm",
    "print_state_snapshot",
    "router",
]
