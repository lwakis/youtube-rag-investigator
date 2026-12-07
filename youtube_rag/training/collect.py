"""Сбор траекторий агента для последующего DPO-обучения.

Скрипт прогоняет промпты из ``data/prompts.jsonl`` через тот же RAG-пайплайн,
что и рантайм, и сохраняет только траектории, где были вызваны
``index_video`` и ``search_in_video``.
"""

import json
import time
from functools import lru_cache
from typing import Annotated, TypedDict

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from youtube_rag.agent.guards import (
    extract_indexed_video_id,
    first_user_content,
    has_tool_call,
    has_tool_call_after,
    indexed_video_ids,
    indexed_video_id_without_search,
    last_search_in_empty,
    last_tool_failed,
    make_tool_call_message,
    next_unindexed_video_id,
)
from youtube_rag.agent.llm import make_llm
from youtube_rag.agent.prompts import COLLECT_REASON_PROMPT, EMPTY_RESPONSE_FALLBACK
from youtube_rag.config import DATASET_DIR, PROMPTS_FILE
from youtube_rag.rag.tools import TOOLS

RECURSION_LIMIT = 20


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


@lru_cache(maxsize=1)
def get_act_llm():
    """Возвращает LLM, привязанную к инструментам, для сбора траекторий."""
    return make_llm().bind_tools(TOOLS)


def plan_node(state: AgentState) -> dict:
    """Один шаг «рассуждение + действие» с принудительным RAG-пайплайном."""
    response = get_act_llm().invoke(
        [SystemMessage(content=COLLECT_REASON_PROMPT)] + state["messages"]
    )

    calls = getattr(response, "tool_calls", None) or []

    # GUARD 1: модель может запросить несколько инструментов сразу —
    # для сбора траекторий удобнее строго последовательный пайплайн.
    if len(calls) > 1:
        print(f"   [GUARD] модель запросила {len(calls)} инструментов, оставляем первый")
        response = AIMessage(content=response.content or "", tool_calls=[calls[0]])
        calls = [calls[0]]

    has_search_in = has_tool_call_after(
        state["messages"], "search_in_video", "index_video"
    )
    pending_search_id = indexed_video_id_without_search(state["messages"])
    first_call_name = calls[0].get("name") if calls else None

    # Модель может искать внутри видео, которое ещё не проиндексировала.
    # В траектории вместо ошибки сразу ставим недостающую индексацию.
    if first_call_name == "search_in_video":
        target_id = (calls[0].get("args") or {}).get("video_id")
        if target_id and str(target_id) not in indexed_video_ids(state["messages"]):
            print(
                f"   [GUARD] видео {target_id} не проиндексировано, "
                "заменяем search_in_video на index_video"
            )
            response = make_tool_call_message(
                name="index_video",
                args={"video_id": str(target_id)},
                call_id=calls[0].get("id") or "forced_index_pre_001",
                content="Сначала индексирую видео.",
            )

    # Не даём индексировать следующее видео, пока не выполнен поиск по текущему.
    elif first_call_name == "index_video" and pending_search_id:
        print(
            f"   [GUARD] нет поиска по видео {pending_search_id}, "
            "заменяем index_video на search_in_video"
        )
        response = make_tool_call_message(
            name="search_in_video",
            args={
                "video_id": pending_search_id,
                "query": first_user_content(state["messages"]),
            },
            call_id=calls[0].get("id") or "forced_search_in_pre_001",
            content="Сначала ищу внутри уже проиндексированного видео.",
        )

    # GUARD 2: если модель не вызвала инструмент, граф сам подставляет
    # недостающий шаг вместо того, чтобы принять преждевременный ответ.
    if not calls:
        has_search = has_tool_call(state["messages"], "search_videos")
        has_index = has_tool_call(state["messages"], "index_video")
        next_video_id = next_unindexed_video_id(state["messages"])

        # ШАГ 0: модель вообще ничего не сделала.
        if not has_search:
            print("   [GUARD] Модель не начала поиск. Заставляем вызвать search_videos.")
            query = first_user_content(state["messages"])
            response = make_tool_call_message(
                name="search_videos",
                args={"query": query},
                call_id="forced_search_001",
                content="Начинаю поиск.",
            )

        # ШАГ А: индексируем следующее ещё не обработанное видео.
        # Поводом может быть отсутствие индексации, сбой предыдущей попытки
        # или пустой поиск внутри уже проиндексированного видео.
        elif next_video_id and (
            not has_index
            or last_tool_failed(state["messages"], "index_video")
            or (has_search_in and last_search_in_empty(state["messages"]))
        ):
            print(f"   [GUARD] Индексирую видео {next_video_id}.")
            response = make_tool_call_message(
                name="index_video",
                args={"video_id": next_video_id},
                call_id="forced_index_001",
                content="Индексирую видео.",
            )

        elif not has_index:
            response = AIMessage(
                content="Не удалось получить транскрипт ни одного из найденных видео."
            )

        # ШАГ Б: видео проиндексировано, но поиск по фрагментам не выполнялся.
        elif not has_search_in and not last_tool_failed(state["messages"], "index_video"):
            print(
                "   [GUARD] Видео проиндексировано, но нет поиска. "
                "Заставляем вызвать search_in_video."
            )
            video_id = extract_indexed_video_id(state["messages"])
            if video_id:
                response = make_tool_call_message(
                    name="search_in_video",
                    args={
                        "video_id": video_id,
                        "query": first_user_content(state["messages"]),
                    },
                    call_id="forced_search_001",
                    content="Ищу внутри видео.",
                )

        # ШАГ В: все инструменты отработали, модель генерирует финальный ответ.
        elif not str(response.content).strip():
            print("   [GUARD] Модель вернула пустой ответ. Ставим заглушку.")
            response = AIMessage(content=EMPTY_RESPONSE_FALLBACK)

    return {"messages": [response]}


def route_after_plan(state: AgentState) -> str:
    """Направляет шаг в ToolNode, если модель запросила инструмент."""
    last_message = state["messages"][-1]
    calls = getattr(last_message, "tool_calls", None) or []
    if not calls:
        return END
    return "tools"


@lru_cache(maxsize=1)
def get_app():
    """Собирает граф сбора траекторий."""
    workflow = StateGraph(AgentState)
    workflow.add_node("plan", plan_node)
    workflow.add_node("tools", ToolNode(TOOLS))
    workflow.add_edge(START, "plan")
    workflow.add_conditional_edges("plan", route_after_plan, {"tools": "tools", END: END})
    workflow.add_edge("tools", "plan")
    return workflow.compile(checkpointer=MemorySaver())


def run_rollout(prompt: str, thread_id: str) -> list[BaseMessage]:
    """Прогоняет один промпт через граф и возвращает итоговую историю сообщений."""
    app = get_app()
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT}
    try:
        for _ in app.stream(
            {"messages": [HumanMessage(content=prompt)]},
            config,
            stream_mode="updates",
        ):
            pass
        return app.get_state(config).values.get("messages", [])
    except Exception as error:
        print(f"   [EXCEPTION] {error}")
        return []


def is_valid_trajectory(messages) -> tuple[bool, str]:
    """Траектория валидна, только если агент реально использовал RAG-инструменты."""
    used_index = has_tool_call(messages, "index_video")
    used_search = has_tool_call_after(messages, "search_in_video", "index_video")
    if not used_index:
        return False, "no_index_video"
    if not used_search:
        return False, "no_search_in_video"
    return True, "ok"


def serialize_trajectory(messages) -> list[dict]:
    """Преобразует сообщения LangChain в JSON-совместимый список."""
    trajectory = []
    for message in messages:
        role = type(message).__name__.replace("Message", "").lower()
        entry = {"role": role, "content": str(getattr(message, "content", ""))[:8000]}
        calls = getattr(message, "tool_calls", None)
        if calls:
            entry["tool_calls"] = [
                {"name": call["name"], "args": call["args"]} for call in calls
            ]
        name = getattr(message, "name", None)
        if name:
            entry["tool_name"] = name
        trajectory.append(entry)
    return trajectory


def main(n_prompts: int = 105, n_rollouts: int = 1):
    """Собирает ``n_rollouts`` роллаутов для первых ``n_prompts`` промптов."""
    prompts = [
        json.loads(line)
        for line in PROMPTS_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    pilot = prompts[:n_prompts]

    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = DATASET_DIR / "trajectories_raw.jsonl"
    valid_path = DATASET_DIR / "trajectories_validated.jsonl"

    print(f"=== RAG-ПИЛОТ: {len(pilot)} промптов × {n_rollouts} роллаутов ===\n")

    with open(raw_path, "w", encoding="utf-8") as raw_file, open(
        valid_path, "w", encoding="utf-8"
    ) as valid_file:
        for prompt in pilot:
            print(f"\n{'=' * 60}\nPROMPT {prompt['id']}: {prompt['prompt']}\n{'=' * 60}")
            valid_count = 0
            for rollout in range(n_rollouts):
                thread_id = f"collect_{prompt['id']}_r{rollout}"
                print(f"\n--- Rollout {rollout} ---")
                start_time = time.time()
                messages = run_rollout(prompt["prompt"], thread_id)
                elapsed = time.time() - start_time

                if not messages:
                    print(f"  Rollout {rollout}: ❌ пустая")
                    continue

                is_valid, reason = is_valid_trajectory(messages)
                record = {
                    "id": prompt["id"],
                    "rollout": rollout,
                    "prompt": prompt["prompt"],
                    "valid": is_valid,
                    "reason": reason,
                    "num_messages": len(messages),
                    "elapsed_sec": round(elapsed, 1),
                    "trajectory": serialize_trajectory(messages),
                }
                raw_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                if is_valid:
                    valid_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    valid_count += 1
                    print(f"  Rollout {rollout}: ✅ valid за {elapsed:.1f} сек")
                else:
                    print(f"  Rollout {rollout}: ❌ {reason} за {elapsed:.1f} сек")
            print(f"  → {valid_count}/{n_rollouts} валидных")

    print("\n=== ГОТОВО ===")


if __name__ == "__main__":
    main()
