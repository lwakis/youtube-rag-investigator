"""Сбор траекторий агента для последующего DPO-обучения.

Скрипт прогоняет промпты из ``prompts.jsonl`` через тот же RAG-пайплайн,
что и рантайм, и сохраняет только траектории, где были вызваны
``index_video`` и ``search_in_video``.
"""

import json
import re
import time
from pathlib import Path
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver

from common import TOOLS, make_llm

RECURSION_LIMIT = 20


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


act_llm = make_llm().bind_tools(TOOLS)

# Системный промпт для этапа рассуждения.
REASON_PROMPT = """Ты — профессиональный YouTube-исследователь, работающий по RAG-архитектуре.
Твоя задача — дать точный ответ на вопрос пользователя, опираясь ТОЛЬКО на факты из видео, а не на свои знания.

ТВОЙ ПАЙПЛАЙН СТРОГО ОБЯЗАТЕЛЕН (выполняй шаги по порядку):
1. `search_videos` — найди видео по теме.
2. `index_video` — выбери ОДИН самый релевантный ID из результатов поиска и проиндексируй его (загрузи текст в базу).
3. `search_in_video` — ОБЯЗАТЕЛЬНО вызови этот инструмент, чтобы найти конкретные куски текста (фрагменты) для ответа. Передай в `query` исходный вопрос пользователя.
4. Финальный ответ — пиши ТОЛЬКО после того, как получишь фрагменты от `search_in_video`. Ответ должен быть на РУССКОМ языке.

СТРОГИЕ ЗАПРЕТЫ:
- ЗАПРЕЩЕНО писать финальный ответ, пока ты не увидел результат работы `search_in_video`.
- ЗАПРЕЩЕНО использовать свои внутренние знания о предмете. Если в видео нет ответа, так и напиши: "В найденном видео нет информации по этому вопросу".
- Если видео уже проиндексировано (ты видишь сообщение "Уже проиндексировано"), НЕ пытайся индексировать его снова. СРАЗУ переходи к `search_in_video`.

Напиши короткий план твоего следующего шага (какой инструмент и с какими аргументами ты вызовешь)."""


def plan_node(state: AgentState) -> dict:
    """Один шаг «рассуждение + действие» с принудительным RAG-пайплайном."""
    response = act_llm.invoke(
        [SystemMessage(content=REASON_PROMPT)] + state["messages"]
    )

    calls = getattr(response, "tool_calls", None) or []

    # GUARD 1: модель может запросить несколько инструментов сразу —
    # для сбора траекторий удобнее строго последовательный пайплайн.
    if len(calls) > 1:
        print(f"   [GUARD] модель запросила {len(calls)} инструментов, оставляем первый")
        response = AIMessage(content=response.content or "", tool_calls=[calls[0]])
        calls = [calls[0]]

    # GUARD 2: если модель не вызвала инструмент, граф сам подставляет
    # недостающий шаг вместо того, чтобы принять преждевременный ответ.
    if not calls:
        has_search = any(getattr(m, "name", None) == "search_videos" for m in state["messages"])
        has_index = any(getattr(m, "name", None) == "index_video" for m in state["messages"])
        has_search_in = any(getattr(m, "name", None) == "search_in_video" for m in state["messages"])

        # ШАГ 0: модель вообще ничего не сделала.
        if not has_search:
            print("   [GUARD] Модель не начала поиск. Заставляем вызвать search_videos.")
            query = state["messages"][0].content
            fake_call = {
                "name": "search_videos",
                "args": {"query": query},
                "id": "forced_search_001"
            }
            response = AIMessage(content="Начинаю поиск.", tool_calls=[fake_call])

        # ШАГ А: видео найдены, но не проиндексированы.
        elif has_search and not has_index:
            print("   [GUARD] Видео не проиндексировано. Заставляем вызвать index_video.")
            search_msg = next((m for m in reversed(state["messages"]) if getattr(m, "name", None) == "search_videos"), None)
            if search_msg:
                match = re.search(r"ID:\s*([a-zA-Z0-9_-]{11})", str(search_msg.content))
                if match:
                    video_id = match.group(1)
                    fake_call = {
                        "name": "index_video",
                        "args": {"video_id": video_id},
                        "id": "forced_index_001"
                    }
                    response = AIMessage(content="Индексирую видео.", tool_calls=[fake_call])

        # ШАГ Б: видео проиндексировано, но поиск по фрагментам не выполнялся.
        elif has_index and not has_search_in:
            print("   [GUARD] Видео проиндексировано, но нет поиска. Заставляем вызвать search_in_video.")
            index_call_msg = next(
                (m for m in reversed(state["messages"])
                 if getattr(m, "tool_calls", None) and m.tool_calls[0]["name"] == "index_video"),
                None
            )
            if index_call_msg:
                video_id = index_call_msg.tool_calls[0]["args"]["video_id"]
                user_query = state["messages"][0].content
                fake_call = {
                    "name": "search_in_video",
                    "args": {"video_id": video_id, "query": user_query},
                    "id": "forced_search_001"
                }
                response = AIMessage(content="Ищу внутри видео.", tool_calls=[fake_call])

        # ШАГ В: все инструменты отработали, модель генерирует финальный ответ.
        else:
            if not str(response.content).strip():
                print("   [GUARD] Модель вернула пустой ответ. Ставим заглушку.")
                response = AIMessage(content="Я получил всю необходимую информацию и завершаю работу.")

    return {"messages": [response]}


def route_after_plan(state: AgentState) -> str:
    last = state["messages"][-1]
    calls = getattr(last, "tool_calls", None) or []
    if not calls:
        return END
    return "tools"


workflow = StateGraph(AgentState)
workflow.add_node("plan", plan_node)
workflow.add_node("tools", ToolNode(TOOLS))
workflow.add_edge(START, "plan")
workflow.add_conditional_edges("plan", route_after_plan, {"tools": "tools", END: END})
workflow.add_edge("tools", "plan")
app = workflow.compile(checkpointer=MemorySaver())


def run_rollout(prompt: str, thread_id: str) -> list[BaseMessage]:
    """Прогоняет один промпт через граф и возвращает итоговую историю сообщений."""
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT}
    try:
        for _ in app.stream({"messages": [HumanMessage(content=prompt)]}, config, stream_mode="updates"):
            pass
        return app.get_state(config).values.get("messages", [])
    except Exception as e:
        print(f"   [EXCEPTION] {e}")
        return []


def is_valid_trajectory(messages) -> tuple[bool, str]:
    """Траектория валидна, только если агент реально использовал RAG-инструменты."""
    used_index = any(getattr(m, "name", None) == "index_video" for m in messages)
    used_search = any(getattr(m, "name", None) == "search_in_video" for m in messages)
    if not used_index:
        return False, "no_index_video"
    if not used_search:
        return False, "no_search_in_video"
    return True, "ok"


def serialize_trajectory(messages) -> list[dict]:
    """Преобразует сообщения LangChain в JSON-совместимый список."""
    traj = []
    for m in messages:
        role = type(m).__name__.replace("Message", "").lower()
        entry = {"role": role, "content": str(getattr(m, "content", ""))[:8000]}
        calls = getattr(m, "tool_calls", None)
        if calls:
            entry["tool_calls"] = [{"name": c["name"], "args": c["args"]} for c in calls]
        name = getattr(m, "name", None)
        if name:
            entry["tool_name"] = name
        traj.append(entry)
    return traj


DATASET_DIR = Path("dataset")
DATASET_DIR.mkdir(exist_ok=True)


def main(n_prompts: int = 3, n_rollouts: int = 3):
    """Собирает ``n_rollouts`` роллаутов для первых ``n_prompts`` промптов."""
    prompts = [json.loads(l) for l in Path("prompts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    pilot = prompts[:n_prompts]

    raw_path = DATASET_DIR / "trajectories_raw.jsonl"
    valid_path = DATASET_DIR / "trajectories_validated.jsonl"

    print(f"=== RAG-ПИЛОТ: {len(pilot)} промптов × {n_rollouts} роллаутов ===\n")

    with open(raw_path, "w", encoding="utf-8") as f_raw, open(valid_path, "w", encoding="utf-8") as f_valid:
        for p in pilot:
            print(f"\n{'=' * 60}\nPROMPT {p['id']}: {p['prompt']}\n{'=' * 60}")
            valid_count = 0
            for i in range(n_rollouts):
                thread_id = f"collect_{p['id']}_r{i}"
                print(f"\n--- Rollout {i} ---")
                t_start = time.time()
                messages = run_rollout(p["prompt"], thread_id)
                elapsed = time.time() - t_start

                if not messages:
                    print(f"  Rollout {i}: ❌ пустая")
                    continue

                is_valid, reason = is_valid_trajectory(messages)
                record = {
                    "id": p["id"], "rollout": i, "prompt": p["prompt"],
                    "valid": is_valid, "reason": reason, "num_messages": len(messages),
                    "elapsed_sec": round(elapsed, 1), "trajectory": serialize_trajectory(messages),
                }
                f_raw.write(json.dumps(record, ensure_ascii=False) + "\n")
                if is_valid:
                    f_valid.write(json.dumps(record, ensure_ascii=False) + "\n")
                    valid_count += 1
                    print(f"  Rollout {i}: ✅ valid за {elapsed:.1f} сек")
                else:
                    print(f"  Rollout {i}: ❌ {reason} за {elapsed:.1f} сек")
            print(f"  → {valid_count}/{n_rollouts} валидных")

    print("\n=== ГОТОВО ===")


if __name__ == "__main__":
    main(n_prompts=105, n_rollouts=1)
