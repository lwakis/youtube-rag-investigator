"""Рантайм-граф LangGraph: маршрутизация между LLM и RAG-инструментами.

Граф детерминированно проводит модель через пайплайн
`search_videos → index_video → search_in_video → финальный ответ`
и страхует слабые модели от преждевременных ответов.
"""

import re
import sqlite3
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.sqlite import SqliteSaver

from common import TOOLS, make_llm
from schemas import FinalAnswer
from governance import GovernancePolicy, check_budget


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

llm = make_llm(temperature=0).bind_tools(TOOLS)

SYSTEM_PROMPT = """Ты — профессиональный YouTube-исследователь.
Пайплайн:
1. search_videos (найди видео на английском).
2. index_video (загрузи текст).
3. search_in_video (найди фрагменты).
4. Ответ на русском.
НИКОГДА не сдавайся, пока не попробуешь проиндексировать хотя бы одно видео!
"""

# Лимиты вызовов инструментов; при необходимости выносятся в конфиг.
POLICY = GovernancePolicy()

def agent_node(state: AgentState):
    # Системный промпт добавляется заново на каждом шаге, поэтому старые
    # системные сообщения из истории отфильтровываются.
    sys_msg = SystemMessage(content=SYSTEM_PROMPT)
    history = [m for m in state["messages"] if not isinstance(m, SystemMessage)]

    # CONTEXT ENGINEERING: ограничиваем историю, чтобы не переполнять контекст.
    MAX_HISTORY = 12
    if len(history) > MAX_HISTORY:
        print(f"   [CONTEXT] Обрезаем историю с {len(history)} до {MAX_HISTORY} сообщений.")
        history = history[-MAX_HISTORY:]

    messages = [sys_msg] + history

    # --- ПРОВЕРКА БЮДЖЕТА (Governance) ---
    can_call, reason = check_budget(state["messages"], POLICY)

    if not can_call:
        print(f"   [GOVERNANCE] 🛑 Блокировка: {reason}")
        # Бюджет исчерпан — просим финальный ответ по уже собранным данным.
        final_prompt = HumanMessage(content=f"СИСТЕМНОЕ ПРЕДУПРЕЖДЕНИЕ: {reason} Пожалуйста, выдай финальный ответ прямо сейчас, используя ту информацию, которую ты уже нашел. Не вызывай инструменты.")
        response = llm.invoke(messages + [final_prompt])

        # Если модель всё равно просит инструмент, отсекаем вызов.
        if getattr(response, "tool_calls", None):
             response = AIMessage(content="Я исчерпал лимит вызовов инструментов. Вот финальный ответ на основе уже собранной информации.")
        return {"messages": [response]}

    response = llm.invoke(messages)
    calls = getattr(response, "tool_calls", None) or []

    if not calls:
        has_search = any(getattr(m, "name", None) == "search_videos" for m in state["messages"])
        has_index = any(getattr(m, "name", None) == "index_video" for m in state["messages"])

        # --- GUARD: страховка для первого шага ---
        # Если модель нашла видео, но пытается ответить без индексации,
        # принудительно индексируем первый найденный ролик.
        if has_search and not has_index:
            print("   [GUARD] Модель пытается сдаться до индексации. Берем первое видео.")
            search_msg = next((m for m in reversed(state["messages"]) if getattr(m, "name", None) == "search_videos"), None)
            if search_msg:
                all_ids = re.findall(r"ID:\s*([a-zA-Z0-9_-]{11})", str(search_msg.content))
                if all_ids:
                    fake_call = {
                        "name": "index_video",
                        "args": {"video_id": all_ids[0]},
                        "id": "forced_index_001"
                    }
                    response = AIMessage(content="Принудительно индексируем найденное видео.", tool_calls=[fake_call])

        # --- PYDANTIC ВАЛИДАЦИЯ ---
        # После индексации ответ должен соответствовать схеме FinalAnswer:
        # summary + sources. Это упрощает парсинг и проверку результата.
        elif has_index:
            print("   [PYDANTIC] Модель готова ответить. Запрашиваем валидный JSON.")

            format_prompt = HumanMessage(content="""Пожалуйста, выдай свой финальный ответ СТРОГО в формате JSON:
{
  "summary": "твой подробный ответ на русском (минимум 50 символов)",
  "sources": ["ID видео, которые ты использовал"]
}
Никакого другого текста, только валидный JSON.""")

            # Отдельный вызов нужен, чтобы получить именно JSON-ответ.
            json_response = llm.invoke(messages + [format_prompt])

            try:
                content = str(json_response.content).strip()
                # Убираем markdown-обёртку ```json ... ```, если модель её добавила.
                content = re.sub(r'^```(?:json)?\s*', '', content, flags=re.IGNORECASE)
                content = re.sub(r'\s*```$', '', content)
                content = content.strip()

                parsed = FinalAnswer.model_validate_json(content)

                # Приводим ответ к виду, который ожидает Streamlit.
                final_text = f"**Конспект:**\n{parsed.summary}\n\n**Источники:** {', '.join(parsed.sources)}"
                response = AIMessage(content=final_text)
                print("   [PYDANTIC] ✅ Валидация пройдена!")

            except Exception as e:
                print(f"   [PYDANTIC] ❌ Ошибка валидации: {e}")
                # Одна повторная попытка с текстом ошибки в промпте.
                error_msg = f"Твой JSON не прошел валидацию. Ошибка: {e}. Пожалуйста, выдай ТОЛЬКО валидный JSON без лишнего текста."
                retry_response = llm.invoke(messages + [HumanMessage(content=error_msg)])
                response = AIMessage(content=retry_response.content)

    return {"messages": [response]}

def router(state: AgentState):
    """Направляет шаг в ToolNode, если модель запросила инструмент, иначе завершает граф."""
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "tools"
    return END


workflow = StateGraph(AgentState)
workflow.add_node("agent", agent_node)
workflow.add_node("tools", ToolNode(TOOLS))
workflow.add_edge(START, "agent")
workflow.add_conditional_edges("agent", router, {"tools": "tools", END: END})
workflow.add_edge("tools", "agent")

# SQLite-чекпоинтер хранит историю диалога между запусками процесса.
conn = sqlite3.connect("agent_memory.db", check_same_thread=False)
memory = SqliteSaver(conn)

app = workflow.compile(checkpointer=memory)
