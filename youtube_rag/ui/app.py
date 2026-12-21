"""Streamlit-интерфейс чата с RAG-агентом."""

import time
import uuid
from datetime import datetime

import streamlit as st
from langchain_core.messages import HumanMessage

from youtube_rag.agent.dialogs import (
    extract_dialog_messages,
    list_dialogs,
    load_dialog_messages,
)
from youtube_rag.agent.graph import get_app, get_checkpointer
from youtube_rag.agent.usage import collect_usage
from youtube_rag.memory.profile import forget, list_memories, remember


def _query_thread_id() -> str | None:
    value = st.query_params.get("thread")
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    return str(value) if value else None


def _select_thread(thread_id: str) -> None:
    st.session_state.thread_id = thread_id
    st.query_params["thread"] = thread_id


def _format_timestamp(value: str) -> str:
    try:
        moment = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return value[:16].replace("T", " ")
    if moment.tzinfo is not None:
        moment = moment.astimezone()
    return moment.strftime("%d.%m.%Y %H:%M")


def _render_sidebar() -> None:
    with st.sidebar:
        st.subheader("🗂 Диалоги")
        if st.button("➕ Новый диалог", use_container_width=True):
            _select_thread(str(uuid.uuid4()))
            st.rerun()

        dialogs = list_dialogs(get_checkpointer())
        if not dialogs:
            st.caption("История пока пуста.")
        for dialog in dialogs:
            active = dialog.thread_id == st.session_state.thread_id
            label = f"{'▸ ' if active else ''}{dialog.title}"
            if st.button(
                label,
                key=f"dialog_{dialog.thread_id}",
                use_container_width=True,
            ):
                _select_thread(dialog.thread_id)
                st.rerun()
            if dialog.updated_at:
                st.caption(_format_timestamp(dialog.updated_at))

        st.divider()
        with st.expander("🧠 Память о пользователе", expanded=False):
            st.caption(
                "Только явные факты и предпочтения. Они влияют на стиль ответа, "
                "но не отменяют правила RAG."
            )
            with st.form("remember_fact", clear_on_submit=True):
                key = st.text_input(
                    "Ключ (необязательно)",
                    placeholder="например: стиль ответа",
                )
                value = st.text_area(
                    "Факт или предпочтение",
                    placeholder="например: отвечай кратко и по пунктам",
                )
                submitted = st.form_submit_button("Запомнить")

            if submitted:
                try:
                    changed = remember(value, key=key or None)
                except ValueError as error:
                    st.error(str(error))
                else:
                    if changed:
                        st.success("Запомнил.")
                    else:
                        st.info("Такой факт уже сохранён или текст пустой.")

            facts = list_memories()
            if not facts:
                st.caption("Пока ничего не сохранено.")
            for fact in facts:
                text_column, delete_column = st.columns([5, 1])
                with text_column:
                    st.markdown(f"- {fact.value}")
                with delete_column:
                    if st.button(
                        "✕",
                        key=f"forget_{fact.id}",
                        help="Удалить факт из памяти",
                    ):
                        forget(fact.id)
                        st.rerun()


def main():
    st.set_page_config(
        page_title="YouTube Исследователь",
        page_icon="🎥",
        layout="wide",
    )
    st.title("🎥 YouTube-Исследователь (Fine-tuned Qwen3-4B)")
    st.markdown(
        "Задайте вопрос, и агент найдет видео, извлечет текст и даст ответ на его основе."
    )

    # Состояние Streamlit живёт в рамках сессии браузера; thread_id можно
    # восстановить из query-параметров после перезагрузки страницы.
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = _query_thread_id() or str(uuid.uuid4())

    _render_sidebar()

    thread_id = st.session_state.thread_id
    # config связывает граф с конкретным диалогом и ограничивает число шагов.
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 30,
    }
    graph = get_app()

    # История выбранного диалога хранится в SQLite-чекпоинтере.
    for message in extract_dialog_messages(
        load_dialog_messages(graph, thread_id)
    ):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Поле ввода.
    if prompt := st.chat_input("Например: Найди видео про Docker и сделай конспект..."):
        st.query_params["thread"] = thread_id
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            final_answer = None
            request_usage = None
            tool_calls_count = 0

            # st.status показывает шаги агента в реальном времени.
            with st.status("Агент работает...", expanded=True) as status:
                st.write("🔍 Анализирую запрос...")
                started = time.perf_counter()

                try:
                    with collect_usage() as usage:
                        for event in graph.stream(
                            {"messages": [HumanMessage(content=prompt)]},
                            config,
                            stream_mode="updates",
                        ):
                            for node_name, state_update in event.items():
                                if node_name == "agent":
                                    last_message = state_update["messages"][-1]
                                    calls = getattr(last_message, "tool_calls", None)
                                    if calls:
                                        tool_calls_count += len(calls)
                                        tool_name = calls[0]["name"]
                                        args = calls[0]["args"]
                                        st.write(
                                            f"🔧 Вызываю `{tool_name}` "
                                            f"с аргументами `{args}`"
                                        )
                                elif node_name == "tools":
                                    # Показываем начало ответа инструмента, чтобы не раздувать UI.
                                    message = state_update["messages"][0]
                                    content_preview = str(message.content)[:150].replace(
                                        "\n", " "
                                    )
                                    st.write(f"📥 Получено: *{content_preview}...*")

                    request_usage = usage.as_dict()
                    request_usage["tool_calls"] = tool_calls_count
                    request_usage["seconds"] = round(
                        time.perf_counter() - started, 1
                    )

                    # Финальное сообщение уже обработано графом (включая JSON-валидацию).
                    final_state = graph.get_state(config)
                    final_messages = (final_state.values or {}).get("messages", [])
                    final_message = final_messages[-1]
                    final_answer = final_message.content

                    # Недоступную LLM агент возвращает флагом, а не исключением.
                    is_error = bool(
                        getattr(final_message, "additional_kwargs", {}).get("error")
                    )
                    status.update(
                        label="Сервер LLM недоступен" if is_error else "Готово!",
                        state="error" if is_error else "complete",
                        expanded=is_error,
                    )
                except Exception as error:
                    # Второй слой защиты: сбой чекпоинтера, инструмента и т.п.
                    status.update(label="Ошибка", state="error", expanded=True)
                    st.error(f"Не удалось выполнить запрос: {error}")

            # При сбое, который не обработал граф, ответа нет — печатать нечего.
            if final_answer is not None:
                # Небольшой эффект печати: отдаём ответ по словам.
                def stream_text(text):
                    for word in str(text).split():
                        yield word + " "
                        time.sleep(0.02)  # пауза между словами, сек

                # write_stream собирает куски генератора в один markdown-блок.
                st.write_stream(stream_text(final_answer))

            if request_usage is not None:
                parts = [f"{request_usage['calls']} вызовов LLM"]
                if request_usage["tool_calls"]:
                    parts.append(f"{request_usage['tool_calls']} инструментов")
                if request_usage["total_tokens"]:
                    total = f"{request_usage['total_tokens']:,}".replace(",", " ")
                    parts.append(f"{total} токенов")
                parts.append(f"{request_usage['seconds']:.1f} с")
                st.caption(" · ".join(parts))


if __name__ == "__main__":
    main()
