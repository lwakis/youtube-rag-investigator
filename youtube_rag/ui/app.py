"""Streamlit-интерфейс чата с RAG-агентом."""

import time
import uuid

import streamlit as st
from langchain_core.messages import HumanMessage

from youtube_rag.agent.graph import get_app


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

    # Состояние Streamlit живёт в рамках сессии браузера.
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "thread_id" not in st.session_state:
        # Уникальный thread_id изолирует историю диалога в SQLite-чекпоинтере.
        st.session_state.thread_id = str(uuid.uuid4())

    # config связывает граф с конкретным диалогом и ограничивает число шагов.
    config = {
        "configurable": {"thread_id": st.session_state.thread_id},
        "recursion_limit": 30,
    }
    graph = get_app()

    # Отрисовка истории сообщений.
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Поле ввода.
    if prompt := st.chat_input("Например: Найди видео про Docker и сделай конспект..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            final_answer = None

            # st.status показывает шаги агента в реальном времени.
            with st.status("Агент работает...", expanded=True) as status:
                st.write("🔍 Анализирую запрос...")

                try:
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
                                    tool_name = calls[0]["name"]
                                    args = calls[0]["args"]
                                    st.write(f"🔧 Вызываю `{tool_name}` с аргументами `{args}`")
                            elif node_name == "tools":
                                # Показываем начало ответа инструмента, чтобы не раздувать UI.
                                message = state_update["messages"][0]
                                content_preview = str(message.content)[:150].replace("\n", " ")
                                st.write(f"📥 Получено: *{content_preview}...*")

                    # Финальное сообщение уже обработано графом (включая JSON-валидацию).
                    final_state = graph.get_state(config)
                    final_message = final_state.values["messages"][-1]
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

                # Сохраняем финальный ответ в историю диалога.
                st.session_state.messages.append(
                    {"role": "assistant", "content": final_answer}
                )

    # Кнопка сброса создаёт новый thread_id, то есть новый диалог.
    if st.sidebar.button("Очистить историю"):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.rerun()


if __name__ == "__main__":
    main()
