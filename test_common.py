"""Сквозная проверка компонентов RAG: LLM, поиск, индексация и поиск по видео."""

import re
import time

from common import make_llm, search_videos, index_video, search_in_video


def main():
    print("=" * 60)
    print("ТЕСТ 1: Проверка связи с LM Studio")
    print("=" * 60)

    try:
        t = time.time()
        llm = make_llm()
        response = llm.invoke("Скажи одно слово: привет")
        print(f"[✅] Модель ответила за {time.time() - t:.1f} сек")
        print(f"     Ответ: {response.content[:100]!r}")
    except Exception as e:
        print(f"[❌] Ошибка связи с LM Studio: {e}")
        print("     Проверьте, что локальный сервер запущен и имя модели в .env верное.")
        return

    print("\n" + "=" * 60)
    print("ТЕСТ 2: search_videos")
    print("=" * 60)

    result = search_videos.invoke({"query": "LangGraph tutorial"})
    print(f"Результат:\n{result}\n")

    match = re.search(r"ID:\s*([a-zA-Z0-9_-]{11})", result)
    if not match:
        print("[❌] Не удалось вытащить video_id из поиска.")
        return
    video_id = match.group(1)
    print(f"[✅] Найден video_id: {video_id}")

    print("\n" + "=" * 60)
    print(f"ТЕСТ 3: index_video({video_id})")
    print("=" * 60)

    t = time.time()
    index_result = index_video.invoke({"video_id": video_id})
    print(f"Результат: {index_result}")
    print(f"Время: {time.time() - t:.1f} сек")

    print("\n" + "=" * 60)
    print(f"ТЕСТ 4: search_in_video({video_id}, 'Что такое LangGraph?')")
    print("=" * 60)

    t = time.time()
    search_result = search_in_video.invoke({
        "video_id": video_id,
        "query": "Что такое LangGraph и зачем он нужен?"
    })
    print(f"Найдено фрагментов: {len(search_result)} символов")
    print(f"Первые 500 символов:\n{search_result[:500]}...")
    print(f"Время: {time.time() - t:.1f} сек")

    print("\n" + "=" * 60)
    print("ИТОГ")
    print("=" * 60)
    if "Ошибка" in index_result or "недоступен" in index_result.lower():
        print("[❌] Инструменты работают, но видео не проиндексировалось.")
    else:
        print("[✅] Всё работает: LLM, поиск, индексация, RAG-поиск.")


if __name__ == "__main__":
    main()
