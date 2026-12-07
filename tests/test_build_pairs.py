"""Тесты извлечения финального ответа из траектории."""

from youtube_rag.training.build_pairs import extract_final_answer


def test_returns_last_text_answer():
    trajectory = [
        {"role": "human", "content": "вопрос"},
        {"role": "ai", "content": "первый ответ"},
        {"role": "ai", "content": "итоговый ответ"},
    ]
    assert extract_final_answer(trajectory) == "итоговый ответ"


def test_ignores_tool_calls():
    trajectory = [
        {"role": "ai", "content": "", "tool_calls": [{"name": "search_videos", "args": {}}]},
        {"role": "tool", "content": "результат", "tool_name": "search_videos"},
        {"role": "ai", "content": "ответ по фрагментам"},
    ]
    assert extract_final_answer(trajectory) == "ответ по фрагментам"


def test_returns_empty_string_without_text_answer():
    trajectory = [
        {"role": "human", "content": "вопрос"},
        {"role": "ai", "content": "", "tool_calls": [{"name": "index_video", "args": {}}]},
    ]
    assert extract_final_answer(trajectory) == ""
