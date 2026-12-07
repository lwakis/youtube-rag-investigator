"""Тесты безопасной работы с путями внутри проекта."""

import pytest

from youtube_rag.utils.paths import work_path


def test_allows_path_inside_project():
    path = work_path("dataset", "example.jsonl")
    assert path.name == "example.jsonl"


def test_blocks_path_outside_project():
    with pytest.raises(RuntimeError):
        work_path("..", "outside.txt")
