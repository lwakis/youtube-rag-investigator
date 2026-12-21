"""Тесты конфигурации и путей проекта."""

from pathlib import Path

from youtube_rag.config import (
    CHECKPOINT_DB,
    CHROMA_DIR,
    MEMORY_DB,
    PROJECT_ROOT,
    PROMPTS_FILE,
)


def test_project_root_is_repo_root():
    assert (PROJECT_ROOT / "pyproject.toml").is_file()


def test_prompts_file_exists():
    assert PROMPTS_FILE.is_file()


def test_runtime_paths_are_absolute_and_inside_project():
    for value in (CHROMA_DIR, CHECKPOINT_DB, MEMORY_DB):
        path = Path(value)
        assert path.is_absolute()
        assert PROJECT_ROOT == path.parent or PROJECT_ROOT in path.parents
