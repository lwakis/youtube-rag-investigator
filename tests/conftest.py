"""Общие фикстуры pytest."""

import pytest

from youtube_rag import config


@pytest.fixture(autouse=True)
def isolate_user_memory(monkeypatch, tmp_path):
    """Не читать и не создавать реальный user_memory.db во время тестов."""
    monkeypatch.setattr(config, "MEMORY_DB", str(tmp_path / "user_memory.db"))
    monkeypatch.setattr(config, "USER_ID", "local")
