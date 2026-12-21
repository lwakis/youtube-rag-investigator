"""Тесты явной долгосрочной памяти пользователя."""

import pytest

from youtube_rag.memory.profile import (
    MAX_FACT_LENGTH,
    MAX_MEMORY_FACTS,
    build_memory_prompt,
    forget,
    list_memories,
    remember,
)


def test_remember_skips_exact_duplicate_and_updates_by_key(tmp_path):
    db = tmp_path / "memory.db"

    assert remember("Отвечай кратко", db_path=db) is True
    assert remember("  Отвечай   кратко ", db_path=db) is False

    assert remember("Docker", key="любимая тема", db_path=db) is True
    assert remember("Kubernetes", key="любимая тема", db_path=db) is True

    facts = list_memories(db_path=db)
    assert len(facts) == 2
    assert {fact.value for fact in facts} == {"Отвечай кратко", "Kubernetes"}


def test_forget_removes_only_selected_fact(tmp_path):
    db = tmp_path / "memory.db"
    remember("Факт первый", db_path=db)
    remember("Факт второй", db_path=db)

    first = list_memories(db_path=db)[0]
    assert first.value == "Факт второй"
    assert forget(first.id, db_path=db) is True
    assert forget(first.id, db_path=db) is False
    assert [fact.value for fact in list_memories(db_path=db)] == ["Факт первый"]


def test_memory_is_isolated_by_user_and_protected_from_empty(tmp_path):
    db = tmp_path / "memory.db"
    remember("Любит Docker", user_id="alice", db_path=db)
    remember("Любит Go", user_id="bob", db_path=db)
    assert remember("   ", user_id="alice", db_path=db) is False

    alice = list_memories(user_id="alice", db_path=db)
    bob = list_memories(user_id="bob", db_path=db)
    assert [fact.value for fact in alice] == ["Любит Docker"]
    assert [fact.value for fact in bob] == ["Любит Go"]
    assert forget(alice[0].id, user_id="bob", db_path=db) is False


def test_memory_limits(tmp_path):
    db = tmp_path / "memory.db"
    with pytest.raises(ValueError, match="длиннее"):
        remember("x" * (MAX_FACT_LENGTH + 1), db_path=db)

    for number in range(MAX_MEMORY_FACTS):
        remember(f"Факт {number}", db_path=db)
    with pytest.raises(ValueError, match="лимит"):
        remember("Ещё один факт", db_path=db)


def test_build_memory_prompt_is_empty_without_facts_and_marks_data(tmp_path):
    db = tmp_path / "memory.db"
    assert build_memory_prompt(db_path=db) == ""

    remember("Отвечай кратко", db_path=db)
    prompt = build_memory_prompt(db_path=db)
    assert "Отвечай кратко" in prompt
    assert "не источник фактов" in prompt
    assert "правила RAG" in prompt

    remember("Второй факт", db_path=db)
    limited = build_memory_prompt(db_path=db, limit=1)
    assert "Второй факт" in limited
    assert "Отвечай кратко" not in limited
