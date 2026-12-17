"""Тесты реранкера: вероятности, порог и выбор dtype."""

import torch

from youtube_rag.rag import reranker


class FakeRanker:
    def __init__(self, scores):
        self.scores = scores

    def predict(self, pairs):
        assert len(pairs) == len(self.scores)
        return self.scores


def test_orders_chunks_by_sigmoid_probability(monkeypatch):
    monkeypatch.setattr(
        reranker,
        "get_reranker",
        lambda: FakeRanker([-11.0, 7.6, -2.0]),
    )

    result = reranker.rerank_chunks("что такое langgraph", ["a", "b", "c"], top_k=2)

    # Сырые logits: 7.6 > -2.0 > -11.0. Отрицательные значения — не мусор.
    assert result == ["b", "c"]


def test_threshold_falls_back_to_best_chunks(monkeypatch):
    monkeypatch.setattr(
        reranker,
        "get_reranker",
        lambda: FakeRanker([0.0, -10.0]),
    )

    result = reranker.rerank_chunks("вопрос", ["слабый", "совсем мимо"], top_k=1, threshold=0.9)

    assert result == ["слабый"]


def test_empty_chunks_do_not_load_model(monkeypatch):
    def fail():
        raise AssertionError("модель не должна загружаться для пустого списка")

    monkeypatch.setattr(reranker, "get_reranker", fail)
    assert reranker.rerank_chunks("вопрос", []) == []


def test_cpu_uses_float32():
    """На CPU bf16 эмулируется и работает в разы медленнее float32."""
    kwargs = reranker._load_kwargs("cpu")

    assert kwargs["model_kwargs"]["torch_dtype"] is torch.float32


def test_cpu_with_index_uses_float32():
    assert reranker._load_kwargs("cpu:0")["model_kwargs"]["torch_dtype"] is torch.float32


def test_gpu_keeps_model_dtype():
    assert reranker._load_kwargs("cuda") == {}
    assert reranker._load_kwargs("cuda:0") == {}
