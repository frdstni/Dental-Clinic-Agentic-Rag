from dataclasses import replace
from unittest.mock import Mock

import httpx
import pytest
from openai import RateLimitError

from dental_rag.evaluation.adaptive import CappedRanker, plan_routes
from dental_rag.evaluation.metrics import Case
from dental_rag.reranking.online import AdaptiveReranker, LLMReranker, needs_llm
from dental_rag.retrieval.models import HybridScores, RetrievalResult
from dental_rag.retrieval.pipeline import RetrievalPipeline


def candidates() -> list[RetrievalResult]:
    return [
        RetrievalResult(str(i), 0.03, {"content": f"Clinic hours {i}."}, HybridScores(d, s))
        for i, (d, s) in enumerate([(0.4, 8), (0.6, 5), (0.5, 4)])
    ]


def test_router_uses_strict_ranks_on_each_scale() -> None:
    rows = candidates()
    assert needs_llm(rows)
    assert not needs_llm(rows[:2])
    assert not needs_llm([replace(rows[0], hybrid_scores=HybridScores(0.5, 8)), *rows[1:]])
    assert needs_llm([replace(rows[0], hybrid_scores=HybridScores(0.9, 1)), *rows[1:]])
    assert not needs_llm([replace(r, hybrid_scores=None) for r in rows])


def test_adaptive_routing_and_invalid_llm_fallback() -> None:
    rows = candidates()
    jina, llm = Mock(), Mock()
    model = LLMReranker(llm)
    adaptive = AdaptiveReranker(jina, model, allow_fallback=True)
    llm.generate.return_value = "[2,0,1]"
    assert adaptive.rerank("hours", rows[:1]) == rows[:1]
    assert adaptive.rerank("hours", rows, 1)[0].id == "2"
    llm.generate.assert_called_once()
    jina.rerank.assert_not_called()
    adaptive.rerank("hours", rows[:2], 2)
    jina.rerank.assert_called_once_with("hours", rows[:2], 2)
    llm.generate.assert_called_once()
    llm.generate.return_value = "[2,2,2]"
    adaptive.rerank("hours", rows, 2)
    jina.rerank.assert_called_with("hours", rows, 2)
    with pytest.raises(ValueError, match="permutation"):
        AdaptiveReranker(jina, model).rerank("hours", rows)
    assert jina.rerank.call_count == 2


def test_plan_counts_after_filtering_without_remote_ranking() -> None:
    rows = candidates()
    backend = Mock()
    backend.retrieve.side_effect = [rows, rows[:2], [rows[0], rows[0]]]
    remote = Mock()
    cases = [Case(id=str(i), question="clinic hours", evidence=[]) for i in range(3)]
    assert plan_routes(RetrievalPipeline(backend, remote), cases) == {
        "0": ["llm"],
        "1": ["jina"],
        "2": [],
    }
    remote.rerank.assert_not_called()


def test_failed_request_consumes_budget() -> None:
    remote = Mock()
    remote.rerank.side_effect = ValueError("invalid")
    capped = CappedRanker(remote, 1)
    with pytest.raises(ValueError, match="invalid"):
        capped.rerank("hours", candidates())
    with pytest.raises(RuntimeError, match="budget"):
        capped.rerank("hours", candidates())
    remote.rerank.assert_called_once()


@pytest.mark.parametrize(
    ("headers", "body", "wait"),
    [
        ({}, {"error": {"metadata": {"headers": {"X-RateLimit-Reset": "1800000010000"}}}}, 10),
        ({"X-RateLimit-Reset": "1800000020"}, None, 20),
        ({"Retry-After": "30"}, None, 30),
        ({}, {"metadata": None}, 60),
    ],
)
def test_rate_limit_pauses_only_llm_ranking(
    monkeypatch: pytest.MonkeyPatch, headers: dict, body: dict | None, wait: int
) -> None:
    now = 1800000000
    monkeypatch.setattr("dental_rag.reranking.online.time", lambda: now)
    response = httpx.Response(429, headers=headers, request=httpx.Request("POST", "https://test"))
    llm, jina = Mock(), Mock()
    llm.rerank.side_effect = [RateLimitError("limit", response=response, body=body), candidates()]
    router = AdaptiveReranker(jina, llm, allow_fallback=True)
    router.rerank("one", candidates())
    now += wait - 1
    router.rerank("two", candidates())
    assert llm.rerank.call_count == 1
    assert jina.rerank.call_count == 2
    now += 1
    assert router.rerank("three", candidates()) == candidates()
    assert llm.rerank.call_count == 2
