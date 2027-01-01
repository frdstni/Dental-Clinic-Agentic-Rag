from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest

from dental_rag.application.jina import (
    ClinicRanking,
    Jina,
    JinaRankingError,
    jina_services,
    parse_ranking,
)
from dental_rag.config.settings import settings
from dental_rag.llm.openai_llm import OpenAILLM
from dental_rag.retrieval.mmr import MMRSelector
from dental_rag.retrieval.models import HybridScores, RetrievalResult
from dental_rag.retrieval.pipeline import RetrievalPipeline


def test_jina_stages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "jina_api_key", "fake")
    monkeypatch.setattr(settings, "jina_chat_stage", "mmr")
    monkeypatch.setattr(settings, "qdrant_path", tmp_path / "db")
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "clinic.txt").write_text(" ".join(f"Clinic hours day {i}." for i in range(9)))
    calls = []

    def post(self, url, *, json):
        calls.append(json.get("task", url))
        if url == "embeddings":
            data = [{"index": i, "embedding": [1.0, i * 0.01]} for i in range(len(json["input"]))]
            result = {"data": data[::-1]}
        else:
            result = {
                "results": [
                    {"index": i, "relevance_score": i / json["top_n"]}
                    for i in reversed(range(json["top_n"]))
                ]
            }
        return httpx.Response(200, json=result, request=httpx.Request("POST", "https://test"))

    monkeypatch.setattr(httpx.Client, "post", post)
    with jina_services(docs, benchmark=True) as services:
        rows = {k: s.retrieve_context("clinic hours", limit=2) for k, s in services.items()}
        assert len(rows) == 8
        assert rows["hybrid_rrf"][0].hybrid_scores is not None
        assert rows["mmr"][0].id == rows["rerank"][0].id
        assert rows["mmr"][0].mmr_relevance == 1
        assert rows["mmr"][0].rerank_score is not None
        assert len(rows["mmr"]) == 2
    assert calls == ["retrieval.passage", "retrieval.query", "rerank"]

    monkeypatch.setattr(settings, "jina_chat_stage", "llm_mmr")
    llm = Mock()
    llm.generate.return_value = "[1,0,2,3]"
    monkeypatch.setattr(OpenAILLM, "free_ranker", lambda: llm)
    with jina_services(docs) as services:
        hits = services["llm_mmr"].retrieve_context("clinic hours", limit=2)
        assert hits[0].llm_rank == 1
        assert hits[0].rerank_score is None
        assert hits[0].hybrid_scores is not None
        llm.generate.assert_called_once()
        assert calls[-1] == "retrieval.query"
        assert calls.count("rerank") == 1

    monkeypatch.setattr(settings, "jina_chat_stage", "adaptive_mmr")
    with jina_services(docs) as services:
        adaptive = services["adaptive_mmr"]
        with monkeypatch.context() as route:
            route.setattr("dental_rag.reranking.online.needs_llm", lambda rows: False)
            hits = adaptive.retrieve_context("clinic hours", limit=2)
            assert hits[0].rerank_score is not None
            llm.generate.assert_called_once()
            route.setattr("dental_rag.reranking.online.needs_llm", lambda rows: True)
            hits = adaptive.retrieve_context("clinic hours", limit=2)
            assert hits[0].llm_rank == 1
            assert llm.generate.call_count == 2
    llm.generate.reset_mock()
    monkeypatch.setattr(settings, "jina_chat_stage", "llm_mmr")
    blocked = Mock(return_value=httpx.Response(451, request=httpx.Request("POST", "https://test")))
    monkeypatch.setattr(httpx.Client, "post", blocked)
    with jina_services(docs) as services:
        hits = services["llm_mmr"].retrieve_context("clinic hours", limit=2)
        assert hits[0].llm_rank == 1
        llm.generate.assert_called_once()
        llm.generate.return_value = "[0,0]"
        assert services["llm_mmr"].retrieve_context("clinic hours", limit=2)[0].llm_rank is None
        blocked.assert_called_once()
    blocked.reset_mock()
    monkeypatch.setattr(settings, "jina_chat_stage", "mmr")
    with jina_services(docs) as services:
        answer = services["mmr"].retrieve_with_quality("clinic hours", limit=2)
        assert answer.quality.passed
        assert len(answer.results) == 2
        assert services["mmr"].retrieve_with_quality("clinic hours", limit=2) == answer
        blocked.assert_called_once()
    monkeypatch.setattr(settings, "jina_api_key", "")
    with jina_services(docs, cached_only=True) as services:
        cached = services["sparse_mmr"].retrieve_context("clinic hours", limit=2)
        assert [r.id for r in cached] == [r.id for r in answer.results]
        blocked.assert_called_once()


def test_ranking_preserves_scores_and_filters_before_remote_call() -> None:
    api = Mock(spec=Jina)
    scores = HybridScores(0.8, 2)
    answer = RetrievalResult("1", 0.03, {"content": "شماره تماس ۰۲۱۱۲۳۴۵۶۷۸"}, scores)
    placeholder = RetrievalResult("2", 0.04, {"content": "شماره پذیرش"})
    ranking = ClinicRanking(api)
    assert ranking.rerank("شماره پذیرش", [placeholder]) == []
    api.rerank.assert_not_called()
    result = ranking.rerank("شماره پذیرش", [placeholder, answer])
    api.rerank.assert_not_called()
    assert result[0].hybrid_scores == scores
    assert result[0].score == answer.score


def test_fusion_keeps_first_hit_but_allows_remote_reordering() -> None:
    rows = [RetrievalResult(str(i), 1.0, {"content": f"Clinic information {i}."}) for i in range(4)]
    api = Mock(spec=Jina)
    api.rerank.return_value = [
        replace(rows[i], rerank_score=value)
        for i, value in [(2, 0.97), (0, 0.85), (1, 0.33), (3, 0.2)]
    ]
    reranked = ClinicRanking(api).rerank("clinic", rows)
    assert [r.id for r in reranked] == ["0", "2", "1", "3"]
    assert reranked[1].rerank_score == 0.97
    best = 0.7 + 0.3 * (0.85 - 0.2) / (0.97 - 0.2)
    assert reranked[1].mmr_relevance == pytest.approx((0.7 * 0.5 + 0.3) / best)


def test_negative_jina_scores_preserve_order_and_ties_keep_retrieval_margins() -> None:
    rows = [RetrievalResult(str(i), 0.8, {"content": f"Clinic hours {i}."}) for i in range(2)]
    api = Mock(spec=Jina)
    api.rerank.return_value = [
        replace(rows[1], rerank_score=-0.01),
        replace(rows[0], rerank_score=-0.2),
    ]
    ranked = ClinicRanking(api).rerank("clinic", rows)
    assert [item.id for item in ranked] == ["1", "0"]
    assert ranked[0].rerank_score == -0.01
    assert ranked[0].score == 0.8
    for score in (-0.2, -0.2 + 1e-10):
        api.rerank.return_value[0] = replace(rows[1], rerank_score=score)
        tied = ClinicRanking(api).rerank("clinic", rows)
        assert [item.id for item in tied] == ["0", "1"]
        assert tied[1].mmr_relevance == pytest.approx(2 / 3)


def test_heading_demoted_but_short_numeric_fact_kept() -> None:
    rows = [
        RetrievalResult("heading", 1, {"content": "ساعت کاری"}),
        RetrievalResult("fact", 1, {"content": "پنجشنبه ۹ تا ۱۳"}),
    ]
    assert ClinicRanking().rerank("ساعت کاری پنجشنبه", rows)[0].id == "fact"


def test_mmr_promotes_second_topic_even_when_all_hits_fit() -> None:
    backend = Mock()
    vectors = Mock()
    backend.retrieve.return_value = [
        RetrievalResult("a", 1, {"content": "Opening hours."}, embedding=[1, 0]),
        RetrievalResult("b", 1, {"content": "More hours."}, embedding=[1, 0]),
        RetrievalResult("c", 1, {"content": "Our services."}, embedding=[0, 1]),
    ]
    pipeline = RetrievalPipeline(backend, ClinicRanking(), vectors, MMRSelector(0.75))
    hits = pipeline.retrieve("hours services", limit=5)
    assert [hit.id for hit in hits] == ["a", "c", "b"]
    vectors.embed.assert_not_called()


def test_near_identical_schedule_vectors_describe_distinct_days() -> None:
    backend = Mock()
    backend.retrieve.return_value = [
        RetrievalResult("thu", 1, {"content": "پنجشنبه از ساعت ۹ تا ۱."}, embedding=[1, 0]),
        RetrievalResult("call", 1, {"content": "در ساعت کاری تماس بگیرید."}, embedding=[0.6, 0.8]),
        RetrievalResult(
            "week", 1, {"content": "شنبه تا چهارشنبه از ساعت ۹ تا ۶."}, embedding=[0.96, 0.28]
        ),
    ]
    pipeline = RetrievalPipeline(backend, ClinicRanking(), Mock(), MMRSelector(0.75))
    hits = pipeline.retrieve("ساعت کاری کلینیک چیست؟", limit=2)
    assert [r.id for r in hits] == ["thu", "week"]
    assert "سهشنبه" in hits[1].matched_terms


def test_distinct_day_request_does_not_promote_unrequested_day() -> None:
    backend = Mock()
    backend.retrieve.return_value = [
        RetrievalResult("thu", 1, {"content": "پنجشنبه از ساعت ۹ تا ۱."}, embedding=[1, 0]),
        RetrievalResult(
            "week", 1, {"content": "شنبه تا چهارشنبه از ساعت ۹ تا ۶."}, embedding=[0.96, 0.28]
        ),
        RetrievalResult("fri", 1, {"content": "جمعه تعطیل است."}, embedding=[0.6, 0.8]),
    ]
    pipeline = RetrievalPipeline(backend, ClinicRanking(), Mock(), MMRSelector(0.75))
    hits = pipeline.retrieve("ساعت تعطیل شدن سه شنبه و پنجشنبه فرق داره؟", limit=2)
    assert [r.id for r in hits] == ["thu", "week"]


@pytest.mark.parametrize(
    "rows",
    [
        [{"index": 0}],
        [{"index": True, "relevance_score": 1.0}],
        [{"index": 0, "relevance_score": float("nan")}],
        [{"index": 0, "relevance_score": 0.8}] * 2,
    ],
)
def test_invalid_jina_ranking_is_rejected(rows: list[dict]) -> None:
    with pytest.raises(JinaRankingError):
        parse_ranking({"results": rows}, len(rows))


def test_rerank_failure_keeps_hybrid_scores_and_benchmark_fails() -> None:
    api = Mock(spec=Jina)
    api.rerank.side_effect = httpx.HTTPStatusError(
        "unavailable",
        request=httpx.Request("POST", "https://test"),
        response=httpx.Response(451),
    )
    rows = [
        RetrievalResult(str(i), 0.03, {"content": f"Clinic hours {i}."}, HybridScores(0.9, 0.3))
        for i in range(2)
    ]
    ranking = ClinicRanking(api, allow_fallback=True)
    for _ in range(2):
        results = ranking.rerank("hours", rows)
        assert results[0].hybrid_scores == HybridScores(0.9, 0.3)
        assert results[0].rerank_score is None
    api.rerank.assert_called_once()
    with pytest.raises(httpx.HTTPStatusError):
        ClinicRanking(api).rerank("hours", rows)


def test_score_margin_changes_order_and_survives_cache() -> None:
    client = Mock()
    client.post.return_value.json.return_value = {
        "results": [{"index": 1, "relevance_score": 0.99}, {"index": 0, "relevance_score": 0.01}]
    }
    api = Jina(client, benchmark=True)
    rows = [RetrievalResult(str(i), 0.2, {"content": f"Clinic hours {i}."}) for i in range(2)]
    ranking = ClinicRanking(api)
    for _ in range(2):
        result = ranking.rerank("clinic", rows)
        assert [r.id for r in result] == ["1", "0"]
        assert result[0].rerank_score == 0.99
        assert result[0].score == 0.2
    client.post.assert_called_once()
    assert client.post.call_args.kwargs["json"]["model"] == "jina-reranker-v3"
