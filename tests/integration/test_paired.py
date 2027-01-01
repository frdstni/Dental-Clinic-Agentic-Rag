from dataclasses import replace
from unittest.mock import Mock

import pytest

from dental_rag.evaluation.metrics import Case, Evidence
from dental_rag.evaluation.paired import FixedPool, check_case, paired_summary
from dental_rag.retrieval.mmr import MMRSelector
from dental_rag.retrieval.models import RetrievalResult
from dental_rag.retrieval.pipeline import RetrievalPipeline


def test_pair_reuses_identical_candidates_and_calls_each_provider_once() -> None:
    case = Case(
        id="hours",
        question="clinic hours",
        evidence=[Evidence(source="clinic", phrase="Monday")],
        answer_terms=["Monday"],
    )
    items = [
        RetrievalResult(str(i), 0.8, {"content": text, "source": "clinic"}, embedding=[1, i])
        for i, text in enumerate(["Clinic information.", "Monday hours.", "Monday hours."])
    ]
    pool = FixedPool(items)
    vectors = Mock()
    pipe = RetrievalPipeline(pool, None, vectors, MMRSelector(0.75))
    jina, llm = Mock(), Mock()
    jina.rerank.return_value = [
        replace(items[0], rerank_score=1),
        replace(items[1], rerank_score=0),
    ]
    llm.rerank.return_value = [
        replace(items[1], llm_rank=1),
        replace(items[0], llm_rank=2),
    ]
    rows, meta = check_case(case, pool, pipe, jina, llm)
    assert meta["inputs"] == ["0", "1"]
    assert jina.rerank.call_args == llm.rerank.call_args
    jina.rerank.assert_called_once()
    llm.rerank.assert_called_once()
    vectors.embed.assert_not_called()
    assert rows["llm_raw"].complete_at_rank == rows["llm_mmr"].complete_at_rank == 1
    assert rows["jina_raw"].complete_at_rank == rows["jina_mmr"].complete_at_rank == 2
    summary = paired_summary([rows["jina_mmr"]])
    assert summary["complete_in_top_two"] == 1
    assert "retrieval_mean_ms" not in summary and "retrieval_p95_ms" not in summary

    llm.rerank.side_effect = ValueError("Invalid permutation")
    with pytest.raises(ValueError, match="Invalid permutation"):
        check_case(case, pool, pipe, jina, llm)


def test_pair_skips_ranking_without_candidates() -> None:
    case = Case(id="none", question="unknown", evidence=[], answer_terms=[])
    pool = FixedPool([])
    provider = Mock()
    rows, meta = check_case(case, pool, RetrievalPipeline(pool), provider, provider)
    assert all(row.passed for row in rows.values())
    assert not meta["remote_ms"]
    provider.rerank.assert_not_called()
