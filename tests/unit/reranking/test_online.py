from unittest.mock import Mock

from dental_rag.reranking.online import OnlineReranker
from dental_rag.retrieval.models import RetrievalResult


def test_online_rank_preserves_best_and_diversifies() -> None:
    llm = Mock()
    llm.generate.return_value = "[2,1,0]"
    rows = [RetrievalResult(str(i), 1, {"content": text}) for i, text in enumerate(
        ["appointments only", "clinic hours", "clinic hours"]
    )]
    ranker = OnlineReranker(llm, 0.5)
    assert ranker.rerank("hours", rows[:1]) == rows[:1]
    llm.generate.assert_not_called()
    assert ranker.rerank("hours", rows, 2) == [rows[2], rows[0]]
    llm.generate.return_value = "[1,1,1]"
    assert ranker.rerank("hours", rows) == rows
    llm.generate.side_effect = ValueError()
    assert ranker.rerank("hours", rows) == rows
