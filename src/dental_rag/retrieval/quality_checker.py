from collections.abc import Sequence

from dental_rag.retrieval.models import (
    RetrievalQuality,
    RetrievalResult,
)


class RetrievalQualityChecker:
    """
    Evaluates the quality of retrieved results.
    """

    def __init__(
        self,
        minimum_score: float = 0.5,
        minimum_sparse_score: float = 0.1,
    ) -> None:
        if minimum_score < 0 or minimum_sparse_score < 0:
            raise ValueError(
                "minimum score cannot be negative"
            )

        self.minimum_score = minimum_score
        self.minimum_sparse_score = minimum_sparse_score

    def _sufficient(self, result: RetrievalResult) -> bool:
        # RRF measures rank agreement, even when every candidate is irrelevant.
        scores = result.hybrid_scores
        if scores is None:
            return result.score >= self.minimum_score
        return scores.dense >= self.minimum_score or scores.sparse >= self.minimum_sparse_score

    def check(
        self,
        results: Sequence[RetrievalResult],
    ) -> RetrievalQuality:
        if not results:
            return RetrievalQuality(
                passed=False,
                reason="no retrieval results",
            )

        if not any(self._sufficient(result) for result in results):
            return RetrievalQuality(
                passed=False,
                reason="low retrieval score",
            )

        return RetrievalQuality(
            passed=True,
            reason="sufficient retrieval score",
        )
