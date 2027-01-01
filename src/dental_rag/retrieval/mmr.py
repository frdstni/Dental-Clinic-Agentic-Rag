import math

from dental_rag.retrieval.mmr_models import (
    MMRDocument,
)


class MMRSelector:
    """
    Selects diverse documents using Maximal Marginal Relevance.
    """

    def __init__(
        self,
        lambda_value: float = 0.5,
    ) -> None:
        if not 0 <= lambda_value <= 1:
            raise ValueError(
                "lambda_value must be between 0 and 1",
            )

        self.lambda_value = lambda_value

    def select(
        self,
        query_embedding: list[float],
        documents: list[MMRDocument],
        limit: int = 5,
    ) -> list[MMRDocument]:
        if limit <= 0:
            raise ValueError(
                "limit must be greater than zero",
            )

        if not documents:
            return []

        relevance = [
            d.relevance
            if d.relevance is not None
            else self._cosine_similarity(query_embedding, d.embedding)
            for d in documents
        ]
        remaining = list(range(len(documents)))
        selected: list[MMRDocument] = []
        covered: set[str] = set()
        redundancy = [-1.0] * len(documents)

        def score(i: int) -> float:
            if not selected:
                return relevance[i]
            terms = documents[i].matched_terms
            novelty = len(terms - covered) / max(1, len(terms))
            # Only the already-covered part of a passage is redundant. With
            # no annotated terms this reduces to ordinary cosine MMR.
            diversity = novelty - (1 - novelty) * redundancy[i]
            return self.lambda_value * relevance[i] + (1 - self.lambda_value) * diversity

        while remaining:
            best = max(remaining, key=score)
            chosen = documents[best]
            selected.append(chosen)
            if len(selected) == limit:
                break
            remaining.remove(best)
            covered.update(chosen.matched_terms)
            for i in remaining:
                similarity = self._cosine_similarity(documents[i].embedding, chosen.embedding)
                redundancy[i] = max(redundancy[i], similarity)
        return selected

    @staticmethod
    def _cosine_similarity(
        first: list[float],
        second: list[float],
    ) -> float:
        if len(first) != len(second):
            raise ValueError(
                "embeddings must have the same dimension",
            )

        denominator = math.sqrt(sum(value * value for value in first)) * math.sqrt(
            sum(value * value for value in second)
        )

        if denominator == 0:
            return 0.0

        return sum(first[index] * second[index] for index in range(len(first))) / denominator
