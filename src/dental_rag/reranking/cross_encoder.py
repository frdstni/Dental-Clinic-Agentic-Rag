from dataclasses import replace

from sentence_transformers import CrossEncoder

from dental_rag.retrieval.models import (
    RetrievalResult,
)


class CrossEncoderReranker:
    """
    Reranks retrieval results using a cross encoder model.
    """

    def __init__(
        self,
        model_name: str,
    ) -> None:
        self.model = CrossEncoder(
            model_name,
        )

    def rerank(
        self,
        query: str,
        results: list[RetrievalResult],
        limit: int = 5,
    ) -> list[RetrievalResult]:
        if not query.strip():
            raise ValueError(
                "query cannot be empty",
            )

        if limit <= 0:
            raise ValueError(
                "limit must be greater than zero",
            )

        if not results:
            return []

        pairs: list[tuple[str, str]] = []

        for result in results:
            content = result.payload.get(
                "content",
                "",
            )

            if not isinstance(content, str):
                raise TypeError(
                    "payload content must be a string",
                )

            pairs.append(
                (
                    query,
                    content,
                )
            )

        scores = self.model.predict(
            pairs,
        )

        ranked = sorted(
            zip(results, scores, strict=True),
            key=lambda pair: float(pair[1]),
            reverse=True,
        )
        return [
            replace(
                result,
                score=max(0.0, float(score)),
                hybrid_scores=None,
            )
            for result, score in ranked[:limit]
        ]
