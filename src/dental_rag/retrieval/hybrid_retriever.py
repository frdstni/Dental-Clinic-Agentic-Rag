from dataclasses import replace

from dental_rag.retrieval.fusion import (
    ReciprocalRankFusion,
)
from dental_rag.retrieval.models import (
    HybridScores,
    RetrievalResult,
)
from dental_rag.retrieval.retriever import (
    Retriever,
)
from dental_rag.retrieval.sparse_retriever import (
    SparseRetriever,
)


class HybridRetriever:
    """
    Combines dense and sparse retrieval.
    """

    def __init__(
        self,
        dense_retriever: Retriever,
        sparse_retriever: SparseRetriever,
        fusion: ReciprocalRankFusion,
    ) -> None:
        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.fusion = fusion

    def retrieve(
        self,
        query: str,
        limit: int = 5,
    ) -> list[RetrievalResult]:
        if not query.strip():
            raise ValueError(
                "Query cannot be empty"
            )

        if limit <= 0:
            raise ValueError(
                "Limit must be greater than zero"
            )

        dense_results = self.dense_retriever.retrieve(
            query=query,
            limit=limit,
        )

        sparse_results = self.sparse_retriever.retrieve(
            query=query,
            limit=limit,
        )

        fused = self.fusion.fuse(
            result_lists=[
                dense_results,
                sparse_results,
            ],
            limit=limit,
        )
        dense = {item.id: item.score for item in dense_results}
        sparse = {item.id: item.score for item in sparse_results}
        return [
            replace(item, hybrid_scores=HybridScores(dense.get(item.id, 0), sparse.get(item.id, 0)))
            for item in fused
        ]
