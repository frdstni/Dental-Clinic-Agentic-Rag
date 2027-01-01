from dental_rag.embeddings.base import (
    EmbeddingModel,
)
from dental_rag.reranking.base import (
    Reranker,
)
from dental_rag.retrieval.base import (
    RetrievalBackend,
)
from dental_rag.retrieval.mmr import (
    MMRSelector,
)
from dental_rag.retrieval.mmr_adapter import (
    MMRAdapter,
)
from dental_rag.retrieval.models import (
    RetrievalResult,
)


class RetrievalPipeline:
    """
    Executes retrieval, reranking and optional MMR selection.
    """

    def __init__(
        self,
        retriever: RetrievalBackend,
        reranker: Reranker | None = None,
        embedding_model: EmbeddingModel | None = None,
        mmr_selector: MMRSelector | None = None,
    ) -> None:
        self.retriever = retriever
        self.reranker = reranker
        self.embedding_model = embedding_model
        self.mmr_selector = mmr_selector

    def retrieve(
        self,
        query: str,
        limit: int = 5,
    ) -> list[RetrievalResult]:
        if not query.strip():
            raise ValueError(
                "Query cannot be empty",
            )

        if limit <= 0:
            raise ValueError(
                "Limit must be greater than zero",
            )

        use_mmr = self.mmr_selector is not None and self.embedding_model is not None
        candidate_limit = 2 * limit if use_mmr or self.reranker is not None else limit
        results = self.retriever.retrieve(
            query=query,
            limit=candidate_limit,
        )
        if not results:
            return []

        if self.reranker is not None:
            results = self.reranker.rerank(
                query=query,
                results=results,
                limit=candidate_limit if use_mmr else limit,
            )

        if (
            self.mmr_selector is None
            or self.embedding_model is None
            or len(results) < 2
            or (len(results) <= limit and not any(r.matched_terms for r in results))
        ):
            return results[:limit]

        query_embedding = next(
            (r.query_embedding for r in results if r.query_embedding is not None), None
        )
        if query_embedding is None:
            # With explicit relevance scores MMR only compares document vectors.
            if all(r.mmr_relevance is not None for r in results):
                query_embedding = []
            else:
                query_embedding = self.embedding_model.embed([query])[0]

        missing = [str(r.payload.get("content", "")) for r in results if r.embedding is None]
        generated = iter(self.embedding_model.embed(missing) if missing else [])
        document_embeddings = [
            r.embedding if r.embedding is not None else next(generated) for r in results
        ]

        documents = MMRAdapter.to_documents(
            results=results,
            embeddings=document_embeddings,
        )

        selected = self.mmr_selector.select(
            query_embedding=query_embedding,
            documents=documents,
            limit=limit,
        )

        return MMRAdapter.select_results(
            selected=selected,
            results=results,
        )
