"""Online Jina v3 retrieval over the same sentences used by the BM25 chat."""

import logging
import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from itertools import batched
from pathlib import Path
from typing import cast

import httpx
from openai import APIError

from dental_rag.application.factory import clinic_index
from dental_rag.application.rag_service import RagService
from dental_rag.config.settings import settings
from dental_rag.domain.models import DocumentChunk
from dental_rag.ingestion.clinic_terms import (
    covered_terms,
    document_terms,
    has_evidence,
    query_terms,
    split_hours_and_detail,
)
from dental_rag.llm.openai_llm import OpenAILLM
from dental_rag.reranking.base import Reranker
from dental_rag.reranking.online import AdaptiveReranker, LLMReranker
from dental_rag.retrieval.base import RetrievalBackend
from dental_rag.retrieval.fusion import ReciprocalRankFusion
from dental_rag.retrieval.hybrid_retriever import HybridRetriever
from dental_rag.retrieval.mmr import MMRSelector
from dental_rag.retrieval.models import HybridScores, RetrievalResult
from dental_rag.retrieval.pipeline import RetrievalPipeline
from dental_rag.retrieval.quality_checker import RetrievalQualityChecker
from dental_rag.retrieval.retriever import Retriever
from dental_rag.retrieval.sparse_retriever import SparseRetriever
from dental_rag.vector_store.qdrant_store import QdrantVectorStore


class ClinicEvidence:
    """Apply the same explicit detail requirements to dense hits as to BM25 hits."""

    def __init__(self, backend: RetrievalBackend) -> None:
        self.backend = backend

    def retrieve(self, query: str, limit: int = 5) -> list[RetrievalResult]:
        terms = query_terms(query)
        # Use the same 2*k hybrid pool as all ranking pipelines.
        results = self.backend.retrieve(query, limit=2 * limit)
        return [
            r
            for r in results
            if isinstance(text := r.payload.get("content"), str)
            and has_evidence(terms, document_terms(text), text)
        ][:limit]


class JinaRankingError(ValueError):
    """A response cannot be mapped back to the candidate set."""


def parse_ranking(data: dict, count: int) -> list[tuple[int, float]]:
    rows = data.get("results")
    if not isinstance(rows, list) or len(rows) != count:
        raise JinaRankingError("Incomplete Jina ranking")
    ranking: list[tuple[int, float]] = []
    for row in rows:
        if not isinstance(row, dict):
            raise JinaRankingError("Invalid Jina result")
        i, score = row.get("index"), row.get("relevance_score")
        if (
            type(i) is not int
            or not isinstance(score, (float, int))
            or isinstance(score, bool)
            or not math.isfinite(score)
        ):
            raise JinaRankingError("Expected a document index and finite Jina relevance score")
        ranking.append((i, float(score)))
    if {i for i, _ in ranking} != set(range(count)):
        raise JinaRankingError("Invalid Jina indices")
    return sorted(ranking, key=lambda pair: pair[1], reverse=True)


class Jina:
    def __init__(self, client: httpx.Client, benchmark: bool = False) -> None:
        self.client = client
        self.tokens = 0
        self.benchmark = benchmark
        self.rankings: dict[tuple[str, ...], list[tuple[int, float]]] = {}

    def post(self, endpoint: str, **body: object) -> dict:
        response = self.client.post(endpoint, json=body)
        response.raise_for_status()
        try:
            data = response.json()
        except ValueError as exc:
            if endpoint == "rerank":
                raise JinaRankingError("Invalid Jina ranking response") from exc
            raise
        if endpoint == "rerank" and not isinstance(data, dict):
            raise JinaRankingError("Invalid Jina ranking response")
        self.tokens += data.get("usage", {}).get("total_tokens", 0)
        return dict(data)

    def vectors(self, texts: Sequence[str], task: str) -> list[list[float]]:
        vectors: list[list[float]] = []
        for batch in batched(texts, 32):
            data = self.post(
                "embeddings",
                model="jina-embeddings-v3",
                task=task,
                input=batch,
                embedding_type="float",
            )
            items = sorted(data["data"], key=lambda item: item["index"])
            if [item["index"] for item in items] != list(range(len(batch))):
                raise ValueError("Incomplete Jina embeddings")
            vectors.extend(item["embedding"] for item in items)
        return vectors

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return self.vectors(texts, "retrieval.passage")

    def rerank(
        self, query: str, results: list[RetrievalResult], limit: int = 5
    ) -> list[RetrievalResult]:
        if len(results) < 2:
            return results[:limit]
        # Keep raw provider scores separate from the original retrieval scores.
        count = len(results)
        key = (query, *(r.id for r in results))
        ranking = self.rankings.get(key)
        if ranking is None:
            data = self.post(
                "rerank",
                model="jina-reranker-v3",
                query=query,
                documents=[r.payload["content"] for r in results],
                top_n=count,
                return_documents=False,
            )
            ranking = parse_ranking(data, count)
        if self.benchmark:
            self.rankings[key] = ranking
        return [replace(results[i], rerank_score=score) for i, score in ranking[:limit]]


class Queries:
    def __init__(self, api: Jina) -> None:
        self.api = api
        self.cache: dict[str, list[float]] = {}

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if len(self.cache) + len(texts) > 128:
            self.cache.clear()
        missing = list(dict.fromkeys(t for t in texts if t not in self.cache))
        vectors = self.api.vectors(missing, "retrieval.query")
        self.cache.update(zip(missing, vectors, strict=True))
        return [self.cache[t] for t in texts]


class StoredPassages:
    """Use indexed vectors for BM25-only hits without another embedding request."""

    def __init__(self, store: QdrantVectorStore, chunks: Sequence[DocumentChunk]) -> None:
        self.store = store
        self.ids = {c.content: c.id for c in chunks}

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        ids = [self.ids[text] for text in texts]
        points = self.store.client.retrieve(
            self.store.collection_name,
            ids=list(dict.fromkeys(ids)),
            with_vectors=True,
            with_payload=False,
        )
        vectors: dict[str, list[float]] = {}
        for point in points:
            vector = point.vector
            if isinstance(vector, list) and vector and all(isinstance(v, float) for v in vector):
                vectors[str(point.id)] = cast(list[float], vector)
        if any(i not in vectors for i in ids):
            raise ValueError("Missing indexed passage vector")
        return [vectors[i] for i in ids]


def _looks_like_heading(text: str) -> bool:
    return (
        len(text.split()) <= 5
        and not text.endswith((".", "!", "?", "؟"))
        and not any(c.isdigit() for c in text)
        and ":" not in text
        and not set(text.split()).intersection({"است", "هست", "نیست", "ندارد", "دارد"})
    )


class ClinicRanking:
    """Blend retrieval with remote scores or ranks without mutating gate scores."""

    def __init__(self, api: Reranker | None = None, *, allow_fallback: bool = False) -> None:
        self.api = api
        self.allow_fallback = allow_fallback
        self.blocked = False

    def _remote(self, query: str, candidates: list[RetrievalResult]) -> list[RetrievalResult]:
        if self.api is None or self.blocked or len(candidates) < 2:
            return candidates
        try:
            return self.api.rerank(query, candidates, len(candidates))
        except (httpx.HTTPError, APIError, ValueError) as exc:
            if not self.allow_fallback:
                raise
            if isinstance(exc, httpx.HTTPStatusError):
                self.blocked = exc.response.status_code in {401, 402, 403, 451}
            logging.getLogger(__name__).warning(
                "Remote reranking failed (%s). Keeping retrieval order.", type(exc).__name__
            )
            return candidates

    def rerank(
        self, query: str, results: list[RetrievalResult], limit: int = 5
    ) -> list[RetrievalResult]:
        if not results:
            return []
        terms = query_terms(query)
        candidates: list[RetrievalResult] = []
        keywords = set(terms) - {"کنم", "کنید"}
        seen: set[str] = set()
        for result in results:
            text = str(result.payload.get("content", "")).strip()
            words = document_terms(text)
            if text and text not in seen and has_evidence(terms, words, text):
                seen.add(text)
                candidates.append(replace(result, matched_terms=covered_terms(keywords, words)))
        if not candidates:
            return []

        # Omit a probable title only if a passage from the same source covers it.
        titles = {
            r.id for r in candidates if _looks_like_heading(str(r.payload["content"]).strip())
        }
        bodies = [r for r in candidates if r.id not in titles]
        candidates = [
            r
            for r in candidates
            if r.id not in titles
            or not any(
                r.matched_terms
                and r.payload.get("source_path", r.payload.get("source"))
                == body.payload.get("source_path", body.payload.get("source"))
                and r.matched_terms <= body.matched_terms
                for body in bodies
            )
        ]
        ranked = {r.id: r for r in self._remote(query, candidates)}
        # Jina v3 returns signed scores. Keep their relative gaps within this
        # query while preserving the raw values for diagnostics and replay.
        scores = [r.rerank_score for r in ranked.values() if r.rerank_score is not None]
        low, high = min(scores, default=0.0), max(scores, default=0.0)
        has_spread = not math.isclose(low, high, abs_tol=1e-8)
        scored: list[tuple[float, RetrievalResult]] = []
        for i, original in enumerate(candidates):
            item = ranked[original.id]
            prior = 2 / (2 + i)
            relevance = prior
            if item.llm_rank is not None:
                # An ordinal list supplies no calibrated relevance probabilities.
                relevance = 0.4 * prior + 0.6 * (2 / (1 + item.llm_rank))
            elif item.rerank_score is not None and has_spread:
                relative_score = (item.rerank_score - low) / (high - low)
                relevance = 0.7 * prior + 0.3 * relative_score
            scored.append((relevance * (0.35 if item.id in titles else 1.0), item))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        # Preserve margins: rank alone makes the MMR penalty depend on pool size.
        best = scored[0][0]
        return [replace(item, mmr_relevance=score / best) for score, item in scored[:limit]]


class ChatFallback:
    """Keep serving the indexed corpus when Jina is unreachable during chat."""

    def __init__(self, primary: RetrievalBackend, fallback: RetrievalBackend) -> None:
        self.primary = primary
        self.fallback = fallback
        self.blocked = False

    def retrieve(self, query: str, limit: int = 5) -> list[RetrievalResult]:
        if not self.blocked:
            try:
                return self.primary.retrieve(query, limit)
            except httpx.HTTPError as error:
                if isinstance(error, httpx.HTTPStatusError):
                    self.blocked = error.response.status_code in {401, 402, 403, 451}
                logging.getLogger(__name__).warning(
                    "Jina unavailable (%s). Using BM25 and indexed MMR.", type(error).__name__
                )
        # Keep the same sparse score threshold as hybrid retrieval.
        return [
            replace(r, hybrid_scores=HybridScores(0.0, r.score))
            for r in self.fallback.retrieve(query, limit)
        ]


@contextmanager
def jina_services(
    directory: Path, *, benchmark: bool = False, cached_only: bool = False
) -> Iterator[dict[str, RagService]]:
    if not cached_only and not settings.jina_api_key:
        raise ValueError("Set JINA_API_KEY in .env")
    index = clinic_index(directory)
    chunks = index.chunks
    digest = sha256()
    for chunk in chunks:
        digest.update(f"{chunk.id}:{chunk.content}\n".encode())
    name = f"{settings.qdrant_collection_name}_jina_v3_{digest.hexdigest()[:16]}"
    with httpx.Client(
        base_url="https://api.jina.ai/v1/",
        timeout=45,
        headers={"Authorization": f"Bearer {settings.jina_api_key}"},
    ) as client:
        api = Jina(client, benchmark)
        queries = Queries(api)
        store = QdrantVectorStore(name, settings.qdrant_path, include_vectors=True)
        try:
            exists = store.client.collection_exists(name)
            if not exists or store.client.count(name).count != len(chunks):
                if cached_only:
                    raise ValueError("No matching complete Jina index for these documents")
                vectors = api.embed([c.content for c in chunks])
                if not exists:
                    store.create_collection(len(vectors[0]))
                store.add(
                    vectors,
                    [
                        dict(
                            content=c.content,
                            source=c.metadata.file_name,
                            source_path=c.metadata.canonical_path,
                            chunk_index=c.chunk_index,
                            start_sentence_index=c.start_sentence_index,
                            end_sentence_index_exclusive=c.end_sentence_index_exclusive,
                        )
                        for c in chunks
                    ],
                )
            dense = Retriever(queries, store)
            sparse = SparseRetriever(index)
            hybrid = HybridRetriever(dense, sparse, ReciprocalRankFusion())
            mmr = MMRSelector(settings.jina_mmr_lambda)
            passages = StoredPassages(store, chunks)
            ranking = ClinicRanking(api, allow_fallback=not benchmark)
            backends: dict[str, RetrievalBackend] = {
                "bm25": sparse,
                "dense": dense,
                "hybrid_rrf": hybrid,
                "clinic": ClinicEvidence(hybrid),
                "hybrid_rank": RetrievalPipeline(hybrid, ClinicRanking()),
                "hybrid_mmr": RetrievalPipeline(hybrid, ClinicRanking(), passages, mmr),
                "rerank": RetrievalPipeline(hybrid, ranking),
                "mmr": RetrievalPipeline(hybrid, ranking, passages, mmr),
            }
            fallback = RetrievalPipeline(sparse, ClinicRanking(), passages, mmr)
            if cached_only:
                backends = {
                    "bm25": sparse,
                    "sparse_rank": RetrievalPipeline(sparse, ClinicRanking()),
                    "sparse_mmr": fallback,
                }
            elif not benchmark:
                stage = settings.jina_chat_stage
                if stage in {"llm_mmr", "adaptive_mmr"}:
                    provider: Reranker = LLMReranker(OpenAILLM.free_ranker())
                    if stage == "adaptive_mmr":
                        provider = AdaptiveReranker(api, provider, allow_fallback=True)
                    chat_ranking = ClinicRanking(provider, allow_fallback=True)
                    backends[stage] = RetrievalPipeline(hybrid, chat_ranking, passages, mmr)
                    if stage == "llm_mmr":
                        fallback = RetrievalPipeline(sparse, chat_ranking, passages, mmr)
                backends[stage] = ChatFallback(backends[stage], fallback)
            yield {
                key: RagService(
                    backend,
                    RetrievalQualityChecker(0.1 if key == "bm25" or cached_only else 0.5),
                    split_query=split_hours_and_detail,
                )
                for key, backend in backends.items()
            }
        finally:
            store.client.close()
