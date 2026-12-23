import sys
from pathlib import Path
from unittest.mock import Mock
from uuid import NAMESPACE_URL, uuid5

import pytest

from dental_rag.application import factory
from dental_rag.config.settings import settings
from dental_rag.domain.models import DocumentChunk, DocumentMetadata, SourceDocument, chunk_id
from dental_rag.ingestion import cli
from dental_rag.ingestion.pipeline import IngestionPipeline
from dental_rag.ingestion.sparse_index_builder import SparseIndexBuilder
from dental_rag.retrieval.fusion import ReciprocalRankFusion
from dental_rag.retrieval.mmr import MMRSelector
from dental_rag.retrieval.models import RetrievalResult
from dental_rag.retrieval.pipeline import RetrievalPipeline
from dental_rag.retrieval.retriever import Retriever
from dental_rag.vector_store.qdrant_store import QdrantVectorStore


class Embeddings:
    def embed(self, texts: list[str]) -> list[list[float]]:
        if "fail" in texts:
            raise RuntimeError("embedding error")
        return [[0.0, 1.0] if t == "unknown" else [1.0, 0.0] for t in texts]


class Lines:
    def chunk(self, document: SourceDocument) -> list[DocumentChunk]:
        return [
            DocumentChunk(text, document.metadata, i, i, i + 1)
            for i, text in enumerate(document.content.splitlines())
        ]


@pytest.fixture
def docs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "clinic"
    root.mkdir()
    monkeypatch.setattr(settings, "qdrant_path", tmp_path / "db")
    monkeypatch.setattr(settings, "qdrant_collection_name", "test")
    monkeypatch.setattr(settings, "openai_api_key", "fake")
    monkeypatch.setattr(cli, "OpenAIEmbeddingModel", Embeddings)
    monkeypatch.setattr(cli, "SemanticChunker", lambda *args, **kwargs: Lines())
    monkeypatch.setattr(sys, "argv", ["dental-rag-index", str(root)])
    return root


def snapshot() -> list[str]:
    store = QdrantVectorStore("test", settings.qdrant_path)
    try:
        return sorted(chunk.content for chunk in store.indexed_chunks())
    finally:
        store.client.close()


def test_sync_shortened_removed_and_unrelated_documents(docs: Path) -> None:
    other = docs.parent / "other"
    other.mkdir()
    (other / "clinic.txt").write_text("outside")
    sys.argv[1] = str(other)
    cli.main()
    sys.argv[1] = str(docs)
    (docs / "clinic.txt").write_text("first\nsecond")
    (docs / "old.md").write_text("obsolete")
    cli.main()
    assert snapshot() == ["first", "obsolete", "outside", "second"]
    (docs / "clinic.txt").write_text("updated")
    (docs / "old.md").unlink()
    cli.main()
    cli.main()
    assert snapshot() == ["outside", "updated"]


def test_failed_or_empty_scan_does_not_prune(docs: Path) -> None:
    original = docs / "old.txt"
    original.write_text("original")
    cli.main()
    original.unlink()
    with pytest.raises(SystemExit):
        cli.main()
    (docs / "new.txt").write_text("fail")
    with pytest.raises(RuntimeError, match="embedding error"):
        cli.main()
    assert snapshot() == ["original"]


def test_hybrid_uses_persisted_chunks_and_original_scores(
    docs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = docs / "hours.txt"
    path.write_text("weekend hours")
    cli.main()
    monkeypatch.setattr(settings, "reranker_enabled", False)
    monkeypatch.setattr(settings, "mmr_enabled", False)
    monkeypatch.setattr(settings, "hybrid_enabled", True)
    monkeypatch.setattr(factory, "OpenAILLM", Mock)
    monkeypatch.setattr(factory, "OpenAIEmbeddingModel", Embeddings)
    service = factory.create_rag_service()
    try:
        result = service.retrieve_with_quality("weekend hours")
        assert result.quality.passed
        assert len(result.results) == 1
        match = result.results[0]
        assert match.id == str(uuid5(NAMESPACE_URL, f"{path.resolve().as_posix()}#0"))
        assert match.score == pytest.approx(2 / 61)
        assert not service.retrieve_with_quality("unknown").quality.passed
    finally:
        service.retriever.dense_retriever.vector_store.client.close()


def test_sparse_index_retains_documents_and_replaces_previous_version(docs: Path) -> None:
    pipeline = IngestionPipeline(Lines(), Embeddings(), Mock(), SparseIndexBuilder())
    first = DocumentMetadata(docs / "a" / "hours.txt")
    second = DocumentMetadata(docs / "b" / "hours.txt")
    pipeline.run(SourceDocument("obsolete", first))
    pipeline.run(SourceDocument("weekend", second))
    pipeline.run(SourceDocument("weekday", first))
    index = pipeline.sparse_index
    assert index is not None
    assert len({chunk.id for chunk in index.chunks}) == 2
    assert index.search("weekend") and index.search("weekday")
    assert index.search("obsolete") == []


def test_duplicate_within_one_ranking_does_not_get_two_votes() -> None:
    item = RetrievalResult("one", 0.9, {"content": "info"})
    results = ReciprocalRankFusion().fuse([[item, item], [item]])
    assert results[0].score == pytest.approx(2 / 61)


def test_mmr_reuses_query_and_stored_document_embeddings(docs: Path) -> None:
    (docs / "info.txt").write_text("first\nsecond\nthird")
    cli.main()
    store = QdrantVectorStore("test", settings.qdrant_path, include_vectors=True)
    try:
        model = Mock(wraps=Embeddings())
        selector = Mock(wraps=MMRSelector(lambda_value=0.5))
        pipeline = RetrievalPipeline(
            Retriever(model, store), embedding_model=model, mmr_selector=selector
        )
        assert len(pipeline.retrieve("query", limit=1)) == 1
        model.embed.assert_called_once_with(["query"])
        assert len(selector.select.call_args.kwargs["documents"]) == 2
    finally:
        store.client.close()


def test_cleanup_scans_all_pages_and_preserves_unmanaged_records(docs: Path) -> None:
    path = (docs / "info.txt").resolve().as_posix()
    store = QdrantVectorStore("test", settings.qdrant_path)
    try:
        store.create_collection(2)
        store.add(
            [[1.0, 0.0] for _ in range(140)],
            [{"source_path": path, "chunk_index": i, "content": "old"} for i in range(140)],
        )
        store.add([[1.0, 0.0]], [{"content": "unmanaged"}])
        with pytest.raises(ValueError, match="Incomplete index"):
            store.prune_directory(docs, {chunk_id(path, 141)})
        assert store.prune_directory(docs, {chunk_id(path, 0)}) == 139
        assert store.client.count("test").count == 2
        assert len(store.client.retrieve("test", ids=[0, chunk_id(path, 0)])) == 2
    finally:
        store.client.close()
