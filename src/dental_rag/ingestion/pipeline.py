from typing import Protocol

from dental_rag.domain.models import (
    DocumentChunk,
    SourceDocument,
)
from dental_rag.embeddings.base import EmbeddingModel
from dental_rag.ingestion.sparse_index import SparseIndex
from dental_rag.ingestion.sparse_index_builder import (
    SparseIndexBuilder,
)
from dental_rag.vector_store.base import VectorStore


class Chunker(Protocol):
    def chunk(
        self,
        document: SourceDocument,
    ) -> list[DocumentChunk]:
        ...


class IngestionPipeline:
    def __init__(
        self,
        chunker: Chunker,
        embedding_model: EmbeddingModel,
        vector_store: VectorStore,
        sparse_index_builder: SparseIndexBuilder | None = None,
    ) -> None:
        self.chunker = chunker
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.sparse_index_builder = sparse_index_builder

        self.sparse_index: SparseIndex | None = None

    def run(
        self,
        document: SourceDocument,
    ) -> list[DocumentChunk]:
        chunks = self.chunker.chunk(document)

        chunk_texts = [
            chunk.content
            for chunk in chunks
        ]

        embeddings = self.embedding_model.embed(
            chunk_texts
        )
        if not chunks or len(embeddings) != len(chunks):
            raise ValueError("Expected one embedding per chunk in a nonempty document")

        payloads = [
            {
                "content": chunk.content,
                "source": chunk.metadata.file_name,
                "source_path": chunk.metadata.canonical_path,
                "chunk_index": chunk.chunk_index,
                "start_sentence_index": chunk.start_sentence_index,
                "end_sentence_index_exclusive": chunk.end_sentence_index_exclusive,
            }
            for chunk in chunks
        ]

        self.vector_store.add(vectors=embeddings, payloads=payloads)

        if self.sparse_index_builder is not None:
            previous = self.sparse_index.chunks if self.sparse_index is not None else []
            path = document.metadata.canonical_path
            retained = [c for c in previous if c.metadata.canonical_path != path]
            self.sparse_index = self.sparse_index_builder.build(retained + chunks)

        return chunks
