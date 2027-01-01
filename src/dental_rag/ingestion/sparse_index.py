from rank_bm25 import BM25Okapi, BM25Plus  # type: ignore[import-untyped]

from dental_rag.domain.models import (
    DocumentChunk,
)
from dental_rag.ingestion import clinic_terms


class SparseIndex:
    """
    In-memory BM25 index built from document chunks.
    """

    def __init__(
        self,
        chunks: list[DocumentChunk],
        *,
        positive_idf: bool = True,
    ) -> None:
        if not chunks:
            raise ValueError("chunks cannot be empty")

        self.chunks = chunks

        tokenized_documents = [clinic_terms.document_terms(chunk.content) for chunk in chunks]
        # Carry a services heading into the descriptions in the same document.
        service_docs = {
            chunk.metadata.source_path
            for chunk, words in zip(chunks, tokenized_documents, strict=True)
            if "خدمات" in words
        }
        for chunk, words in zip(chunks, tokenized_documents, strict=True):
            if chunk.metadata.source_path in service_docs and {"ارائه", "انجام"}.intersection(
                words
            ):
                words.append("خدمات")
        self.tokens = tokenized_documents
        if not any(tokenized_documents):
            raise ValueError("Documents contain no searchable words")

        if positive_idf:
            self.index = BM25Plus(tokenized_documents, delta=0)
        else:
            self.index = BM25Okapi(tokenized_documents)

    def search(
        self,
        query: str,
        limit: int = 5,
    ) -> list[tuple[DocumentChunk, float]]:
        if not query.strip():
            raise ValueError("query cannot be empty")

        if limit <= 0:
            raise ValueError("limit must be greater than zero")

        terms = clinic_terms.query_terms(query)
        if not terms:
            return []
        scores = self.index.get_scores(terms)

        ranked_indexes = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True,
        )

        matches = []
        for index in ranked_indexes:
            chunk = self.chunks[index]
            if scores[index] <= 0:
                break
            if not clinic_terms.has_evidence(terms, self.tokens[index], chunk.content):
                continue
            matches.append((chunk, float(scores[index])))
            if len(matches) == limit:
                break
        return matches
