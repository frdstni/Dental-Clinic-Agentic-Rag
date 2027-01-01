from pathlib import Path

from dental_rag.application.rag_service import (
    RagService,
)
from dental_rag.config.settings import settings
from dental_rag.domain.models import DocumentChunk
from dental_rag.embeddings.openai_embedding import (
    OpenAIEmbeddingModel,
)
from dental_rag.ingestion.clinic_terms import split_hours_and_detail
from dental_rag.ingestion.loader import SUPPORTED_TEXT_EXTENSIONS, load_text_document
from dental_rag.ingestion.preprocessing import normalize_text
from dental_rag.ingestion.sentence_splitter import split_sentences
from dental_rag.ingestion.sparse_index import (
    SparseIndex,
)
from dental_rag.llm.openai_llm import (
    OpenAILLM,
)
from dental_rag.query_processing.analyzer import (
    QueryAnalyzer,
)
from dental_rag.query_processing.decomposer import (
    QueryDecomposer,
)
from dental_rag.query_processing.expansion import (
    QueryExpander,
)
from dental_rag.query_processing.pipeline import (
    QueryPipeline,
)
from dental_rag.query_processing.refiners.hyde import (
    HyDERefiner,
)
from dental_rag.reranking.cross_encoder import (
    CrossEncoderReranker,
)
from dental_rag.retrieval.base import (
    RetrievalBackend,
)
from dental_rag.retrieval.fusion import (
    ReciprocalRankFusion,
)
from dental_rag.retrieval.hybrid_retriever import (
    HybridRetriever,
)
from dental_rag.retrieval.mmr import (
    MMRSelector,
)
from dental_rag.retrieval.pipeline import (
    RetrievalPipeline,
)
from dental_rag.retrieval.quality_checker import (
    RetrievalQualityChecker,
)
from dental_rag.retrieval.retriever import (
    Retriever,
)
from dental_rag.retrieval.sparse_retriever import (
    SparseRetriever,
)
from dental_rag.usage import TokenUsage
from dental_rag.vector_store.qdrant_store import (
    QdrantVectorStore,
)


def clinic_index(directory: Path) -> SparseIndex:
    """Build a local lexical index directly from the clinic's text documents."""
    if not directory.is_dir():
        raise ValueError(f"Clinic document directory does not exist: {directory}")

    chunks: list[DocumentChunk] = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_TEXT_EXTENSIONS:
            continue
        document = load_text_document(path)
        content = normalize_text(document.content)
        if not content:
            continue
        chunks.extend(
            DocumentChunk(sentence, document.metadata, index, index, index + 1)
            for index, sentence in enumerate(split_sentences(content))
        )

    if not chunks:
        raise ValueError(f"No nonempty text or Markdown documents found in {directory}")
    return SparseIndex(chunks, positive_idf=True)


def create_bm25_rag_service(directory: Path) -> RagService:
    return RagService(
        retriever=SparseRetriever(clinic_index(directory)),
        quality_checker=RetrievalQualityChecker(minimum_score=0.1),
        split_query=split_hours_and_detail,
    )


def create_rag_service(
    sparse_index: SparseIndex | None = None,
    *,
    hybrid: bool | None = None,
    usage: TokenUsage | None = None,
    store: QdrantVectorStore | None = None,
) -> RagService:
    """
    Create fully configured RagService instance.
    """

    llm = OpenAILLM() if usage is None else OpenAILLM(usage=usage)

    refiner = HyDERefiner(
        llm=llm,
    )

    query_pipeline = QueryPipeline(
        analyzer=QueryAnalyzer(),
        expander=QueryExpander(),
        decomposer=QueryDecomposer(),
    )

    embedding_model = (
        OpenAIEmbeddingModel() if usage is None else OpenAIEmbeddingModel(usage=usage)
    )

    vector_store = store or QdrantVectorStore(
        collection_name=settings.qdrant_collection_name,
        path=settings.qdrant_path,
        include_vectors=settings.mmr_enabled,
    )
    use_hybrid = settings.hybrid_enabled if hybrid is None else hybrid
    if sparse_index is None and use_hybrid:
        try:
            sparse_index = SparseIndex(list(vector_store.indexed_chunks()))
        except Exception:
            if store is None:
                vector_store.client.close()
            raise

    dense_retriever = Retriever(
        embedding_model=embedding_model,
        vector_store=vector_store,
    )

    retriever: RetrievalBackend

    if sparse_index is not None:
        retriever = HybridRetriever(
            dense_retriever=dense_retriever,
            sparse_retriever=SparseRetriever(
                index=sparse_index,
            ),
            fusion=ReciprocalRankFusion(),
        )
    else:
        retriever = dense_retriever

    reranker = None
    mmr_selector = None

    if settings.reranker_enabled:
        reranker = CrossEncoderReranker(
            model_name=settings.reranker_model_name,
        )

    if settings.mmr_enabled:
        mmr_selector = MMRSelector(
            lambda_value=settings.mmr_lambda,
        )

    if (
        settings.reranker_enabled
        or settings.mmr_enabled
    ):
        retriever = RetrievalPipeline(
            retriever=retriever,
            reranker=reranker,
            embedding_model=embedding_model,
            mmr_selector=mmr_selector,
        )

    quality_checker = RetrievalQualityChecker()

    return RagService(
        retriever=retriever,
        quality_checker=quality_checker,
        query_pipeline=query_pipeline,
        refiner=refiner,
    )
