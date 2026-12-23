from argparse import ArgumentParser
from pathlib import Path

from dental_rag.config.settings import settings
from dental_rag.embeddings.openai_embedding import OpenAIEmbeddingModel
from dental_rag.ingestion.loader import SUPPORTED_TEXT_EXTENSIONS, load_text_document
from dental_rag.ingestion.pipeline import IngestionPipeline
from dental_rag.ingestion.preprocessing import preprocess_document
from dental_rag.ingestion.semantic_chunker import SemanticChunker
from dental_rag.vector_store.qdrant_store import QdrantVectorStore


def _raise_scan_error(error: OSError) -> None:
    raise error


def main() -> None:
    parser = ArgumentParser(description="Index a directory of clinic documents.")
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if not args.directory.is_dir():
        parser.error("Provide an existing directory.")

    directory = args.directory.resolve(strict=True)
    paths = sorted(
        root / name
        for root, _, names in directory.walk(on_error=_raise_scan_error)
        for name in names
        if Path(name).suffix.lower() in SUPPORTED_TEXT_EXTENSIONS
        and (root / name).resolve(strict=True).is_relative_to(directory)
    )
    if not paths:
        parser.error("No .txt or .md documents found.")
    if not settings.openai_api_key:
        parser.error("Set OPENAI_API_KEY before indexing documents.")

    documents = [preprocess_document(load_text_document(path)) for path in paths]
    embedding_model = OpenAIEmbeddingModel()
    store = QdrantVectorStore(settings.qdrant_collection_name, path=settings.qdrant_path)
    try:
        if not store.client.collection_exists(store.collection_name):
            vector = embedding_model.embed(["clinic document"])[0]
            store.create_collection(vector_size=len(vector))

        pipeline = IngestionPipeline(
            chunker=SemanticChunker(embedding_model, breakpoint_percentile=90),
            embedding_model=embedding_model,
            vector_store=store,
        )
        active_ids = {chunk.id for document in documents for chunk in pipeline.run(document)}
        removed = store.prune_directory(directory, active_ids)
    finally:
        store.client.close()

    print(f"Indexed {len(documents)} documents and {len(active_ids)} chunks. Removed {removed}.")
