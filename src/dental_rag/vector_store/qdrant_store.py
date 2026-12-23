from collections.abc import Iterator
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PointIdsList,
    PointStruct,
    Record,
    VectorParams,
)

from dental_rag.domain.models import DocumentChunk, DocumentMetadata, chunk_id
from dental_rag.vector_store.base import VectorStore


class QdrantVectorStore(VectorStore):
    """
    Qdrant implementation of vector storage.
    """

    def __init__(
        self,
        collection_name: str,
        path: Path = Path("qdrant_data"),
        *,
        include_vectors: bool = False,
    ) -> None:
        self.client = QdrantClient(path=str(path))

        self.collection_name = collection_name
        self.include_vectors = include_vectors

    def create_collection(
        self,
        vector_size: int,
    ) -> None:
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(
                size=vector_size,
                distance=Distance.COSINE,
            ),
        )

    def add(
        self,
        vectors: list[list[float]],
        payloads: list[dict[str, object]],
    ) -> None:

        if not vectors and not payloads:
            return

        points = []
        for index, (vector, payload) in enumerate(zip(vectors, payloads, strict=True)):
            path = payload.get("source_path")
            position = payload.get("chunk_index")
            point_id: int | str = index
            if isinstance(path, str) and isinstance(position, int):
                point_id = chunk_id(path, position)
            points.append(PointStruct(id=point_id, vector=vector, payload=payload))

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
        )

    def _records(self) -> Iterator[Record]:
        offset = None
        while True:
            records, offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=128,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            yield from records
            if offset is None:
                break

    def _managed_records(self, *, strict: bool) -> Iterator[tuple[str, DocumentChunk]]:
        """Read only points created with the clinic's stable chunk ID scheme."""
        for record in self._records():
            payload = record.payload or {}
            path = payload.get("source_path")
            index = payload.get("chunk_index")
            content = payload.get("content")
            if (
                not isinstance(path, str)
                or not Path(path).is_absolute()
                or ".." in Path(path).parts
                or not isinstance(index, int)
                or index < 0
                or not isinstance(content, str)
                or not content.strip()
                or record.id != chunk_id(path, index)
            ):
                if strict:
                    raise ValueError("Hybrid retrieval needs a collection with stable clinic IDs")
                continue
            # Older collections do not store sentence spans.
            yield str(record.id), DocumentChunk(
                content,
                DocumentMetadata(Path(path)),
                index,
                payload.get("start_sentence_index", index),
                payload.get("end_sentence_index_exclusive", index + 1),
            )

    def indexed_chunks(self) -> Iterator[DocumentChunk]:
        for point_id, chunk in self._managed_records(strict=True):
            if chunk.id != point_id:
                raise ValueError("Indexed path changed. Reindex documents before hybrid retrieval.")
            yield chunk

    def prune_directory(self, directory: Path, active_ids: set[str]) -> int:
        """Remove stale managed points only after a successful nonempty directory scan."""
        if not active_ids:
            raise ValueError("Refusing to prune from an empty index")
        root = directory.resolve(strict=True)
        # Use the stored IDs even if an old file has since become a symlink.
        managed = {
            point_id
            for point_id, chunk in self._managed_records(strict=False)
            if chunk.metadata.source_path.is_relative_to(root)
        }
        if not active_ids.issubset(managed):
            raise ValueError("Incomplete index for this directory. Skipping cleanup.")
        stale = managed - active_ids
        if stale:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=PointIdsList(points=[*stale]),
                wait=True,
            )
        return len(stale)

    def search(
        self,
        vector: list[float],
        limit: int,
    ) -> list[dict[str, Any]]:
        results = self.client.query_points(
            collection_name=self.collection_name,
            query=vector,
            limit=limit,
            with_vectors=self.include_vectors,
        )

        return [
            {
                "id": result.id,
                "score": result.score,
                "payload": result.payload or {},
                **({"vector": result.vector} if self.include_vectors else {}),
            }
            for result in results.points
        ]
