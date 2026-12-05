"""Qdrant Cloud indexer with language-isolated collections (EN Main, SI, TA) and dense+sparse vectors."""

import hashlib
import math
import os
from typing import Dict, List, Optional
import uuid

from qdrant_client import QdrantClient, models

from pipeline.chunker import ChildChunkRecord
from pipeline.normalizer_text import char_ngram_sparse_vector

COLLECTION_MAP: Dict[str, str] = {
    "en": "civic_en",  # Main English store
    "si": "civic_si",  # Isolated Sinhala store
    "ta": "civic_ta",  # Isolated Tamil store
}
DENSE_DIM = 1024  # BAAI/bge-m3 output dimensionality

_BGE_MODEL = None


def collection_for_language(language: str) -> str:
    """Resolve the Qdrant collection name for a given ISO language code."""
    return COLLECTION_MAP.get(language.lower(), "civic_en")


def create_qdrant_client() -> QdrantClient:
    """Connect to Qdrant Cloud when QDRANT_URL is set, else use in-memory for tests."""
    url = os.getenv("QDRANT_URL")
    api_key = os.getenv("QDRANT_API_KEY")
    if url and "your-cluster-id" not in url:
        return QdrantClient(url=url, api_key=api_key, timeout=30.0)
    return QdrantClient(":memory:")


def _get_bge_m3_model():
    """Lazily load BAAI/bge-m3 when EMBEDDING_BACKEND=bge-m3 and FlagEmbedding is available."""
    global _BGE_MODEL
    if _BGE_MODEL is not None:
        return _BGE_MODEL
    if os.getenv("EMBEDDING_BACKEND", "bge-m3").lower() != "bge-m3":
        return None
    try:
        from FlagEmbedding import BGEM3FlagModel

        _BGE_MODEL = BGEM3FlagModel("BAAI/bge-m3", use_fp16=False)
        return _BGE_MODEL
    except Exception:
        return None


def embed_dense(texts: List[str]) -> List[List[float]]:
    """Generate 1024-dim dense vectors using BGE-M3 or deterministic projection fallback."""
    model = _get_bge_m3_model()
    if model is not None:
        out = model.encode(texts, batch_size=16, max_length=2048)
        return [vec.tolist() for vec in out["dense_vecs"]]

    # Deterministic 1024-dim feature-hashed projection over char n-grams for offline tests
    vectors: List[List[float]] = []
    for text in texts:
        vec = [0.0] * DENSE_DIM
        sparse = char_ngram_sparse_vector(text)
        for bucket, weight in sparse.items():
            idx = bucket % DENSE_DIM
            sign = 1.0 if ((bucket >> 12) & 1) == 0 else -1.0
            vec[idx] += sign * weight
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        vectors.append([v / norm for v in vec])
    return vectors


def build_sparse_vector(text: str) -> models.SparseVector:
    """Convert text into Qdrant SparseVector over Unicode-safe character n-grams."""
    counts = char_ngram_sparse_vector(text)
    if not counts:
        return models.SparseVector(indices=[0], values=[0.0])
    indices = sorted(counts.keys())
    values = [float(counts[i]) for i in indices]
    return models.SparseVector(indices=indices, values=values)


class QdrantCloudIndexer:
    """Manages language-isolated collections and dual dense+sparse upserts in Qdrant Cloud."""

    def __init__(self, client: Optional[QdrantClient] = None):
        self.client = client or create_qdrant_client()
        self.ensure_collections()

    def ensure_collections(self) -> None:
        existing = {c.name for c in self.client.get_collections().collections}
        for name in COLLECTION_MAP.values():
            if name not in existing:
                self.client.create_collection(
                    collection_name=name,
                    vectors_config={
                        "dense": models.VectorParams(size=DENSE_DIM, distance=models.Distance.COSINE)
                    },
                    sparse_vectors_config={
                        "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
                    },
                )
            # Ensure payload indexes exist for fast temporal & domain filtering
            for field_name in ("status", "domain", "source_id", "language"):
                try:
                    self.client.create_payload_index(
                        collection_name=name,
                        field_name=field_name,
                        field_schema=models.PayloadSchemaType.KEYWORD,
                    )
                except Exception:
                    pass

    def upsert_chunks(self, chunks: List[ChildChunkRecord]) -> int:
        """Embed and upsert chunks into their language-specific Qdrant Cloud collection."""
        if not chunks:
            return 0

        by_collection: Dict[str, List[ChildChunkRecord]] = {}
        for chunk in chunks:
            col = collection_for_language(chunk.language)
            by_collection.setdefault(col, []).append(chunk)

        total = 0
        for col_name, col_chunks in by_collection.items():
            dense_vecs = embed_dense([c.contextual_text for c in col_chunks])
            points: List[models.PointStruct] = []
            for chunk, d_vec in zip(col_chunks, dense_vecs):
                point_uuid = str(uuid.uuid5(uuid.NAMESPACE_URL, chunk.chunk_id))
                s_vec = build_sparse_vector(chunk.contextual_text)
                points.append(
                    models.PointStruct(
                        id=point_uuid,
                        vector={"dense": d_vec, "sparse": s_vec},
                        payload={
                            "chunk_id": chunk.chunk_id,
                            "node_id": chunk.node_id,
                            "source_id": chunk.source_id,
                            "domain": chunk.domain,
                            "language": chunk.language,
                            "breadcrumb": chunk.breadcrumb,
                            "raw_text": chunk.raw_text,
                            "source_url": chunk.source_url,
                            "effective_from": chunk.effective_from,
                            "effective_to": None,
                            "superseded_by": None,
                            "status": chunk.status,
                            "page_no": chunk.page_no,
                        },
                    )
                )
            self.client.upsert(collection_name=col_name, points=points)
            total += len(points)
        return total

    def mark_source_superseded(
        self, source_id: str, language: str, effective_to: str, superseded_by: str
    ) -> None:
        """Mark prior vectors for a source as superseded while preserving audit history."""
        col_name = collection_for_language(language)
        self.client.set_payload(
            collection_name=col_name,
            payload={
                "status": "superseded",
                "effective_to": effective_to,
                "superseded_by": superseded_by,
            },
            points=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(key="source_id", match=models.MatchValue(value=source_id)),
                        models.FieldCondition(key="status", match=models.MatchValue(value="active")),
                    ]
                )
            ),
        )

    def delete_source_vectors(self, source_id: str, language: str) -> None:
        """Delete all vectors belonging to a removed source."""
        col_name = collection_for_language(language)
        self.client.delete(
            collection_name=col_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[models.FieldCondition(key="source_id", match=models.MatchValue(value=source_id))]
                )
            ),
        )
