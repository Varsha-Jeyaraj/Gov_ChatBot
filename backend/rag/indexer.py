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
DENSE_DIM = 1024  # bge-m3 native size; gemini-embedding-001 is MRL-truncated to match

_BGE_MODEL = None
_VALID_BACKENDS = ("gemini", "bge-m3", "hash-fallback")


def embedding_backend() -> str:
    """Selected embedding backend: 'gemini' (default), 'bge-m3' or 'hash-fallback' (offline tests)."""
    backend = os.getenv("EMBEDDING_BACKEND", "gemini").strip().lower()
    if backend not in _VALID_BACKENDS:
        raise RuntimeError(f"EMBEDDING_BACKEND={backend!r} must be one of {_VALID_BACKENDS}")
    return backend


def embedding_model_id() -> str:
    """Stable identifier stamped on every point so mixed-model collections are detected."""
    backend = embedding_backend()
    if backend == "gemini":
        return f"gemini:{os.getenv('GEMINI_EMBED_MODEL', 'gemini-embedding-2')}:{DENSE_DIM}"
    if backend == "bge-m3":
        return f"bge-m3:BAAI/bge-m3:{DENSE_DIM}"
    return f"hash-fallback:{DENSE_DIM}"


def collection_for_language(language: str) -> str:
    """Resolve the Qdrant collection name for a given ISO language code."""
    return COLLECTION_MAP.get(language.lower(), "civic_en")


def create_qdrant_client() -> QdrantClient:
    """Connect to Qdrant Cloud when QDRANT_URL is set, else use in-memory for tests."""
    url = os.getenv("QDRANT_URL")
    api_key = os.getenv("QDRANT_API_KEY")
    if url and "your-cluster-id" not in url:
        from urllib.parse import urlparse

        parsed = urlparse(url)
        # qdrant-client defaults to :6333 when the URL has no port; many campus/office networks
        # block it. Qdrant Cloud also serves HTTPS on 443, so use that unless a port is explicit.
        port = parsed.port or (443 if parsed.scheme == "https" else 6333)
        return QdrantClient(url=url, port=port, api_key=api_key, timeout=60.0)
    return QdrantClient(":memory:")


def _get_bge_m3_model():
    """Lazily load BAAI/bge-m3 (requires `pip install FlagEmbedding`)."""
    global _BGE_MODEL
    if _BGE_MODEL is None:
        try:
            from FlagEmbedding import BGEM3FlagModel
        except ImportError as exc:
            raise RuntimeError(
                "EMBEDDING_BACKEND=bge-m3 but FlagEmbedding is not installed (pip install FlagEmbedding)."
            ) from exc
        _BGE_MODEL = BGEM3FlagModel("BAAI/bge-m3", use_fp16=False)
    return _BGE_MODEL


def _l2_normalize(vec: List[float]) -> List[float]:
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _embed_gemini(texts: List[str], task: str) -> List[List[float]]:
    """Embed with gemini-embedding-001 truncated (MRL) to DENSE_DIM and re-normalized."""
    from google.genai import types

    from backend.rag.gemini_client import gemini_backend, get_genai_client, with_retry

    client = get_genai_client()
    model = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-2")
    config = types.EmbedContentConfig(
        task_type="RETRIEVAL_QUERY" if task == "query" else "RETRIEVAL_DOCUMENT",
        output_dimensionality=DENSE_DIM,
    )
    # Keep inputs under the 2048-token limit (Sinhala/Tamil are token-dense).
    clipped = [t[:6000] if t.strip() else " " for t in texts]

    def _call(batch: List[str]) -> List[List[float]]:
        resp = with_retry(
            lambda: client.models.embed_content(model=model, contents=batch, config=config)
        )
        return [_l2_normalize(list(e.values)) for e in resp.embeddings]

    # Only gemini-embedding-001 on AI Studio returns one vector per input in a batch. On Vertex it
    # takes one input per call, and multimodal models (gemini-embedding-2) MERGE a list of contents
    # into a single vector - so everything else is embedded one text per request, in parallel.
    if gemini_backend() == "vertex" or model != "gemini-embedding-001":
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=8) as pool:
            return [vecs[0] for vecs in pool.map(lambda t: _call([t]), clipped)]

    out: List[List[float]] = []
    for i in range(0, len(clipped), 100):
        out.extend(_call(clipped[i : i + 100]))
    return out


def _embed_hash_fallback(texts: List[str]) -> List[List[float]]:
    """Deterministic 1024-dim feature-hashed projection over char n-grams (offline tests only)."""
    vectors: List[List[float]] = []
    for text in texts:
        vec = [0.0] * DENSE_DIM
        sparse = char_ngram_sparse_vector(text)
        for bucket, weight in sparse.items():
            idx = bucket % DENSE_DIM
            sign = 1.0 if ((bucket >> 12) & 1) == 0 else -1.0
            vec[idx] += sign * weight
        vectors.append(_l2_normalize(vec))
    return vectors


def embed_dense(texts: List[str], task: str = "document") -> List[List[float]]:
    """Generate DENSE_DIM vectors. task='query' for search queries, 'document' for chunks.

    Raises if the configured backend is unavailable rather than silently writing
    incompatible fallback vectors into the shared Qdrant Cloud collections.
    """
    if not texts:
        return []
    backend = embedding_backend()
    if backend == "gemini":
        return _embed_gemini(texts, task)
    if backend == "bge-m3":
        out = _get_bge_m3_model().encode(texts, batch_size=16, max_length=2048)
        return [vec.tolist() for vec in out["dense_vecs"]]
    return _embed_hash_fallback(texts)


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

    def __init__(self, client: Optional[QdrantClient] = None, *, check_embedding_model: bool = True):
        self.client = client or create_qdrant_client()
        self.ensure_collections()
        if check_embedding_model:
            self.assert_embedding_model_matches()

    def assert_embedding_model_matches(self) -> None:
        """Refuse to mix embedding models in one collection (vectors would be meaningless)."""
        expected = embedding_model_id()
        for name in COLLECTION_MAP.values():
            points, _ = self.client.scroll(collection_name=name, limit=1, with_payload=["embedding_model"])
            if not points:
                continue
            found = (points[0].payload or {}).get("embedding_model", "unknown (pre-stamp)")
            if found != expected:
                raise RuntimeError(
                    f"Collection {name!r} holds vectors from {found!r} but EMBEDDING_BACKEND gives "
                    f"{expected!r}. Align EMBEDDING_BACKEND with your team, or rebuild with "
                    "`python -m pipeline.smoke_check --recreate-collections` then re-seed."
                )

    def recreate_collections(self) -> None:
        """DESTRUCTIVE: drop and recreate all language collections (e.g. after switching models)."""
        for name in COLLECTION_MAP.values():
            if self.client.collection_exists(name):
                self.client.delete_collection(name)
        self.ensure_collections()

    def collection_counts(self) -> Dict[str, int]:
        return {
            name: self.client.count(collection_name=name, exact=True).count
            for name in COLLECTION_MAP.values()
        }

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
            for field_name in ("status", "domain", "source_id", "language", "embedding_model"):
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
        model_id = embedding_model_id()
        for col_name, col_chunks in by_collection.items():
            dense_vecs = embed_dense([c.contextual_text for c in col_chunks], task="document")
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
                            "embedding_model": model_id,
                        },
                    )
                )
            for i in range(0, len(points), 64):  # keep request bodies small for Qdrant Cloud
                self.client.upsert(collection_name=col_name, points=points[i : i + 64])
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
