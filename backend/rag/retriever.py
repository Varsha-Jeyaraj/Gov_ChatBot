"""Sub-Agent 2: Language-routed Hybrid Search, Convex Combination, Rerank & Proxy-Pointer."""

from dataclasses import dataclass
import os
from typing import Dict, List, Optional

from qdrant_client import QdrantClient, models
from sqlalchemy.orm import Session

from backend.rag.db import ParentSectionModel
from backend.rag.indexer import build_sparse_vector, collection_for_language, embed_dense


@dataclass
class RetrievedSection:
    node_id: str
    source_id: str
    title: str
    department: str
    domain: str
    language: str
    breadcrumb: str
    full_markdown: str
    source_url: str
    effective_from: str
    status: str
    page_no: int
    score: float
    matched_snippet: str


def _min_max_normalize(scores: Dict[str, float]) -> Dict[str, float]:
    if not scores:
        return {}
    vals = list(scores.values())
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-9:
        return {k: 1.0 if v > 0 else 0.0 for k, v in scores.items()}
    return {k: (v - lo) / (hi - lo) for k, v in scores.items()}


def _rerank_candidates(query: str, docs: List[str], top_k: int = 8) -> List[tuple[int, float]]:
    """Cross-encoder reranking (FlagEmbedding BGE-reranker-v2-m3 or lexical-overlap fallback)."""
    if not docs:
        return []

    if os.getenv("EMBEDDING_BACKEND", "bge-m3").lower() == "bge-m3":
        try:
            from FlagEmbedding import FlagReranker

            reranker = FlagReranker("BAAI/bge-reranker-v2-m3", use_fp16=False)
            pairs = [[query, d] for d in docs]
            scores = reranker.compute_score(pairs, normalize=True)
            if isinstance(scores, float):
                scores = [scores]
            ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
            return ranked[:top_k]
        except Exception:
            pass

    # Deterministic fallback preserves input order with slight token-overlap boost
    q_tokens = set(query.lower().split())
    scored = []
    for idx, doc in enumerate(docs):
        d_tokens = set(doc.lower().split())
        overlap = len(q_tokens & d_tokens) / max(len(q_tokens), 1)
        scored.append((idx, overlap + 0.01 * (len(docs) - idx)))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


class HybridRetrieverAgent:
    """Sub-Agent 2: Queries language-isolated Qdrant Cloud stores and returns Proxy-Pointer sections."""

    def __init__(self, client: QdrantClient):
        self.client = client

    def _collections_for_query(self, primary_language: str) -> List[tuple[str, str]]:
        """Route EN -> civic_en (Main); SI -> civic_si + civic_en; TA -> civic_ta + civic_en."""
        lang = primary_language.lower()
        if lang == "si":
            return [("si", collection_for_language("si")), ("en", collection_for_language("en"))]
        if lang == "ta":
            return [("ta", collection_for_language("ta")), ("en", collection_for_language("en"))]
        return [("en", collection_for_language("en"))]

    def retrieve(
        self,
        db: Session,
        *,
        queries_by_lang: Dict[str, str],
        primary_language: str = "en",
        domain_filter: Optional[str] = None,
        status_filter: str = "active",
        alpha: float = 0.5,
        candidate_limit: int = 50,
        top_k: int = 8,
    ) -> tuple[List[RetrievedSection], str]:
        """Run Convex Combination (dense + char-BM25), cross-encoder rerank, and Proxy-Pointer fetch."""
        must_conditions = [
            models.FieldCondition(key="status", match=models.MatchValue(value=status_filter))
        ]
        if domain_filter and domain_filter != "general":
            must_conditions.append(
                models.FieldCondition(key="domain", match=models.MatchValue(value=domain_filter))
            )
        q_filter = models.Filter(must=must_conditions)

        merged_candidates: Dict[str, dict] = {}
        target_collections = self._collections_for_query(primary_language)

        for lang_code, col_name in target_collections:
            query_text = queries_by_lang.get(lang_code) or queries_by_lang.get("en") or ""
            if not query_text.strip():
                continue

            d_vec = embed_dense([query_text])[0]
            s_vec = build_sparse_vector(query_text)

            dense_hits = self.client.query_points(
                collection_name=col_name,
                query=d_vec,
                using="dense",
                query_filter=q_filter,
                limit=candidate_limit,
                with_payload=True,
            ).points

            sparse_hits = self.client.query_points(
                collection_name=col_name,
                query=s_vec,
                using="sparse",
                query_filter=q_filter,
                limit=candidate_limit,
                with_payload=True,
            ).points

            dense_scores = {str(p.id): float(p.score) for p in dense_hits}
            sparse_scores = {str(p.id): float(p.score) for p in sparse_hits}
            norm_dense = _min_max_normalize(dense_scores)
            norm_sparse = _min_max_normalize(sparse_scores)

            payload_by_id = {str(p.id): p.payload for p in dense_hits}
            for p in sparse_hits:
                payload_by_id.setdefault(str(p.id), p.payload)

            for pid, payload in payload_by_id.items():
                fused = alpha * norm_dense.get(pid, 0.0) + (1.0 - alpha) * norm_sparse.get(pid, 0.0)
                # Slight preference boost for native-language collection hits when matching SI/TA
                if lang_code == primary_language and primary_language in ("si", "ta"):
                    fused += 0.05
                if pid not in merged_candidates or fused > merged_candidates[pid]["fused_score"]:
                    merged_candidates[pid] = {"fused_score": fused, "payload": payload}

        # Fallback: if domain_filter was too restrictive, retry once across all domains
        if not merged_candidates and domain_filter and domain_filter != "general":
            return self.retrieve(
                db,
                queries_by_lang=queries_by_lang,
                primary_language=primary_language,
                domain_filter=None,
                status_filter=status_filter,
                alpha=alpha,
                candidate_limit=candidate_limit,
                top_k=top_k,
            )

        if not merged_candidates:
            return [], "insufficient_evidence"

        sorted_pool = sorted(
            merged_candidates.values(), key=lambda x: x["fused_score"], reverse=True
        )[:candidate_limit]

        primary_query = queries_by_lang.get(primary_language) or queries_by_lang.get("en", "")
        reranked = _rerank_candidates(
            primary_query,
            [item["payload"].get("raw_text", "") for item in sorted_pool],
            top_k=top_k * 2,
        )

        # Dereference Proxy-Pointer node_id -> full unbroken parent section
        seen_nodes = set()
        results: List[RetrievedSection] = []
        for idx, rerank_score in reranked:
            payload = sorted_pool[idx]["payload"]
            node_id = payload.get("node_id")
            if not node_id or node_id in seen_nodes:
                continue
            seen_nodes.add(node_id)

            parent = db.query(ParentSectionModel).filter(ParentSectionModel.node_id == node_id).first()
            full_md = parent.full_markdown if parent else payload.get("raw_text", "")
            dept = payload.get("breadcrumb", "Government of Sri Lanka").split(" > ")[0]

            results.append(
                RetrievedSection(
                    node_id=node_id,
                    source_id=payload.get("source_id", ""),
                    title=parent.title if parent else payload.get("breadcrumb", "Official Source"),
                    department=dept,
                    domain=payload.get("domain", "general"),
                    language=payload.get("language", "en"),
                    breadcrumb=payload.get("breadcrumb", ""),
                    full_markdown=full_md,
                    source_url=payload.get("source_url", ""),
                    effective_from=payload.get("effective_from", "2024-01-01"),
                    status=payload.get("status", "active"),
                    page_no=int(payload.get("page_no", 1)),
                    score=float(rerank_score),
                    matched_snippet=payload.get("raw_text", "")[:280],
                )
            )
            if len(results) >= top_k:
                break

        top_score = results[0].score if results else 0.0
        confidence = "high" if top_score >= 0.35 else ("medium" if results else "insufficient_evidence")
        return results, confidence
