"""Sub-Agent 2: Language-routed Hybrid Search, Convex Combination, Rerank & Proxy-Pointer."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import zip_longest
import logging
import os
from typing import Dict, List, Optional

from qdrant_client import QdrantClient, models
from sqlalchemy.orm import Session

from backend.rag.db import ParentSectionModel
from backend.rag.indexer import build_sparse_vector, collection_for_language, embed_dense

logger = logging.getLogger(__name__)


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


_BGE_RERANKER = None


def reranker_backend() -> str:
    """RERANKER_BACKEND: 'gemini' (default), 'bge', 'cohere' or 'none' (lexical fallback)."""
    if os.getenv("EMBEDDING_BACKEND", "gemini").lower() == "hash-fallback":
        default = "none"  # offline tests / CI never call external rerankers
    else:
        default = "gemini"
    return os.getenv("RERANKER_BACKEND", default).strip().lower()


def _rerank_gemini(query: str, docs: List[str]) -> List[float]:
    """Pointwise relevance scores (0-1) for every passage from one Gemini Flash-Lite call."""
    from pydantic import BaseModel

    from backend.rag.gemini_client import generate_json

    class PassageScore(BaseModel):
        index: int
        score: float

    passages = "\n\n".join(f"[{i}] {d[:900]}" for i, d in enumerate(docs))
    prompt = (
        "You are the relevance judge for a Sri Lankan government-services assistant.\n"
        "Score how directly each passage helps answer the citizen's query, from 0.0 (irrelevant) "
        "to 1.0 (directly answers it). Passages and queries may be English, Sinhala, Tamil, "
        "SinGlish or TanGlish; judge meaning across languages. Exact matches on form codes "
        "(e.g. B33, CR2), fees, deadlines, offices and procedural steps matter most. "
        "Navigation menus, link lists and boilerplate score below 0.1.\n"
        "Return a JSON array with one {index, score} object for EVERY passage.\n\n"
        f"QUERY: {query}\n\nPASSAGES:\n{passages}"
    )
    parsed = generate_json(
        prompt,
        model=os.getenv("GEMINI_RERANK_MODEL", "gemini-3.5-flash-lite"),
        schema=list[PassageScore],
        thinking_budget=0,
    )
    scores = [0.0] * len(docs)
    for item in parsed or []:
        idx = int(item.get("index", -1))
        if 0 <= idx < len(docs):
            scores[idx] = max(0.0, min(1.0, float(item.get("score", 0.0))))
    return scores


def _rerank_bge(query: str, docs: List[str]) -> List[float]:
    global _BGE_RERANKER
    if _BGE_RERANKER is None:
        from FlagEmbedding import FlagReranker

        _BGE_RERANKER = FlagReranker("BAAI/bge-reranker-v2-m3", use_fp16=False)
    scores = _BGE_RERANKER.compute_score([[query, d] for d in docs], normalize=True)
    return [scores] if isinstance(scores, float) else list(scores)


def _rerank_cohere(query: str, docs: List[str]) -> List[float]:
    import httpx

    resp = httpx.post(
        "https://api.cohere.com/v2/rerank",
        headers={"Authorization": f"Bearer {os.environ['COHERE_API_KEY']}"},
        json={
            "model": os.getenv("COHERE_RERANK_MODEL", "rerank-v3.5"),
            "query": query,
            "documents": docs,
        },
        timeout=30.0,
    )
    resp.raise_for_status()
    scores = [0.0] * len(docs)
    for r in resp.json()["results"]:
        scores[r["index"]] = float(r["relevance_score"])
    return scores


def _rerank_lexical(query: str, docs: List[str]) -> List[float]:
    """Deterministic fallback: token overlap with a slight boost preserving fused order."""
    q_tokens = set(query.lower().split())
    out = []
    for idx, doc in enumerate(docs):
        d_tokens = set(doc.lower().split())
        overlap = len(q_tokens & d_tokens) / max(len(q_tokens), 1)
        out.append(overlap + 0.01 * (len(docs) - idx))
    return out


def _rerank_candidates(
    query: str, docs: List[str], top_k: int = 8
) -> tuple[List[tuple[int, float]], bool]:
    """Rerank fused candidates (docs arrive in fused-score order).

    Returns ((index, score) pairs, used_model) - used_model is False when the lexical fallback
    produced the scores, whose scale is not a calibrated 0-1 relevance probability.
    """
    if not docs:
        return [], False

    backend = reranker_backend()
    pool = int(os.getenv("RERANK_POOL", "30"))
    head = docs[:pool]
    scores: Optional[List[float]] = None
    try:
        if backend == "gemini":
            scores = _rerank_gemini(query, head)
        elif backend == "bge":
            scores = _rerank_bge(query, head)
        elif backend == "cohere" and os.getenv("COHERE_API_KEY"):
            scores = _rerank_cohere(query, head)
    except Exception as exc:  # never fail a citizen query because the reranker is down
        logger.warning("Reranker %s failed, using lexical fallback: %s", backend, exc)
        scores = None
    used_model = scores is not None
    if scores is None:
        scores = _rerank_lexical(query, head)

    # Tiny fused-rank tie-breaker keeps hybrid order among equally-scored passages.
    ranked = sorted(
        ((i, s + 1e-4 * (len(head) - i) / len(head)) for i, s in enumerate(scores)),
        key=lambda x: x[1],
        reverse=True,
    )
    return ranked[:top_k], used_model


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

    def retrieve_needs(
        self, db: Session, *, needs: List[Dict[str, Optional[str]]], primary_language: str, top_k: int = 8
    ) -> tuple[List[RetrievedSection], str]:
        """Search each separate need on its own and interleave the results.

        A single query for "register the death, and she was a pensioner" ranks one topic above the
        other; interleaving guarantees every need that has sources a place among the top sections.
        """
        bind = db.get_bind()

        def search(need: Dict[str, Optional[str]]) -> tuple[List[RetrievedSection], str]:
            with Session(bind=bind, future=True) as own_db:  # sessions are not thread-safe
                return self.retrieve(
                    own_db,
                    queries_by_lang={k: need.get(k) or "" for k in ("en", "si", "ta")},
                    primary_language=primary_language,
                    domain_filter=need.get("domain"),
                )

        with ThreadPoolExecutor(max_workers=len(needs)) as pool:
            found = list(pool.map(search, needs))

        merged: Dict[str, RetrievedSection] = {}
        for rank in zip_longest(*(sections for sections, _ in found)):
            for sec in rank:
                if sec is not None:
                    merged.setdefault(sec.node_id, sec)
        levels = {conf for _, conf in found}
        best = next(c for c in ("high", "medium", "insufficient_evidence") if c in levels)
        return list(merged.values())[:top_k], best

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

            d_vec = embed_dense([query_text], task="query")[0]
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
        reranked, used_model = _rerank_candidates(
            primary_query,
            [item["payload"].get("raw_text", "") for item in sorted_pool],
            top_k=top_k * 2,
        )

        # Dereference Proxy-Pointer node_id -> full unbroken parent section
        seen_nodes = set()
        results: List[RetrievedSection] = []
        # Calibrated model rerankers (0-1 relevance) let us drop off-topic passages outright, so an
        # out-of-scope question ("renew my passport") yields insufficient_evidence, not noise.
        min_score = float(os.getenv("RERANK_MIN_SCORE", "0.2")) if used_model else float("-inf")
        # One round-trip for all parent sections (Neon may be far away; N+1 queries add seconds).
        wanted = {sorted_pool[i]["payload"].get("node_id") for i, sc in reranked if sc >= min_score}
        wanted.discard(None)
        parents_by_node = {
            p.node_id: p
            for p in db.query(ParentSectionModel).filter(ParentSectionModel.node_id.in_(wanted)).all()
        } if wanted else {}
        for idx, rerank_score in reranked:
            if rerank_score < min_score:
                continue
            payload = sorted_pool[idx]["payload"]
            node_id = payload.get("node_id")
            if not node_id or node_id in seen_nodes:
                continue
            seen_nodes.add(node_id)

            parent = parents_by_node.get(node_id)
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
        if not results:
            confidence = "insufficient_evidence"
        elif used_model:
            confidence = "high" if top_score >= 0.6 else "medium"
        else:
            confidence = "high" if top_score >= 0.35 else "medium"
        return results, confidence
