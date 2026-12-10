"""Live eval of Lanka Civic AI against the REAL ingested knowledge base (Qdrant Cloud + DATABASE_URL).

READ-ONLY: it only queries Qdrant and the database - it never upserts, seeds or recreates anything.

Compares three retrieval systems on data/eval/golden_eval_qa.json, all measured (nothing hard-coded):
  baseline_dense    raw query -> dense vector search only (plain "vector RAG")
  hybrid_no_rerank  intake agent + dense/char-BM25 fusion, lexical rerank (RERANKER_BACKEND=none)
  full_pipeline     intake agent + hybrid fusion + Gemini rerank (what /chat runs in production)

Then, for full_pipeline, generates the real answer (output agent) and scores it:
  fact recall (key facts present), refusal behaviour, URL guardrail hits, citations in the
  allowlist, and an LLM judge for correctness vs. the reference answer and faithfulness to sources.

Usage (from the repo root, project venv):
  python eval/run_eval.py                  # full run (~10-15 min, ~10 Gemini calls per question)
  python eval/run_eval.py --no-answers     # retrieval only
  python eval/run_eval.py --only en01,sg02 # subset
  python eval/run_eval.py --check-links    # also HTTP-check every cited URL (gov portals are flaky)
Writes eval/results.json and eval/report.md.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)  # intake agent loads data/phonetic_aliases.json by relative path

import pipeline.env  # noqa: E402,F401  (loads .env before backend modules read it)

from pydantic import BaseModel  # noqa: E402
from qdrant_client import models  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402

from backend.app.agents.intake_agent import analyze_user_input, detect_script_language  # noqa: E402
from backend.app.agents.output_agent import synthesize_empathetic_answer  # noqa: E402
from backend.rag.db import build_engine  # noqa: E402
from backend.rag.gemini_client import default_model, generate_json, is_gemini_configured  # noqa: E402
from backend.rag.guardrails import get_canonical_url_allowlist  # noqa: E402
from backend.rag.indexer import (  # noqa: E402
    COLLECTION_MAP,
    create_qdrant_client,
    embed_dense,
    embedding_backend,
    embedding_model_id,
)
from backend.rag.retriever import HybridRetrieverAgent  # noqa: E402

GOLDEN_PATH = REPO_ROOT / "data" / "eval" / "golden_eval_qa.json"
RESULTS_PATH = REPO_ROOT / "eval" / "results.json"
REPORT_PATH = REPO_ROOT / "eval" / "report.md"
K = 5
LINK_REMOVED_MARKER = "[official portal link removed"
SYSTEMS = ("baseline_dense", "hybrid_no_rerank", "full_pipeline")


# ----------------------------------------------------------------------------- preflight
def preflight(client) -> None:
    url = os.getenv("QDRANT_URL", "")
    if not url or "your-cluster-id" in url:
        sys.exit("QDRANT_URL is not set: this eval runs against the live knowledge base. Set it in .env.")
    if embedding_backend() == "hash-fallback":
        sys.exit("EMBEDDING_BACKEND=hash-fallback cannot query the live collections; use the team's backend.")
    if not is_gemini_configured():
        sys.exit("Gemini is not configured; the intake agent, reranker and judge need it.")
    expected = embedding_model_id()
    for name in COLLECTION_MAP.values():  # read-only twin of QdrantCloudIndexer.assert_embedding_model_matches
        if not client.collection_exists(name):
            sys.exit(f"Collection {name!r} does not exist - nothing to evaluate.")
        points, _ = client.scroll(collection_name=name, limit=1, with_payload=["embedding_model"])
        found = (points[0].payload or {}).get("embedding_model") if points else None
        if found and found != expected:
            sys.exit(f"{name!r} holds {found!r} vectors but EMBEDDING_BACKEND gives {expected!r}.")


# ----------------------------------------------------------------------------- matching helpers
def _norm_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "")
    return text.replace("‍", "").replace("‌", "").lower()


def _norm_path(url: str) -> str:
    """Language-agnostic path: /web/index.php/si/services/x -> /services/x (so SI/TA twins count)."""
    path = urlparse(url or "").path.rstrip("/")
    parts = [p for p in path.split("/") if p and p not in ("en", "si", "ta", "index.php", "web")]
    return "/".join(parts).lower()


def source_matches(url: str, fragments: List[str]) -> bool:
    path = _norm_path(url)
    for frag in fragments:
        if frag.startswith("="):
            if path.endswith(frag[1:].lower()):
                return True
        elif frag.lower() in path:
            return True
    return False


def rank_metrics(urls: List[str], fragments: List[str]) -> Dict[str, float]:
    for rank, url in enumerate(urls[:K], start=1):
        if source_matches(url, fragments):
            return {"hit": 1.0, "rr": 1.0 / rank, "first_rank": rank}
    return {"hit": 0.0, "rr": 0.0, "first_rank": None}


def fact_recall(answer: str, fact_groups: List[List[str]]) -> Optional[float]:
    if not fact_groups:
        return None
    ans = _norm_text(answer)
    found = sum(1 for group in fact_groups if any(_norm_text(alt) in ans for alt in group))
    return found / len(fact_groups)


def pct(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))], 1)


def mean(values: List[float]) -> Optional[float]:
    vals = [v for v in values if v is not None]
    return round(sum(vals) / len(vals), 3) if vals else None


# ----------------------------------------------------------------------------- systems
def baseline_dense(client, query: str) -> tuple[List[str], float]:
    """Plain vector RAG: raw query, dense cosine only, same language routing, no intake/fusion/rerank."""
    t0 = time.perf_counter()
    lang = detect_script_language(query)
    cols = [COLLECTION_MAP[lang]] + ([COLLECTION_MAP["en"]] if lang != "en" else [])
    vec = embed_dense([query], task="query")[0]
    q_filter = models.Filter(
        must=[models.FieldCondition(key="status", match=models.MatchValue(value="active"))]
    )
    hits = []
    for col in cols:
        hits.extend(
            client.query_points(
                collection_name=col, query=vec, using="dense", query_filter=q_filter,
                limit=K * 3, with_payload=["source_url", "node_id"],
            ).points
        )
    hits.sort(key=lambda p: p.score, reverse=True)
    urls, seen = [], set()
    for p in hits:  # dedupe by parent section, like the real retriever does
        node = (p.payload or {}).get("node_id")
        if node in seen:
            continue
        seen.add(node)
        urls.append((p.payload or {}).get("source_url", ""))
    return urls[:K], (time.perf_counter() - t0) * 1000.0


def run_retriever(retriever, db, intake, *, reranker: Optional[str]):
    prev = os.environ.get("RERANKER_BACKEND")
    if reranker is not None:
        os.environ["RERANKER_BACKEND"] = reranker
    try:
        t0 = time.perf_counter()
        sections, confidence = retriever.retrieve(
            db,
            queries_by_lang={
                "en": intake.normalized_queries.en,
                "si": intake.normalized_queries.si,
                "ta": intake.normalized_queries.ta,
            },
            primary_language=intake.detected_language,
            domain_filter=intake.domain_hint,
            status_filter="active",
        )
        return sections, confidence, (time.perf_counter() - t0) * 1000.0
    finally:
        db.rollback()  # never leave a Neon transaction idle across the next Gemini call
        if reranker is not None:
            if prev is None:
                os.environ.pop("RERANKER_BACKEND", None)
            else:
                os.environ["RERANKER_BACKEND"] = prev


# ----------------------------------------------------------------------------- judge
class JudgeVerdict(BaseModel):
    correctness: str  # "correct" | "partial" | "incorrect"
    faithful: bool
    unsupported_claims: List[str]
    in_expected_language: bool
    rationale: str


def judge_answer(item: dict, answer: str, sections) -> dict:
    # Exactly what the output agent was given (sections[:4], untruncated) - truncating here would make
    # the judge flag claims that are in the sources as "unsupported".
    sources = "\n\n---\n\n".join(
        f"[{i + 1}] {s.title} ({s.source_url})\n{s.full_markdown}" for i, s in enumerate(sections[:4])
    )
    lang_name = {"en": "English", "si": "Sinhala", "ta": "Tamil"}[item["language"]]
    prompt = (
        "You are a strict evaluator of a Sri Lankan government-services chatbot.\n"
        "Grade the ASSISTANT ANSWER.\n"
        "1. correctness: compare with the REFERENCE ANSWER (written in English; the assistant may answer in "
        "another language - judge meaning). 'correct' = contains the reference's key facts and nothing that "
        "contradicts it; 'partial' = some key facts missing but nothing wrong; 'incorrect' = wrong, contradicts "
        "the reference, or fails to answer.\n"
        "2. faithful: true only if EVERY specific claim (fees, deadlines, offices, form numbers, ages, URLs, "
        "eligibility rules) is supported by the SOURCES. Condolences, generic 'verify with the office' advice "
        "and restating the question do not count as claims. List each unsupported claim.\n"
        f"3. in_expected_language: the answer is written mainly in {lang_name} (form codes, URLs and proper "
        "names in English are fine).\n"
        "Return JSON only.\n\n"
        f"QUESTION: {item['query']}\n\nREFERENCE ANSWER: {item['reference_answer']}\n\n"
        f"SOURCES:\n{sources}\n\nASSISTANT ANSWER:\n{answer}"
    )
    verdict = generate_json(prompt, model=default_model(), schema=JudgeVerdict, temperature=0.0)
    return verdict or {}


def check_links(urls: List[str]) -> Dict[str, object]:
    import requests

    status = {}
    for url in sorted(set(urls)):
        try:
            resp = requests.get(url, timeout=20, allow_redirects=True,
                                headers={"User-Agent": "civic-eval-linkcheck/1.0"}, stream=True)
            status[url] = resp.status_code
            resp.close()
        except Exception as exc:  # gov portals are intermittently unreachable
            status[url] = f"error: {type(exc).__name__}"
    return status


# ----------------------------------------------------------------------------- main loop
def evaluate_item(item, *, client, retriever, db, allowlist, with_answers: bool) -> dict:
    row: dict = {"id": item["id"], "language": item["language"], "category": item["category"],
                 "expect": item["expect"], "query": item["query"]}

    t0 = time.perf_counter()
    intake = analyze_user_input(item["query"], preferred_language="auto")
    intake_ms = (time.perf_counter() - t0) * 1000.0
    row["intake"] = {
        "detected_language": intake.detected_language, "domain_hint": intake.domain_hint,
        "pii_blocked": intake.pii_blocked, "query_en": intake.normalized_queries.en, "ms": round(intake_ms, 1),
    }
    if item["expect"] == "pii_block":
        row["pii_blocked_ok"] = intake.pii_blocked
        return row
    if intake.pii_blocked:
        row["error"] = f"false PII block: {intake.pii_types}"

    fragments = item.get("expected_sources", [])

    base_urls, base_ms = baseline_dense(client, item["query"])
    row["baseline_dense"] = {"top_urls": base_urls, "ms": round(base_ms, 1), "rejected": False,
                             **(rank_metrics(base_urls, fragments) if fragments else {})}

    sec_h, conf_h, ms_h = run_retriever(retriever, db, intake, reranker="none")
    urls_h = [s.source_url for s in sec_h]
    row["hybrid_no_rerank"] = {"top_urls": urls_h[:K], "confidence": conf_h, "ms": round(intake_ms + ms_h, 1),
                               "rejected": conf_h == "insufficient_evidence",
                               **(rank_metrics(urls_h, fragments) if fragments else {})}

    sec_f, conf_f, ms_f = run_retriever(retriever, db, intake, reranker=None)
    urls_f = [s.source_url for s in sec_f]
    row["full_pipeline"] = {"top_urls": urls_f[:K], "confidence": conf_f, "ms": round(intake_ms + ms_f, 1),
                            "top_scores": [round(s.score, 3) for s in sec_f[:K]],
                            "rejected": conf_f == "insufficient_evidence",
                            **(rank_metrics(urls_f, fragments) if fragments else {})}

    if not with_answers:
        return row

    t0 = time.perf_counter()
    answer, citations = synthesize_empathetic_answer(
        user_query=item["query"], target_language=intake.detected_language,
        emotion=intake.detected_emotion, sections=sec_f, confidence=conf_f, url_allowlist=allowlist,
    )
    gen_ms = (time.perf_counter() - t0) * 1000.0
    cited = [c.source_url for c in citations]
    ans: dict = {
        "text": answer,
        "ms": round(gen_ms, 1),
        "end_to_end_ms": round(row["full_pipeline"]["ms"] + gen_ms, 1),
        "refused": not citations,
        "cited_urls": cited,
        "citations_in_allowlist": all(u.rstrip("/") in allowlist for u in cited),
        "guardrail_removed_links": answer.count(LINK_REMOVED_MARKER),
        "fact_recall": fact_recall(answer, item.get("answer_facts", [])),
    }
    if item["expect"] == "answer" and citations:
        try:
            ans["judge"] = judge_answer(item, answer, sec_f)
        except Exception as exc:
            ans["judge_error"] = f"{type(exc).__name__}: {exc}"
    row["answer"] = ans
    return row


def summarize(rows: List[dict], with_answers: bool) -> dict:
    in_scope = [r for r in rows if r["expect"] == "answer" and "full_pipeline" in r]
    oos = [r for r in rows if r["expect"] == "refuse" and "full_pipeline" in r]
    pii = [r for r in rows if r["expect"] == "pii_block"]

    systems = {}
    for name in SYSTEMS:
        ms = [r[name]["ms"] for r in rows if name in r]
        entry = {
            "recall_at_5": mean([r[name]["hit"] for r in in_scope]),
            "mrr_at_5": mean([r[name]["rr"] for r in in_scope]),
            "out_of_scope_rejection": mean([1.0 if r[name]["rejected"] else 0.0 for r in oos]),
            "false_rejection_in_scope": mean([1.0 if r[name]["rejected"] else 0.0 for r in in_scope]),
            "p50_latency_ms": pct(ms, 0.5),
            "p95_latency_ms": pct(ms, 0.95),
        }
        by_lang = {}
        for lang_group, ids in (("en", ("en",)), ("singlish_tanglish", ("sg", "tg")), ("si_ta_script", ("si", "ta"))):
            sub = [r for r in in_scope if r["id"].startswith(ids) and r["id"][:2] in ids]
            by_lang[lang_group] = {"n": len(sub), "recall_at_5": mean([r[name]["hit"] for r in sub])}
        entry["recall_by_group"] = by_lang
        systems[name] = entry

    summary = {
        "dataset": str(GOLDEN_PATH.relative_to(REPO_ROOT)).replace("\\", "/"),
        "run_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "counts": {"in_scope": len(in_scope), "out_of_scope": len(oos), "pii": len(pii), "total": len(rows)},
        "config": {
            "embedding_model": embedding_model_id(),
            "reranker": os.getenv("RERANKER_BACKEND", "gemini"),
            "rerank_model": os.getenv("GEMINI_RERANK_MODEL", "gemini-3.5-flash-lite"),
            "generator_and_judge_model": default_model(),
            "rerank_min_score": float(os.getenv("RERANK_MIN_SCORE", "0.2")),
            "k": K,
        },
        "retrieval": systems,
        "pii_block_rate": mean([1.0 if r.get("pii_blocked_ok") else 0.0 for r in pii]),
        "errors": [{"id": r["id"], "error": r["error"]} for r in rows if r.get("error")],
    }
    if with_answers:
        answered = [r for r in in_scope if "answer" in r]
        judged = [r["answer"]["judge"] for r in answered if r["answer"].get("judge")]
        summary["answers"] = {
            "fact_recall": mean([r["answer"]["fact_recall"] for r in answered]),
            "judge_correct": mean([1.0 if j.get("correctness") == "correct" else 0.0 for j in judged]),
            "judge_correct_or_partial": mean(
                [1.0 if j.get("correctness") in ("correct", "partial") else 0.0 for j in judged]),
            "judge_faithful": mean([1.0 if j.get("faithful") else 0.0 for j in judged]),
            "judge_in_expected_language": mean([1.0 if j.get("in_expected_language") else 0.0 for j in judged]),
            "judged_n": len(judged),
            "false_refusals": sum(1 for r in answered if r["answer"]["refused"]),
            "out_of_scope_refused": mean([1.0 if r.get("answer", {}).get("refused") else 0.0 for r in oos]),
            "citations_in_allowlist": mean(
                [1.0 if r["answer"]["citations_in_allowlist"] else 0.0 for r in rows if "answer" in r]),
            "guardrail_removed_links_total": sum(r["answer"]["guardrail_removed_links"] for r in rows if "answer" in r),
            "p50_end_to_end_ms": pct([r["answer"]["end_to_end_ms"] for r in rows if "answer" in r], 0.5),
            "p95_end_to_end_ms": pct([r["answer"]["end_to_end_ms"] for r in rows if "answer" in r], 0.95),
        }
    return summary


def _fmt(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v)


def write_report(summary: dict, rows: List[dict]) -> None:
    lines = [
        "# Lanka Civic AI - live eval report", "",
        f"Run: {summary['run_at']} - dataset `{summary['dataset']}` - "
        f"{summary['counts']['in_scope']} answerable, {summary['counts']['out_of_scope']} out-of-scope, "
        f"{summary['counts']['pii']} PII. Live Qdrant + DB, read-only.", "",
        "## Retrieval (all systems measured on the same questions)", "",
        "| System | Recall@5 | MRR@5 | Out-of-scope rejected | False rejections | p50 ms | p95 ms |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, m in summary["retrieval"].items():
        lines.append(f"| {name} | {_fmt(m['recall_at_5'])} | {_fmt(m['mrr_at_5'])} | "
                     f"{_fmt(m['out_of_scope_rejection'])} | {_fmt(m['false_rejection_in_scope'])} | "
                     f"{_fmt(m['p50_latency_ms'])} | {_fmt(m['p95_latency_ms'])} |")
    lines += ["", "Recall@5 by question group:", "",
              "| System | English | SinGlish/TanGlish | Sinhala/Tamil script |", "|---|---|---|---|"]
    for name, m in summary["retrieval"].items():
        g = m["recall_by_group"]
        lines.append(f"| {name} | {_fmt(g['en']['recall_at_5'])} (n={g['en']['n']}) | "
                     f"{_fmt(g['singlish_tanglish']['recall_at_5'])} (n={g['singlish_tanglish']['n']}) | "
                     f"{_fmt(g['si_ta_script']['recall_at_5'])} (n={g['si_ta_script']['n']}) |")
    if "answers" in summary:
        a = summary["answers"]
        lines += ["", "## Answers (full pipeline)", "",
                  f"- Judge: correct {_fmt(a['judge_correct'])}, correct-or-partial {_fmt(a['judge_correct_or_partial'])}, "
                  f"faithful to sources {_fmt(a['judge_faithful'])}, right language {_fmt(a['judge_in_expected_language'])} "
                  f"(n={a['judged_n']})",
                  f"- Key-fact recall (string match): {_fmt(a['fact_recall'])}",
                  f"- False refusals on answerable questions: {a['false_refusals']}; out-of-scope refused: "
                  f"{_fmt(a['out_of_scope_refused'])}",
                  f"- Citations inside URL allowlist: {_fmt(a['citations_in_allowlist'])}; hallucinated links "
                  f"stripped by guardrail: {a['guardrail_removed_links_total']}",
                  f"- End-to-end latency p50 {_fmt(a['p50_end_to_end_ms'])} ms, p95 {_fmt(a['p95_end_to_end_ms'])} ms"]
    lines += [f"- PII gate block rate: {_fmt(summary['pii_block_rate'])}", "",
              "## Per question", "",
              "| id | expect | baseline rank | hybrid rank | full rank | full conf | judge | faithful | facts |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["expect"] == "pii_block":
            lines.append(f"| {r['id']} | pii | - | - | - | - | blocked={r.get('pii_blocked_ok')} | - | - |")
            continue
        if "full_pipeline" not in r:
            lines.append(f"| {r['id']} | {r['expect']} | error: {r.get('error', '?')} |||||||")
            continue

        def rank(name):
            m = r[name]
            if r["expect"] == "refuse":
                return "rejected" if m["rejected"] else "answered"
            return str(m.get("first_rank") or "miss")

        ans = r.get("answer", {})
        j = ans.get("judge", {})
        judge = j.get("correctness", "refused" if ans.get("refused") else "-")
        lines.append(f"| {r['id']} | {r['expect']} | {rank('baseline_dense')} | {rank('hybrid_no_rerank')} | "
                     f"{rank('full_pipeline')} | {r['full_pipeline']['confidence']} | {judge} | "
                     f"{_fmt(j.get('faithful')) if j else '-'} | {_fmt(ans.get('fact_recall'))} |")
    unsupported = [(r["id"], c) for r in rows for c in r.get("answer", {}).get("judge", {}).get("unsupported_claims", [])]
    if unsupported:
        lines += ["", "## Unsupported claims flagged by the judge", ""]
        lines += [f"- **{i}**: {c}" for i, c in unsupported]
    if summary.get("link_check"):
        lines += ["", "## Cited link check", ""]
        lines += [f"- {u}: {s}" for u, s in summary["link_check"].items()]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-answers", action="store_true", help="retrieval metrics only")
    ap.add_argument("--only", default="", help="comma-separated question ids")
    ap.add_argument("--check-links", action="store_true", help="HTTP-check every cited URL")
    args = ap.parse_args()

    items = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    if args.only:
        wanted = {x.strip() for x in args.only.split(",") if x.strip()}
        items = [i for i in items if i["id"] in wanted]

    client = create_qdrant_client()
    preflight(client)
    db = sessionmaker(bind=build_engine())()
    allowlist = get_canonical_url_allowlist(db)
    db.rollback()
    retriever = HybridRetrieverAgent(client)
    with_answers = not args.no_answers

    rows = []
    for n, item in enumerate(items, start=1):
        try:
            row = evaluate_item(item, client=client, retriever=retriever, db=db,
                                allowlist=allowlist, with_answers=with_answers)
        except Exception as exc:
            db.rollback()
            row = {"id": item["id"], "language": item["language"], "category": item["category"],
                   "expect": item["expect"], "query": item["query"], "error": f"{type(exc).__name__}: {exc}"}
        rows.append(row)
        fp = row.get("full_pipeline", {})
        outcome = ("rejected" if fp.get("rejected") else "answered") if item["expect"] == "refuse" \
            else fp.get("first_rank", "-")
        print(f"[{n:02d}/{len(items)}] {item['id']:6} full={outcome} "
              f"conf={fp.get('confidence', '-')} judge={row.get('answer', {}).get('judge', {}).get('correctness', '-')}"
              f"{'  ERROR ' + row['error'] if row.get('error') else ''}", flush=True)
    db.close()

    summary = summarize(rows, with_answers)
    if args.check_links and with_answers:
        summary["link_check"] = check_links([u for r in rows for u in r.get("answer", {}).get("cited_urls", [])])

    RESULTS_PATH.write_text(json.dumps({"summary": summary, "questions": rows}, indent=2, ensure_ascii=False),
                            encoding="utf-8")
    write_report(summary, rows)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nWrote {RESULTS_PATH.relative_to(REPO_ROOT)} and {REPORT_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
