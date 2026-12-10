"""Data-driven registry of civic service domains (death, birth, marriage, passports, ...).

Every agent reads domain knowledge from here instead of hardcoding it, so adding a new service is
data-only:

* **Knowledge** - add sources (data/sources.csv or the admin UI) with a ``domain`` value. The
  retriever answers from them straight away, even if no pack exists for that domain.
* **Routing, checklist & document checks** - add a *domain pack*: a JSON file in
  ``data/workflows/`` (codebase) or one uploaded through ``PUT /api/v1/admin/workflows/{id}``
  (stored in the DB; a DB pack overrides a file pack with the same id).

Pack fields (all optional except ``workflow_id`` / ``workflow_title``):
  domain, description, starter_prompt, trigger_keywords, context_keywords,
  triage_question{en,si,ta}, quick_replies, pathways{...}, default_pathway,
  documents[{doc_type, label, cues, infer_pathway, missing_field_rules[{pattern, label}]}]
A pack without ``pathways`` only routes queries (no checklist).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import re
import threading
import time
from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

_LOGGER = logging.getLogger(__name__)

DEFAULT_WORKFLOWS_DIR = Path("data/workflows")
_DB_REFRESH_SECONDS = 60
_GENERIC_DOMAINS = {"general", ""}
# Domain-id tokens too generic to route on (e.g. "birth_registration" -> only "birth" counts)
_ID_TOKEN_STOPWORDS = {
    "process", "processes", "service", "services", "registration", "general", "application",
    "certificate", "certificates", "renewal", "info", "information", "guide",
}


# --------------------------------------------------------------------------- pack schema
class MissingFieldRule(BaseModel):
    pattern: str
    label: str

    @field_validator("pattern")
    @classmethod
    def _compiles(cls, v: str) -> str:
        try:
            re.compile(v)
        except re.error as exc:
            raise ValueError(f"invalid regex {v!r}: {exc}") from exc
        return v


class DocumentSpec(BaseModel):
    model_config = ConfigDict(extra="allow")

    doc_type: str = Field(pattern=r"^[A-Z0-9_]+$")
    label: Optional[str] = None
    cues: List[str] = Field(default_factory=list)
    infer_pathway: Optional[str] = None
    missing_field_rules: List[MissingFieldRule] = Field(default_factory=list)


class StepSpec(BaseModel):
    model_config = ConfigDict(extra="allow")

    step_id: str
    title: str
    description: str
    deadline_badge: Optional[str] = None
    required_docs: List[str] = Field(default_factory=list)
    strike_doc_types: List[str] = Field(default_factory=list)
    strike_keywords: List[str] = Field(default_factory=list)


class PathwaySpec(BaseModel):
    model_config = ConfigDict(extra="allow")

    pathway_id: str
    pathway_label: str
    detect_keywords: List[str] = Field(default_factory=list)
    steps: List[StepSpec] = Field(default_factory=list)


class DomainPack(BaseModel):
    model_config = ConfigDict(extra="allow")

    workflow_id: str = Field(pattern=r"^[a-z0-9_]+$")
    workflow_title: str
    domain: Optional[str] = None
    description: Optional[str] = None
    starter_prompt: Optional[str] = None
    trigger_keywords: List[str] = Field(default_factory=list)
    context_keywords: List[str] = Field(default_factory=list)
    triage_question: Dict[str, str] = Field(default_factory=dict)
    quick_replies: List[str] = Field(default_factory=list)
    pathways: Dict[str, PathwaySpec] = Field(default_factory=dict)
    default_pathway: Optional[str] = None
    documents: List[DocumentSpec] = Field(default_factory=list)

    @model_validator(mode="after")
    def _consistent(self) -> "DomainPack":
        if not self.domain:
            self.domain = self.workflow_id
        if self.pathways and not self.triage_question.get("en"):
            raise ValueError("packs with pathways need triage_question.en")
        for key, p in self.pathways.items():
            if p.pathway_id != key:
                raise ValueError(f"pathway key {key!r} != pathway_id {p.pathway_id!r}")
        refs = [self.default_pathway] + [d.infer_pathway for d in self.documents]
        for ref in refs:
            if ref and ref not in self.pathways:
                raise ValueError(f"pathway {ref!r} referenced but not defined")
        return self


def validate_pack(data: dict) -> dict:
    """Validate a pack and return it as a plain dict (raises ValueError with a readable message)."""
    try:
        return DomainPack.model_validate(data).model_dump(exclude_none=True)
    except ValidationError as exc:
        raise ValueError(str(exc)) from exc


# --------------------------------------------------------------------------- matching helpers
def _kw_hit(keyword: str, lowered_text: str) -> bool:
    """Boundary-aware keyword hit.

    ASCII keywords must start at a word boundary ('nic' must not hit 'clinic') but may be a prefix
    ('iranthu' hits 'iranthutanga'); keywords ending in a digit (form codes) must also end at one,
    so 'b6' does not hit 'b63a'. Sinhala/Tamil keywords match as substrings.
    """
    kw = keyword.lower().strip()
    if not kw:
        return False
    if kw.isascii():
        tail = r"(?![a-z0-9])" if kw[-1].isdigit() else ""
        return re.search(r"(?<![a-z0-9])" + re.escape(kw) + tail, lowered_text) is not None
    return kw in lowered_text


def count_hits(keywords: List[str], text: str) -> int:
    lowered = text.lower()
    return sum(1 for kw in keywords if _kw_hit(kw, lowered))


# --------------------------------------------------------------------------- registry
class DomainRegistry:
    """Merges file packs, admin (DB) packs and domains that only exist as ingested sources."""

    def __init__(self, workflows_dir: Path = DEFAULT_WORKFLOWS_DIR, *, use_db: bool = True):
        self.workflows_dir = workflows_dir
        self.use_db = use_db
        self._lock = threading.RLock()
        self._packs: Dict[str, dict] = {}
        self._pack_origin: Dict[str, str] = {}
        self._source_domains: Dict[str, int] = {}
        self._loaded_at = 0.0
        self._bind = None  # engine of the last session passed to reload(); None -> app default
        self.reload()

    # ---- loading
    def reload(self, db=None) -> None:
        """Re-read file packs and DB state. Pass the request's Session so the same DB is used."""
        if db is not None:
            self._bind = db.get_bind()
        packs: Dict[str, dict] = {}
        origin: Dict[str, str] = {}
        if self.workflows_dir.exists():
            for path in sorted(self.workflows_dir.glob("*.json")):
                try:
                    pack = validate_pack(json.loads(path.read_text(encoding="utf-8")))
                except (ValueError, json.JSONDecodeError) as exc:
                    _LOGGER.warning("Skipping invalid domain pack %s: %s", path, exc)
                    continue
                packs[pack["workflow_id"]] = pack
                origin[pack["workflow_id"]] = "file"

        source_domains: Dict[str, int] = {}
        if self.use_db:
            db_packs, source_domains = self._load_db_state()
            for pack in db_packs:
                packs[pack["workflow_id"]] = pack
                origin[pack["workflow_id"]] = "admin"

        with self._lock:
            self._packs = packs
            self._pack_origin = origin
            self._source_domains = source_domains
            self._loaded_at = time.monotonic()

    def _load_db_state(self) -> Tuple[List[dict], Dict[str, int]]:
        try:
            from sqlalchemy import func

            from sqlalchemy.orm import Session as _Session

            from backend.rag.db import SessionLocal, SourceRecord, WorkflowPackModel

            db = _Session(bind=self._bind, future=True) if self._bind is not None else SessionLocal()
            try:
                db_packs: List[dict] = []
                for row in db.query(WorkflowPackModel).all():
                    try:
                        db_packs.append(validate_pack(json.loads(row.pack_json)))
                    except (ValueError, json.JSONDecodeError) as exc:
                        _LOGGER.warning("Skipping invalid admin pack %s: %s", row.workflow_id, exc)
                counts = (
                    db.query(SourceRecord.domain, func.count(SourceRecord.id))
                    .group_by(SourceRecord.domain)
                    .all()
                )
                return db_packs, {d: n for d, n in counts if d and d not in _GENERIC_DOMAINS}
            finally:
                db.close()
        except Exception as exc:  # tables not created yet, DB offline, ...
            _LOGGER.debug("Domain registry DB refresh skipped: %s", exc)
            return [], {}

    def _maybe_refresh(self) -> None:
        # Other Cloud Run instances may have changed admin packs / sources: refresh periodically.
        if self.use_db and time.monotonic() - self._loaded_at > _DB_REFRESH_SECONDS:
            self.reload()

    # ---- packs (checklist workflows)
    def get(self, workflow_id: str) -> Optional[dict]:
        self._maybe_refresh()
        return self._packs.get(workflow_id)

    def packs(self) -> List[dict]:
        self._maybe_refresh()
        return list(self._packs.values())

    def pack_origin(self, workflow_id: str) -> Optional[str]:
        return self._pack_origin.get(workflow_id)

    def pack_for_domain(self, domain: Optional[str]) -> Optional[dict]:
        if not domain:
            return None
        for pack in self.packs():
            if pack["domain"] == domain or pack["workflow_id"] == domain:
                return pack
        return None

    # ---- domains
    def domain_ids(self) -> List[str]:
        self._maybe_refresh()
        ids = [p["domain"] for p in self._packs.values()]
        ids += [d for d in self._source_domains if d not in ids]
        return ids

    def domain_catalog(self) -> List[dict]:
        """Every known domain, for the intake prompt and the admin UI."""
        self._maybe_refresh()
        out: List[dict] = []
        seen = set()
        for pack in self._packs.values():
            d = pack["domain"]
            if d in seen:
                continue
            seen.add(d)
            out.append(
                {
                    "domain": d,
                    "title": pack["workflow_title"],
                    "description": pack.get("description") or pack["workflow_title"],
                    "workflow_id": pack["workflow_id"],
                    "pack_origin": self._pack_origin.get(pack["workflow_id"]),
                    "has_checklist": bool(pack.get("pathways")),
                    "source_count": self._source_domains.get(d, 0),
                }
            )
        for d, n in self._source_domains.items():
            if d not in seen:
                out.append(
                    {
                        "domain": d,
                        "title": d.replace("_", " ").title(),
                        "description": f"Knowledge sources tagged '{d}'",
                        "workflow_id": None,
                        "pack_origin": None,
                        "has_checklist": False,
                        "source_count": n,
                    }
                )
        return out

    def _domain_keywords(self) -> Dict[str, List[str]]:
        kws: Dict[str, List[str]] = {}
        for pack in self._packs.values():
            kws.setdefault(pack["domain"], []).extend(pack.get("trigger_keywords", []))
        # Domains known only from sources route on their id tokens ("passport_renewal" -> "passport")
        for d in self._source_domains:
            if d not in kws:
                toks = [t for t in re.split(r"[^a-z0-9]+", d.lower()) if len(t) >= 4 and t not in _ID_TOKEN_STOPWORDS]
                if toks:
                    kws[d] = toks
        return kws

    def detect_domain(self, text: str) -> Optional[str]:
        """Pick the domain whose trigger keywords hit most often (ties -> first registered)."""
        self._maybe_refresh()
        best, best_score = None, 0
        for domain, kws in self._domain_keywords().items():
            score = count_hits(kws, text)
            if score > best_score:
                best, best_score = domain, score
        return best

    def is_known_domain(self, domain: Optional[str]) -> bool:
        return bool(domain) and domain in self.domain_ids()

    def context_keywords(self) -> List[str]:
        out: List[str] = []
        for pack in self.packs():
            for kw in pack.get("context_keywords", []):
                if kw not in out:
                    out.append(kw)
        return out

    def starter_prompts(self) -> List[str]:
        return [p["starter_prompt"] for p in self.packs() if p.get("starter_prompt")]

    # ---- documents
    def document_specs(self) -> List[Tuple[dict, dict]]:
        """(pack, document spec) pairs in registration order; first spec per doc_type wins."""
        out: List[Tuple[dict, dict]] = []
        seen = set()
        for pack in self.packs():
            for doc in pack.get("documents", []):
                if doc["doc_type"] not in seen:
                    seen.add(doc["doc_type"])
                    out.append((pack, doc))
        return out

    def classify_document_text(self, text: str) -> Optional[str]:
        """Best-scoring doc type by cue hits (ties -> first registered)."""
        best, best_score = None, 0
        for _pack, doc in self.document_specs():
            score = count_hits(doc.get("cues", []), text)
            if score > best_score:
                best, best_score = doc["doc_type"], score
        return best

    def missing_field_rules(self, doc_type: str) -> List[Tuple[re.Pattern, str]]:
        rules: List[Tuple[re.Pattern, str]] = []
        for pack in self.packs():
            for doc in pack.get("documents", []):
                if doc["doc_type"] == doc_type:
                    for r in doc.get("missing_field_rules", []):
                        rules.append((re.compile(r["pattern"], re.I | re.M), r["label"]))
        return rules

    def workflow_for_document(self, doc_type: str) -> Tuple[Optional[dict], Optional[str]]:
        """Which pack/pathway an uploaded document implies when the session has no checklist yet."""
        for pack, doc in self.document_specs():
            if doc["doc_type"] == doc_type and pack.get("pathways"):
                return pack, doc.get("infer_pathway") or pack.get("default_pathway")
        # Fall back to any pack whose steps can be struck by this doc type
        for pack in self.packs():
            for pid, pdef in pack.get("pathways", {}).items():
                if any(doc_type in s.get("strike_doc_types", []) for s in pdef.get("steps", [])):
                    return pack, pack.get("default_pathway") or pid
        return None, None


_REGISTRY: Optional[DomainRegistry] = None
_REGISTRY_LOCK = threading.Lock()


def get_domain_registry() -> DomainRegistry:
    global _REGISTRY
    with _REGISTRY_LOCK:
        if _REGISTRY is None:
            _REGISTRY = DomainRegistry()
        return _REGISTRY
