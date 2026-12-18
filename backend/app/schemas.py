"""Locked Pydantic API contracts synchronized with frontend/src/types/api.ts."""

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field

LanguageCode = Literal["en", "si", "ta", "auto"]
EmotionType = Literal[
    "grieving_distressed",
    "urgent_panicked",
    "confused_overwhelmed",
    "calm_administrative",
]


class Citation(BaseModel):
    id: str
    title: str
    department: str
    source_url: str
    page_number: Optional[int] = 1
    quoted_span: str
    effective_from: str
    status: Literal["active", "superseded"] = "active"


class StepText(BaseModel):
    title: str
    description: str = ""
    deadline_badge: Optional[str] = None
    required_docs: List[str] = Field(default_factory=list)


class ChecklistStep(BaseModel):
    step_id: str
    title: str
    description: str
    deadline_badge: Optional[str] = None
    required_docs: List[str] = Field(default_factory=list)
    completed: bool = False
    completed_via: Optional[Literal["chat", "voice", "document", "manual"]] = None
    evidence_note: Optional[str] = None
    # The next three are set only on steps added from a chat answer (pack steps read theirs from the pack).
    added: bool = False
    strike_doc_types: List[str] = Field(default_factory=list)
    translations: Dict[str, StepText] = Field(default_factory=dict)


class ChecklistState(BaseModel):
    checklist_id: Optional[str] = None
    workflow_id: str
    workflow_title: str
    pathway_id: Optional[str] = None
    pathway_label: Optional[str] = None
    steps: List[ChecklistStep] = Field(default_factory=list)
    completed_count: int = 0
    total_count: int = 0
    # Language the checklist is shown in (the session's latest detected language); saved text stays English.
    language: Literal["en", "si", "ta"] = "en"
    # Only for lists built from answers alone: their title is not in any pack's translations.
    title_translations: Dict[str, str] = Field(default_factory=dict)


class NormalizedQueries(BaseModel):
    canonical_terms: List[str] = Field(default_factory=list)
    en: str
    si: str
    ta: str


class SessionCreateRequest(BaseModel):
    user_id: Optional[str] = None
    title: Optional[str] = None


class SessionCreateResponse(BaseModel):
    session_id: str
    title: str = "New Conversation"
    greeting_markdown: str
    quick_replies: List[str] = Field(default_factory=list)


class ChatHistoryMessage(BaseModel):
    id: str
    role: Literal["user", "assistant"]
    content: str
    language: Literal["en", "si", "ta"] = "en"
    emotion: Optional[EmotionType] = None
    citations: List[Citation] = Field(default_factory=list)
    checklist_id: Optional[str] = None  # the list in ChatSessionDetailResponse.checklists it opens
    created_at: str


class ChatSessionSummary(BaseModel):
    session_id: str
    title: str
    updated_at: str
    message_count: int = 0
    pathway_label: Optional[str] = None


class ChatSessionDetailResponse(BaseModel):
    session_id: str
    title: str
    messages: List[ChatHistoryMessage] = Field(default_factory=list)
    checklist_state: Optional[ChecklistState] = None  # the active list
    checklists: List[ChecklistState] = Field(default_factory=list)


class ChatRequest(BaseModel):
    session_id: str
    message: str
    language: LanguageCode = "auto"
    as_of_date: Optional[str] = None
    tts: bool = False
    # "voice" when the message is a confirmed voice transcript (checklist strikes record it as voice).
    channel: Literal["chat", "voice"] = "chat"


class ChatResponse(BaseModel):
    session_id: str
    answer_markdown: str
    detected_language: Literal["en", "si", "ta"] = "en"
    detected_emotion: EmotionType = "calm_administrative"
    normalized_queries: Optional[NormalizedQueries] = None
    citations: List[Citation] = Field(default_factory=list)
    checklist_state: Optional[ChecklistState] = None
    newly_struck_items: List[str] = Field(default_factory=list)
    quick_replies: List[str] = Field(default_factory=list)
    confidence: Literal["high", "medium", "insufficient_evidence"] = "high"
    pii_blocked: bool = False
    audio_base64: Optional[str] = None


class VoiceTranscribeResponse(BaseModel):
    transcript: str
    language: LanguageCode = "auto"


class SpeechRequest(BaseModel):
    text: str = Field(..., max_length=8000)
    language: Literal["en", "si", "ta"] = "en"
    emotion: EmotionType = "calm_administrative"


class SpeechResponse(BaseModel):
    audio_base64: Optional[str] = None
    mime_type: Optional[str] = None


class ChecklistToggleRequest(BaseModel):
    step_id: str
    completed: bool
    checklist_id: Optional[str] = None  # defaults to the active list


class DocumentAnalyzeResponse(BaseModel):
    session_id: str
    filename: str
    detected_doc_type: str
    extracted_summary: str
    missing_fields: List[str] = Field(default_factory=list)
    checklist_state: Optional[ChecklistState] = None
    newly_struck_items: List[str] = Field(default_factory=list)
    assistant_message: str


class AdminLoginRequest(BaseModel):
    email: str
    password: str


class AdminLoginResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int


class CitizenRegisterRequest(BaseModel):
    name: str = Field(min_length=1, max_length=256)
    email: str = Field(min_length=3, max_length=256)
    password: str = Field(min_length=8, max_length=256)
    # Anonymous per-browser id: conversations started before signing up move into the account.
    anonymous_user_id: Optional[str] = None


class CitizenLoginRequest(BaseModel):
    email: str
    password: str
    anonymous_user_id: Optional[str] = None


class CitizenUser(BaseModel):
    id: str
    name: str
    email: str


class CitizenAuthResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int
    user: CitizenUser


class AddUrlSourceRequest(BaseModel):
    url: str
    title: str
    department: str = "Government of Sri Lanka"
    domain: str = "general"
    language: Literal["en", "si", "ta"] = "en"
    doc_type: Literal["html", "pdf"] = "html"
    effective_from: Optional[str] = None


class KnowledgeSource(BaseModel):
    id: str
    url: Optional[str] = None
    filename: Optional[str] = None
    title: str
    domain: str
    language: Literal["en", "si", "ta"]
    doc_type: Literal["html", "pdf", "docx"]
    status: Literal["active", "superseded", "syncing", "error"]
    chunk_count: int
    last_crawled_at: Optional[str] = None
    clean_text_hash: Optional[str] = None


class SyncStatusResponse(BaseModel):
    schedule: str
    weekends_skipped: bool = True
    last_run_at: Optional[str] = None
    next_run_at: str
    docs_checked: int
    docs_unchanged: int
    docs_fact_updated: int


class SyncTriggerRequest(BaseModel):
    simulated_source_id: Optional[str] = None
    simulated_new_markdown: Optional[str] = None


class FactChangelogEntry(BaseModel):
    id: str
    source_id: str
    domain: str
    summary: str
    detected_at: str
    old_version_status: Literal["superseded"] = "superseded"


class EvalMetricsBucket(BaseModel):
    recall_at_5: float
    pronunciation_recall: float
    citation_faithfulness: float
    p95_latency_ms: float


class EvalMetricsResponse(BaseModel):
    dataset_name: str
    query_count: int
    baseline_flat_vector: EvalMetricsBucket
    lanka_civic_hybrid: EvalMetricsBucket
