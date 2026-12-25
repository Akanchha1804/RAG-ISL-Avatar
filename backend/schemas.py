import os
from typing import List, Optional
from pydantic import BaseModel, Field, field_validator
from datetime import datetime

from limits import (
    MAX_GLOSS_CHARS,
    MAX_GLOSS_TOKENS,
    MAX_SESSION_ID_CHARS,
    MAX_TEXT_CHARS,
)


def _bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


class TextInput(BaseModel):
    # Bound at the schema layer so FastAPI rejects huge prompts before any
    # model or database work. MAX_TEXT_CHARS is shared with the WebSocket path.
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    use_rag: bool = True
    top_k: int = Field(default=5, ge=1, le=20)
    # Demo convenience: deterministic corpus lookup. Evaluation passes False
    # so a handed-in answer cannot be scored as a translation. ALLOW_EXACT_MATCH
    # lets a deployment make the stricter behaviour the default.
    allow_exact_match: bool = _bool_env("ALLOW_EXACT_MATCH", True)
    # Browser-tab id from sessionStorage; the pipeline records it on the
    # session and history rows (Slide 15: Postgres stores sessions).
    session_id: Optional[str] = Field(default=None, max_length=MAX_SESSION_ID_CHARS)


class RatingInput(BaseModel):
    """One human fluency rating for a produced gloss sequence (Slide 13)."""

    text: str = Field(min_length=1, max_length=1000)
    glosses: str = Field(min_length=1, max_length=2000)
    method: Optional[str] = Field(default=None, max_length=30)
    use_rag: Optional[bool] = None
    rating: int = Field(ge=1, le=5)
    comment: Optional[str] = Field(default=None, max_length=500)
    rater: Optional[str] = Field(default=None, max_length=60)


class RetrievedExample(BaseModel):
    """One retrieved training example (same shape as GET /api/search)."""
    sentence: str
    glosses: str = ""
    landmark_file: str = ""
    similarity: float
    distance: Optional[float] = None


class TranslationResponse(BaseModel):
    input_text: str
    transcript: Optional[str] = None
    translation: Optional[dict] = None
    matched_sentence: Optional[str] = None
    glosses: str
    gloss_sequence: List[str] = []
    retrieved_examples: List[RetrievedExample] = []
    use_rag: bool = True
    top_k: int = 5
    landmark_file: str = ""
    similarity: Optional[float] = None
    landmark_url: str = ""
    method: str
    # "context" once the model consumes retrieved pairs; "curated_lookup" for
    # the legacy extractive shortcut; "none" for RAG-off / fallback paths.
    rag_mode: str = "none"
    context_examples: int = 0
    animation: Optional[dict] = None
    animation_url: Optional[str] = None
    # Composed (novel-sentence) playback: baked per-gloss clips in signing
    # order, [{gloss, url}]. Sentence-level matches use animation_url instead.
    animation_clips: Optional[List[dict]] = None


class ClipItem(BaseModel):
    gloss: str
    sign_id: Optional[str] = None
    clip_id: str
    clip_url: Optional[str] = None
    duration_ms: Optional[int] = None
    category: Optional[str] = None
    source: str
    landmark_file: Optional[str] = None
    landmark_clip_url: Optional[str] = None


class AnimateRequest(BaseModel):
    gloss_sequence: List[str] = Field(default_factory=list, max_length=MAX_GLOSS_TOKENS)

    @field_validator("gloss_sequence")
    @classmethod
    def _bound_token_length(cls, value: List[str]) -> List[str]:
        too_long = [token for token in value if len(token) > MAX_GLOSS_CHARS]
        if too_long:
            raise ValueError(
                f"gloss tokens must be at most {MAX_GLOSS_CHARS} characters"
            )
        return value


class AnimateResponse(BaseModel):
    clip_playlist: List[ClipItem]
    resolved_tokens: List[str]
    unresolved_tokens: List[str]
    unsupported_tokens: List[str] = []
    suggestions: Optional[dict] = None
    retrieval_detail: Optional[dict] = None


class TranslationHistoryResponse(BaseModel):
    id: str
    input_text: str
    output_glosses: Optional[str]
    matched_sentence: Optional[str]
    similarity: Optional[float]
    method: Optional[str]
    created_at: datetime

    model_config = {"from_attributes": True}


class GlossEntry(BaseModel):
    word: str
    found: bool
    gloss: Optional[str]
    uid: Optional[str]
    category: Optional[str]
