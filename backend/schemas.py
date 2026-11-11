from typing import List, Optional
from pydantic import BaseModel, Field
from datetime import datetime


class TextInput(BaseModel):
    text: str
    use_rag: bool = True
    top_k: int = Field(default=5, ge=1, le=20)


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
    gloss_sequence: List[str]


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
