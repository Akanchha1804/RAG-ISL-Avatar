import uuid
from datetime import datetime, timezone
from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import UUID
from database import Base


class Session(Base):
    """One interactive pipeline session (Slide 15: Postgres stores sessions).

    A browser tab keeps a session id in sessionStorage and sends it with every
    translation. The row counts turns and remembers the most recent input, so
    the database records sessions as first-class data instead of leaving the
    only session state in the WebSocket process memory.
    """

    __tablename__ = "sessions"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    last_seen_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    turns = Column(Integer, nullable=False, default=0)
    last_input = Column(Text, nullable=True)


class TranslationHistory(Base):
    __tablename__ = "translation_history"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    input_text = Column(Text, nullable=False)
    output_glosses = Column(Text)
    matched_sentence = Column(Text)
    similarity = Column(Float)
    landmark_file = Column(String(500))
    method = Column(String(50))
    stt_transcript = Column(Text)
    stt_language = Column(String(20))
    stt_duration = Column(Float)
    session_id = Column(
        UUID(as_uuid=True),
        ForeignKey("sessions.id", ondelete="SET NULL"),
        nullable=True,
    )
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


class SentenceClip(Base):
    """Authoritative sentence-level clip mapping (M5/Phase 3).

    Seeded from sentence_mapping.json; canonical_gloss is filled when the
    BLEU reference set locks (NULL until then — retrieval uses the live
    grammar instead, never a stale copy).
    """

    __tablename__ = "sentence_clips"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    text_norm = Column(Text, nullable=False, unique=True)
    text_display = Column(Text)
    glosses = Column(Text)
    canonical_gloss = Column(Text, nullable=True)
    landmark_file = Column(String(500))
    status = Column(String(20), default="ready")
    video_count = Column(Integer)
    detection_rate = Column(Float)


class SignClip(Base):
    """Authoritative per-sign inventory (M5/Phase 3).

    One row per canonical gloss token. CISLR rows carry uid/clip metadata;
    corpus-only tokens carry uid NULL + a sentence landmark reference.
    A row with no uid AND no landmark_clip is explicitly unplayable and
    surfaces in unsupported_tokens (never silently substituted).
    """

    __tablename__ = "sign_clips"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    gloss = Column(String(100), nullable=False, unique=True)
    uid = Column(String(100), nullable=True)
    category = Column(String(100), nullable=True)
    duration = Column(Float, nullable=True)
    landmark_clip = Column(String(200), nullable=True)
    landmark_file = Column(String(500), nullable=True)
    source = Column(String(30), default="cislr")


class EvaluationRun(Base):
    """One persisted offline evaluation result (Slide 13, stage 7).

    The ablation harness always writes a JSON artifact; when Postgres is
    reachable it also appends a row here so the DFD edge
    "evaluation -> scores, logs -> D2" reflects the running system rather
    than a file on a laptop. ``payload`` keeps the full result (per-sentence
    records included) while the scalar columns make comparisons queryable.
    """

    __tablename__ = "evaluation_runs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    run_name = Column(String(120), nullable=False)
    split = Column(String(20), nullable=True)
    top_k = Column(Integer, nullable=True)
    n = Column(Integer, nullable=True)
    model_available = Column(Boolean, nullable=True)
    context_capable = Column(Boolean, nullable=True)
    exact_match_on = Column(Integer, nullable=True)
    exact_match_off = Column(Integer, nullable=True)
    bleu_on = Column(Float, nullable=True)
    bleu_off = Column(Float, nullable=True)
    rouge_on = Column(Float, nullable=True)
    rouge_off = Column(Float, nullable=True)
    delta_bleu = Column(Float, nullable=True)
    artifact_path = Column(String(500), nullable=True)
    payload = Column(JSON, nullable=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


class HumanRating(Base):
    """One reviewer fluency rating (Slide 13, stage 7: "BLEU + ratings").

    BLEU and exact-match are computed automatically. The DFD pairs them with
    qualitative ratings, so this table stores the rating next to the exact
    glosses it judged and the method that produced them. The table starts
    empty: an empty table means no human review has happened yet, which is the
    honest state until a reviewer actually submits one.
    """

    __tablename__ = "human_ratings"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    input_text = Column(Text, nullable=False)
    glosses = Column(Text, nullable=False)
    method = Column(String(30), nullable=True)
    use_rag = Column(Boolean, nullable=True)
    rating = Column(Integer, nullable=False)
    comment = Column(Text, nullable=True)
    rater = Column(String(60), nullable=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


class PhraseClip(Base):
    """Schema-ready phrase-level clips (M5/Phase 3).

    Unpopulated until M6 builds phrase assets; retrieval composes sign
    clips meanwhile. Kept so sentence- and sign-level rows never have to
    stretch into jobs they don't fit.
    """

    __tablename__ = "phrase_clips"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    phrase = Column(Text, nullable=False, unique=True)
    token_count = Column(Integer)
    source = Column(String(30), default="composed")
    note = Column(Text, nullable=True)
