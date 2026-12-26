import uuid as uuidlib
import os
from datetime import datetime, timezone

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from sqlalchemy.dialects.postgresql import insert as pg_insert

from models import Session, TranslationHistory


def coerce_session_id(value) -> uuidlib.UUID | None:
    """Return a UUID for a client-supplied session id, or None if invalid.

    The browser sends a string from sessionStorage; older clients send nothing.
    An unusable value must never fail a translation, so it is treated as
    absent and a fresh id is minted for that turn.
    """
    if value is None:
        return None
    if isinstance(value, uuidlib.UUID):
        return value
    try:
        return uuidlib.UUID(str(value))
    except (ValueError, AttributeError, TypeError):
        return None


async def touch_session(
    db: AsyncSession,
    session_id=None,
    last_input: str = None,
) -> uuidlib.UUID:
    """Upsert one interactive session and count this turn.

    Postgres ``ON CONFLICT`` keeps this safe when two background writes for the
    same tab land together: the loser updates instead of failing the insert.
    """
    sid = coerce_session_id(session_id) or uuidlib.uuid4()
    now = datetime.now(timezone.utc)

    statement = pg_insert(Session).values(
        id=sid,
        created_at=now,
        last_seen_at=now,
        turns=1,
        last_input=last_input,
    )
    statement = statement.on_conflict_do_update(
        index_elements=[Session.id],
        set_={
            "turns": Session.turns + 1,
            "last_seen_at": now,
            "last_input": last_input,
        },
    )
    await db.execute(statement)
    return sid


async def log_translation(
    db: AsyncSession,
    input_text: str,
    output_glosses: str = None,
    matched_sentence: str = None,
    similarity: float = None,
    landmark_file: str = None,
    method: str = None,
    stt_transcript: str = None,
    stt_language: str = None,
    stt_duration: float = None,
    session_id=None,
):
    sid = await touch_session(db, session_id, last_input=input_text)
    record = TranslationHistory(
        input_text=input_text,
        output_glosses=output_glosses,
        matched_sentence=matched_sentence,
        similarity=similarity,
        landmark_file=landmark_file,
        method=method,
        stt_transcript=stt_transcript,
        stt_language=stt_language,
        stt_duration=stt_duration,
        session_id=sid,
    )
    db.add(record)
    await db.commit()
    return record


async def log_translation_background(**kwargs) -> None:
    """Background-task entry point for persisting a translation.

    Opens its OWN session inside the task. Sessions from request-scope
    dependencies (or `async with AsyncSessionLocal()` blocks in the endpoint)
    may already be closed by the time a BackgroundTask runs, so a session must
    never be passed in from the endpoint.

    Database failure is non-fatal for the academic demo: errors are logged
    and swallowed so the API response is unaffected.
    """
    # Translation data may include sensitive personal speech/text. Never
    # retain it implicitly on public deployments; local research is opt-in.
    if os.environ.get("ISL_ENV", "development").lower() == "production":
        return
    if os.environ.get("ISL_STORE_TRANSLATIONS", "0") != "1":
        return
    try:
        from database import AsyncSessionLocal

        async with AsyncSessionLocal() as session:
            await log_translation(session, **kwargs)
    except Exception as e:
        print(f"[DB] Translation log skipped (non-fatal): {type(e).__name__}")


async def get_translation_history(db: AsyncSession, limit: int = 50, offset: int = 0):
    result = await db.execute(
        select(TranslationHistory)
        .order_by(TranslationHistory.created_at.desc())
        .limit(limit)
        .offset(offset)
    )
    return result.scalars().all()


async def get_translation_count(db: AsyncSession):
    result = await db.execute(select(func.count(TranslationHistory.id)))
    return result.scalar()


async def get_recent_sessions(db: AsyncSession, limit: int = 20):
    result = await db.execute(
        select(Session).order_by(Session.last_seen_at.desc()).limit(limit)
    )
    return result.scalars().all()


async def get_session_count(db: AsyncSession):
    result = await db.execute(select(func.count(Session.id)))
    return result.scalar()
