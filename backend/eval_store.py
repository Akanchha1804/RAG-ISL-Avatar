"""Persist evaluation results to PostgreSQL (Slide 13, stage 7).

The harnesses always write a JSON artifact next to the run. When Postgres is
reachable they also append a row to ``evaluation_runs`` so the DFD edge
"evaluation -> scores, logs -> D2" is backed by the running system instead of
a file on someone's laptop.

Persistence is best-effort: an unreachable database never fails an eval run,
because the JSON artifact is the source of truth and the DB is a mirror.
Set ``ISL_EVAL_PERSIST=0`` to skip the DB write entirely.
"""

from __future__ import annotations

import os
from typing import Any, Optional

_SKIP_VALUES = {"0", "false", "no", "off"}


def _bleu(block: dict) -> Optional[float]:
    value = (block.get("bleu") or {}).get("bleu")
    return float(value) if value is not None else None


def _rouge(block: dict) -> Optional[float]:
    value = (block.get("rougeL") or {}).get("rougeL_f1_mean")
    return float(value) if value is not None else None


def summarise(
    payload: dict,
    run_name: str,
    artifact_path: Optional[str] = None,
) -> dict:
    """Flatten a harness payload into evaluation_runs columns.

    The full payload is kept in ``payload``; these columns exist so runs can
    be compared/filtered without parsing JSON.
    """
    on_block = payload.get("on") or {}
    off_block = payload.get("off") or {}
    paired = payload.get("paired_bleu") or {}

    return {
        "run_name": run_name,
        "split": payload.get("split"),
        "top_k": payload.get("top_k"),
        "n": on_block.get("n"),
        "model_available": payload.get("model_available"),
        "context_capable": payload.get("context_capable"),
        "exact_match_on": on_block.get("exact_match"),
        "exact_match_off": off_block.get("exact_match"),
        "bleu_on": _bleu(on_block),
        "bleu_off": _bleu(off_block),
        "rouge_on": _rouge(on_block),
        "rouge_off": _rouge(off_block),
        "delta_bleu": paired.get("mean_delta"),
        "artifact_path": artifact_path,
        "payload": payload,
    }


async def persist_run(
    payload: dict,
    run_name: str = "rag_ablation",
    artifact_path: Optional[str] = None,
) -> bool:
    """Insert one evaluation run. Returns True only when the row committed."""
    if os.environ.get("ISL_EVAL_PERSIST", "1").strip().lower() in _SKIP_VALUES:
        return False

    try:
        from database import AsyncSessionLocal
        from models import EvaluationRun

        values = summarise(payload, run_name, artifact_path)
        async with AsyncSessionLocal() as session:
            session.add(EvaluationRun(**values))
            await session.commit()
        return True
    except Exception as e:  # noqa: BLE001 - mirror only, never break the run
        print(f"[eval_store] result not persisted: {e}")
        return False


def persist_run_sync(
    payload: dict,
    run_name: str = "rag_ablation",
    artifact_path: Optional[str] = None,
) -> bool:
    """Synchronous wrapper for the CLI harnesses."""
    import asyncio

    return asyncio.run(persist_run(payload, run_name, artifact_path))


async def list_runs(limit: int = 20) -> list[dict]:
    """Newest evaluation runs first (empty when the database is down)."""
    from sqlalchemy import desc, select

    from database import AsyncSessionLocal
    from models import EvaluationRun

    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(EvaluationRun).order_by(desc(EvaluationRun.created_at)).limit(limit)
        )
        rows = result.scalars().all()

    return [
        {
            "id": str(row.id),
            "run_name": row.run_name,
            "split": row.split,
            "top_k": row.top_k,
            "n": row.n,
            "exact_match_on": row.exact_match_on,
            "exact_match_off": row.exact_match_off,
            "bleu_on": row.bleu_on,
            "bleu_off": row.bleu_off,
            "rouge_on": row.rouge_on,
            "rouge_off": row.rouge_off,
            "delta_bleu": row.delta_bleu,
            "artifact_path": row.artifact_path,
            "created_at": row.created_at.isoformat() if row.created_at else None,
        }
        for row in rows
    ]
