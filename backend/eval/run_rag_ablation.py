"""RAG ON vs OFF ablation on the held-out test split.

Both conditions call the SAME checkpoints with the SAME decoding. The only
difference is whether the retrieved English/ISL block is in the prompt.
`allow_exact_match=False` is passed to stage_generate so the deterministic
corpus lookup (and the legacy curated shortcut) cannot run: every score is a
translation, not a handed-in answer.

Per sentence it records gloss output, BLEU/ROUGE-L inputs, animation
coverage, and per-stage milliseconds (retrieve, generate, resolve). The
aggregate only claims ON > OFF if the paired difference is positive; a small
corpus is reported with its n, not as a significance claim.

    .venv\\Scripts\\python.exe eval/run_rag_ablation.py --top-k 3 --limit 20

Writes eval/results/rag_ablation.json.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import metrics_eval
from metrics_eval import BACKEND_DIR, bleu_score, load_refs, rouge_l_mean, save_result

sys.path.insert(0, str(BACKEND_DIR))

import rag  # noqa: E402
from animation_resolver import resolve_gloss_sequence  # noqa: E402
from gloss_generator import is_model_available, supports_context_prompt  # noqa: E402
from main import stage_generate  # noqa: E402

SPLITS_FILE = BACKEND_DIR / "data" / "splits.json"


def split_sentences(name: str) -> list[str]:
    manifest = json.loads(SPLITS_FILE.read_text(encoding="utf-8"))
    wanted = {"test", "val"} if name == "test+val" else {name}
    return [
        sentence for sentence, entry in manifest["sentences"].items()
        if entry["split"] in wanted
    ]


def reference_map() -> dict:
    refs = {}
    for row in load_refs():
        refs[" ".join(row["sentence"].lower().split())] = row["reference"]
    return refs


def run_condition(sentence: str, reference: str, use_rag: bool, top_k: int) -> dict:
    t0 = time.perf_counter()
    retrieved = rag.search(sentence, top_k=top_k) if use_rag else []
    t1 = time.perf_counter()

    generated = stage_generate(
        sentence, retrieved, use_rag, allow_exact_match=False
    )
    t2 = time.perf_counter()

    animation = resolve_gloss_sequence(generated.get("gloss_sequence", []))
    t3 = time.perf_counter()

    resolved = len(animation["resolved_tokens"])
    total = resolved + len(animation["unresolved_tokens"])

    return {
        "sentence": sentence,
        "reference": reference,
        "hypothesis": generated.get("glosses", ""),
        "method": generated.get("method"),
        "rag_mode": generated.get("rag_mode"),
        "context_examples": generated.get("context_examples", 0),
        "retrieved": [
            {"sentence": r["sentence"], "similarity": r["similarity"]}
            for r in retrieved
        ],
        "retrieval_ms": round((t1 - t0) * 1000, 2),
        "generation_ms": round((t2 - t1) * 1000, 2),
        "resolve_ms": round((t3 - t2) * 1000, 2),
        "total_ms": round((t3 - t0) * 1000, 2),
        "animation_coverage": round(resolved / total, 4) if total else 0.0,
        "unresolved_tokens": animation["unresolved_tokens"],
    }


def aggregate(records: list[dict]) -> dict:
    hyps = [r["hypothesis"] for r in records]
    refs = [r["reference"] for r in records]
    exact = sum(
        1 for h, ref in zip(hyps, refs)
        if " ".join(h.upper().split()) == " ".join(ref.upper().split())
    )

    def stat(key: str) -> dict:
        values = [r[key] for r in records]
        if not values:
            return {"mean": 0.0, "median": 0.0}
        return {
            "mean": round(statistics.fmean(values), 2),
            "median": round(statistics.median(values), 2),
        }

    return {
        "n": len(records),
        "exact_match": exact,
        "exact_match_rate": round(exact / len(records), 4) if records else 0.0,
        "bleu": bleu_score(hyps, refs) if records else {"bleu": 0.0},
        "rougeL": rouge_l_mean(hyps, refs) if records else {"rougeL_f1_mean": 0.0},
        "animation_coverage_mean": round(
            statistics.fmean([r["animation_coverage"] for r in records]), 4
        ) if records else 0.0,
        "latency_ms": {
            "retrieval": stat("retrieval_ms"),
            "generation": stat("generation_ms"),
            "resolve": stat("resolve_ms"),
            "total": stat("total_ms"),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, default=3, choices=[2, 3, 4, 5])
    parser.add_argument("--limit", type=int, default=0, help="0 = whole split")
    parser.add_argument(
        "--split",
        default="test",
        choices=["test", "val", "test+val"],
        help="held-out slice; val was used only to report loss, never to select weights",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    sentences = split_sentences(args.split)
    if args.limit:
        sentences = sentences[: args.limit]
    refs = reference_map()

    model_available = is_model_available()
    context_capable = supports_context_prompt()
    print(
        f"split={args.split} sentences={len(sentences)} top_k={args.top_k} "
        f"model_available={model_available} context_capable={context_capable}"
    )

    # Warm both stages so the first measured sentence is not paying the
    # one-time model load (that cold cost is real, but it belongs in a
    # separate first-request benchmark, not in per-sentence generation).
    if model_available:
        rag.search("warm up", top_k=args.top_k)
        stage_generate("warm up", [], False, allow_exact_match=False)

    on_records, off_records = [], []
    for i, sentence in enumerate(sentences, 1):
        reference = refs.get(sentence, "")
        if not reference:
            print(f"skip (no reference): {sentence}")
            continue
        on_records.append(run_condition(sentence, reference, True, args.top_k))
        off_records.append(run_condition(sentence, reference, False, args.top_k))
        print(f"[{i}/{len(sentences)}] {sentence}")

    paired = [
        {
            "sentence": on["sentence"],
            "bleu_on": bleu_score([on["hypothesis"]], [on["reference"]])["bleu"],
            "bleu_off": bleu_score([off["hypothesis"]], [off["reference"]])["bleu"],
        }
        for on, off in zip(on_records, off_records)
    ]
    gains = [p["bleu_on"] - p["bleu_off"] for p in paired]

    payload = {
        "top_k": args.top_k,
        "model_available": model_available,
        "context_capable": context_capable,
        "exact_match_disabled": True,
        "split": args.split,
        "on": aggregate(on_records),
        "off": aggregate(off_records),
        "paired_bleu": {
            "mean_delta": round(statistics.fmean(gains), 4) if gains else 0.0,
            "median_delta": round(statistics.median(gains), 4) if gains else 0.0,
            "n": len(gains),
        },
        "per_sentence": {"on": on_records, "off": off_records},
        "note": (
            "Experimental checkpoint lacks prompt_format=context_v1; RAG ON "
            "therefore falls back to the bare prompt and no ON > OFF claim is valid."
            if not context_capable else
            "Both conditions use the same context-capable checkpoint."
        ),
    }

    path = args.out or (
        metrics_eval.RESULTS_DIR
        / ("rag_ablation.json" if args.split == "test"
           else f"rag_ablation_{args.split.replace('+', '_')}.json")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {"locked_refs": metrics_eval.refs_locked(), **payload}
    path.write_text(json.dumps(artifact, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {path}")

    # Mirror the scores into Postgres so the DFD's evaluation -> D2 edge is
    # real. Best-effort: the JSON artifact above is authoritative.
    try:
        import eval_store

        if eval_store.persist_run_sync(artifact, "rag_ablation", str(path)):
            print("[eval] result persisted to evaluation_runs")
        else:
            print("[eval] result not persisted (database unavailable or disabled)")
    except Exception as e:  # noqa: BLE001
        print(f"[eval] persistence skipped: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
