"""Build a reproducible, leakage-controlled train/val/test split.

The corpus is small (101 sentence-gloss pairs), so a row-level random split
puts template paraphrases of the same source sentence on both sides of the
train/test line. This script groups near-duplicates first, then assigns whole
groups to splits, so no paraphrase family can straddle the boundary.

Output: backend/data/splits.json

    .venv\\Scripts\\python.exe build_splits.py [--seed 42] [--corpus PATH]

The manifest is pure data: the split assignment is deterministic for a fixed
seed and corpus hash. `rag.py` reads it to build the FAISS index from the
train split only; `eval/run_rag_ablation.py` reads the test split.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
DEFAULT_CORPUS = BACKEND_DIR / "ISL Corpus sign glosses.csv"
DEFAULT_OUT = BACKEND_DIR / "data" / "splits.json"

# Fraction of *groups* targeted per split. Grouped assignment means the final
# sentence counts land near, not exactly on, these ratios.
TARGETS = {"train": 0.70, "val": 0.15, "test": 0.15}

# Token Jaccard at or above this merges two sentences into one near-duplicate
# group. 0.85 catches punctuation/case/word-order variants while keeping
# genuinely different sentences apart.
NEAR_DUPE_JACCARD = 0.85


def norm(text: str) -> str:
    return " ".join(str(text).lower().split())


def token_set(text: str) -> set[str]:
    return {w.strip(".,!?;:'\"") for w in norm(text).split() if w.strip(".,!?;:'\"")}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def read_corpus(corpus_path: Path) -> list[dict]:
    rows = []
    with open(corpus_path, encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sentence = (row.get("Sentence") or "").strip()
            gloss = " ".join((row.get("SIGN GLOSSES") or "").split())
            if not sentence:
                continue
            rows.append({
                "original": sentence,
                "sentence": norm(sentence),
                "glosses": gloss,
            })
    return rows


def group_near_duplicates(rows: list[dict], threshold: float = NEAR_DUPE_JACCARD) -> list[list[dict]]:
    """Union-find over token Jaccard so paraphrase families stay together."""
    n = len(rows)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    sets = [token_set(r["sentence"]) for r in rows]
    for i in range(n):
        for j in range(i + 1, n):
            if jaccard(sets[i], sets[j]) >= threshold:
                union(i, j)

    buckets: dict[int, list[dict]] = {}
    for i, row in enumerate(rows):
        buckets.setdefault(find(i), []).append(row)
    return list(buckets.values())


def assign_splits(groups: list[list[dict]], seed: int) -> list[tuple[list[dict], str]]:
    """Greedy grouped assignment to the split with the largest deficit.

    Returns [(group, split), ...] so the caller keeps group identity.
    """
    import random

    rng = random.Random(seed)
    # Stable order: largest groups first, ties by their first sentence.
    ordered = sorted(groups, key=lambda g: (-len(g), g[0]["sentence"]))
    rng.shuffle(ordered)
    ordered.sort(key=lambda g: -len(g))

    total = sum(len(g) for g in ordered)
    remaining = {name: TARGETS[name] * total for name in TARGETS}
    assignment: list[tuple[list[dict], str]] = []

    for group in ordered:
        # Prefer the split furthest below its target, but never send every
        # group to one split when ties occur.
        split = max(TARGETS, key=lambda name: remaining[name])
        assignment.append((group, split))
        remaining[split] -= len(group)

    return assignment


def corpus_hash(rows: list[dict]) -> str:
    payload = "\n".join(f"{r['sentence']}\t{r['glosses']}" for r in rows)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_splits(corpus_path: Path = DEFAULT_CORPUS, seed: int = 42) -> dict:
    rows = read_corpus(corpus_path)
    if not rows:
        raise SystemExit(f"No rows read from {corpus_path}")

    groups = group_near_duplicates(rows)
    assignment = assign_splits(groups, seed)

    # source_id is stable per group, independent of split order.
    sentences: dict[str, dict] = {}
    for group_index, (members, split) in enumerate(assignment):
        for row in members:
            sentences[row["sentence"]] = {
                "split": split,
                "source_id": f"src_{group_index:03d}",
                "original": row["original"],
                "glosses": row["glosses"],
            }

    # Every group must be entirely inside one split.
    group_splits: dict[str, set[str]] = {}
    for entry in sentences.values():
        group_splits.setdefault(entry["source_id"], set()).add(entry["split"])
    straddling = {gid: splits for gid, splits in group_splits.items() if len(splits) > 1}
    if straddling:
        raise SystemExit(f"Split bug: groups straddle splits: {straddling}")

    # Near-duplicate guard: no pair across splits may exceed the threshold.
    items = list(sentences.items())
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            (sa, ea), (sb, eb) = items[i], items[j]
            if ea["split"] == eb["split"]:
                continue
            if jaccard(token_set(sa), token_set(sb)) >= NEAR_DUPE_JACCARD:
                raise SystemExit(
                    f"Split bug: near-duplicates cross splits: {sa!r} ({ea['split']}) "
                    f"vs {sb!r} ({eb['split']})"
                )

    counts = {name: sum(1 for e in sentences.values() if e["split"] == name)
              for name in TARGETS}

    return {
        "version": 1,
        "strategy": "grouped_near_dupe_v1",
        "seed": seed,
        "near_dupe_jaccard": NEAR_DUPE_JACCARD,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "corpus_file": str(corpus_path),
        "corpus_sha256": corpus_hash(rows),
        "counts": counts,
        "groups": len(groups),
        "sentences": sentences,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    payload = build_splits(args.corpus, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"Wrote {args.out}")
    print(f"groups={payload['groups']} counts={payload['counts']}")
    print(f"corpus_sha256={payload['corpus_sha256'][:16]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
