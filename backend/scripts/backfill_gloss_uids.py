"""Fill in the source uid for per-gloss clips that were recorded without one.

`gloss_lookup` uses the uid to choose the reference video it shows next to the
avatar, and it ranks a uid that has a ready landmark clip first. When an entry
has no uid, the panel can show a *different* recording of the same gloss from
the one the avatar was baked from, which reads as "the avatar is doing the
wrong sign". The clip JSON still records `video_name`, so the uid is
recoverable exactly.

Run from the repo root:

    python backend/scripts/backfill_gloss_uids.py          # report
    python backend/scripts/backfill_gloss_uids.py --apply  # rewrite mapping
"""

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAPPING = ROOT / "ISL_MediaPipe" / "gloss_landmarks.json"
CLIPS = ROOT / "ISL_MediaPipe" / "output_landmarks"


def csv_uids(csv_path: Path) -> dict[str, list[str]]:
    by_gloss: dict[str, list[str]] = {}
    with open(csv_path, encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            gloss = (row.get("gloss") or "").strip().lower()
            uid = (row.get("uid") or "").strip()
            if gloss and uid:
                by_gloss.setdefault(gloss, []).append(uid)
    return by_gloss


def match_uid(video_name: str, candidates: list[str]) -> str | None:
    """The csv uid whose recording is `video_name`, or None.

    CISLR filenames are `<uid>.mp4` or `<uid>_<take>.mp4`; matching the longest
    candidate avoids a short uid swallowing a longer one that starts with it.
    """
    stem = Path(video_name).stem
    matches = [
        uid for uid in candidates
        if stem == uid or stem.startswith(uid + "_")
    ]
    if not matches:
        return None
    matches.sort(key=len, reverse=True)
    return matches[0]


def backfill(mapping: dict, by_gloss: dict[str, list[str]], clips: Path) -> tuple[dict, list[str]]:
    changed: dict[str, str] = {}
    problems: list[str] = []
    for gloss, entry in mapping.items():
        if not isinstance(entry, dict) or entry.get("status") != "ready":
            continue
        if entry.get("uid"):
            continue
        file = entry.get("file")
        if not file:
            problems.append(f"{gloss}: ready entry has no file")
            continue
        clip = clips / file
        try:
            data = json.loads(clip.read_text(encoding="utf-8"))
        except OSError:
            problems.append(f"{gloss}: clip missing {file}")
            continue
        video_name = data.get("video_name") or ""
        uid = match_uid(video_name, by_gloss.get(gloss, []))
        if uid is None:
            problems.append(f"{gloss}: no csv uid matches {video_name!r}")
            continue
        entry["uid"] = uid
        changed[gloss] = uid
    return changed, problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="rewrite the mapping")
    parser.add_argument("--csv", type=Path, default=ROOT / "backend" / "cislr_vocabulary.csv")
    args = parser.parse_args()

    csv_path = args.csv
    if not csv_path.exists():
        # paths.py knows the dataset layout; use it rather than guessing.
        import sys
        sys.path.insert(0, str(ROOT / "backend"))
        from paths import get_paths
        csv_path = get_paths().cislr_csv

    mapping = json.loads(MAPPING.read_text(encoding="utf-8"))
    changed, problems = backfill(mapping, csv_uids(csv_path), CLIPS)
    print(f"filled {len(changed)} uid(s)")
    for gloss, uid in changed.items():
        print(f"  {gloss:14s} -> {uid}")
    if problems:
        print(f"{len(problems)} problem(s):")
        for problem in problems:
            print("  " + problem)
    if args.apply and changed:
        MAPPING.write_text(json.dumps(mapping, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"wrote {MAPPING}")
    elif changed:
        print("(report only - pass --apply to rewrite)")
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
