"""Trim extracted fingerspelling clips to the reviewed hold window.

The source plan (``fingerspelling_source.json``) stores, per letter, the
segment to decode and a reviewed ``hold_start`` / ``hold_end`` inside that
segment. The hold window is the interval where the signer is actually showing
the letter: it skips the raise from rest and stops before the arms drop.

Run this after ``extract_fingerspelling.py`` if the hold windows changed. It
only keeps a prefix of each existing clip, so it cannot restore frames that a
previous trim removed; re-extract to reset a clip.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_DIR = HERE.parent
DEFAULT_SOURCE = PROJECT_DIR / "fingerspelling_source.json"
DEFAULT_OUTPUT = PROJECT_DIR / "output_landmarks_pose_fingerspell"


def hold_frames(segment: dict, fps: float, total: int) -> tuple[int, int]:
    start = int(round(float(segment.get("hold_start", 0.0)) * fps))
    end = int(round(float(segment.get("hold_end", total / fps)) * fps))
    start = max(0, min(start, total - 1))
    end = max(start + 1, min(end, total))
    return start, end


def apply_hold_window(data: dict, segment: dict, source: dict,
                      letter: str | None = None) -> tuple[int, int]:
    """Trim ``data`` in place to its reviewed hold window and record provenance."""
    frames = data["frames"]
    fps = float(data.get("fps") or 25.0)
    start, end = hold_frames(segment, fps, len(frames))
    kept = frames[start:end]
    if not kept:
        raise SystemExit("hold window produced no frames")

    data["frames"] = kept
    data["processed_frames"] = len(kept)
    data["pose_frames"] = sum(1 for frame in kept if frame.get("pose"))
    data["has_pose"] = data["pose_frames"] > 0
    data["cleaned_frame_count"] = len(kept)

    meta = data.setdefault("fingerspelling", {})
    meta["letter"] = letter or meta.get("letter")
    meta["variant"] = segment.get("variant", "only")
    meta["source_url"] = source["url"]
    meta["source_start"] = segment["start"]
    meta["source_end"] = segment["end"]
    meta["hold_start"] = segment.get("hold_start", 0.0)
    meta["hold_end"] = segment.get("hold_end")
    meta["source_frames"] = data.get("frame_count")
    meta["leading_frames_trimmed"] = start
    meta["trailing_frames_trimmed"] = int(data.get("frame_count") or len(frames)) - end
    meta["frames_kept"] = len(kept)
    meta["source_frame_start"] = kept[0].get("frame_index")
    meta["source_frame_end"] = kept[-1].get("frame_index")
    return start, end


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=str(DEFAULT_SOURCE))
    parser.add_argument("--out", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--only", action="append", default=[],
                        help="letter to retrim; repeatable (default: all)")
    args = parser.parse_args()

    plan = json.loads(Path(args.source).read_text(encoding="utf-8"))
    output_dir = Path(args.out)
    wanted = {letter.upper() for letter in args.only} or set(plan["segments"])
    missing = wanted - set(plan["segments"])
    if missing:
        raise SystemExit(f"no segment for: {', '.join(sorted(missing))}")

    for letter in sorted(wanted):
        path = output_dir / f"fingerspell_{letter.lower()}.json"
        if not path.is_file():
            raise SystemExit(f"missing landmark clip: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        start, end = apply_hold_window(
            data, plan["segments"][letter], plan["source"], letter)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        kept = len(data["frames"])
        print(
            f"{letter}: frames {start}-{end - 1}, kept {kept} "
            f"({kept / float(data.get('fps') or 25.0):.2f}s)"
        )

    print(f"retrimmed {len(wanted)} clips in {output_dir}")


if __name__ == "__main__":
    main()
