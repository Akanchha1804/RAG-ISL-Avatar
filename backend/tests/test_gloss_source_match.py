"""Keep the baked gloss clip and the reference recording in agreement.

`gloss_lookup` shows a CISLR reference video next to the avatar, and
`animation_resolver` serves the per-gloss bake. If the mapping's `uid` is not
the recording the bake was made from, the panel shows a different take of the
same gloss than the avatar is signing - which reads as "the avatar is doing the
wrong sign". Every ready entry must therefore carry the uid recovered from its
clip's `video_name`.
"""

import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MAPPING = ROOT / "ISL_MediaPipe" / "gloss_landmarks.json"
CLIPS = ROOT / "ISL_MediaPipe" / "output_landmarks"


def _ready_entries():
    if not MAPPING.exists():
        pytest.skip("gloss_landmarks.json is not in this checkout")
    mapping = json.loads(MAPPING.read_text(encoding="utf-8"))
    return [
        (gloss, entry)
        for gloss, entry in mapping.items()
        if isinstance(entry, dict) and entry.get("status") == "ready"
    ]


def test_every_ready_gloss_has_a_source_uid():
    missing = [gloss for gloss, entry in _ready_entries() if not entry.get("uid")]
    assert not missing, f"ready glosses without a uid: {missing}"


def test_reference_uid_matches_the_baked_recording():
    # The full per-gloss landmark working set is local-only (~1.3 GB). CI
    # must still validate every tracked source and must not silently pass if
    # a tracked source is missing. Local runs keep the full, strict audit.
    tracked_only = os.environ.get("ISL_CI_TRACKED_LANDMARKS_ONLY") == "1"
    tracked = set()
    if tracked_only:
        files = subprocess.check_output(
            ["git", "ls-files", "-z", "--", str(CLIPS.relative_to(ROOT))],
            cwd=ROOT,
        ).decode("utf-8").split("\0")
        tracked = {ROOT / path for path in files if path}

    mismatched = []
    inspected = 0
    for gloss, entry in _ready_entries():
        clip = CLIPS / (entry.get("file") or "")
        if not clip.is_file():
            if not tracked_only or clip in tracked or not entry.get("file"):
                mismatched.append((gloss, entry.get("uid"), "clip missing"))
            continue
        inspected += 1
        data = json.loads(clip.read_text(encoding="utf-8"))
        stem = Path(data.get("video_name") or "").stem
        uid = entry.get("uid") or ""
        if not (stem == uid or stem.startswith(uid + "_")):
            mismatched.append((gloss, uid, stem))
    assert not mismatched, f"reference uid does not match baked clip: {mismatched}"
    assert inspected > 0, "no ready gloss landmark sources were validated"


def test_best_cislr_row_selects_the_baked_recording():
    """The PG seed and the JSON fallback must choose the baked uid.

    `seed_clip_db.py` ranks rows with `gloss_lookup.iter_best_cislr_rows`, and
    the reference panel reads the result. If a shorter take wins over the one
    the avatar was baked from, the panel shows a different recording.
    """
    csv_path = ROOT / "Dataset" / "data" / "cislr" / "dataset.csv"
    if not csv_path.exists():
        pytest.skip("CISLR dataset is not in this checkout")

    import gloss_lookup

    def _csv_uids(path):
        import csv

        with open(path, encoding="utf-8", errors="replace") as handle:
            return {
                (row.get("uid") or "").strip()
                for row in csv.DictReader(handle)
                if (row.get("uid") or "").strip()
            }

    cislr_uids = _csv_uids(csv_path)
    cislr_entries = [
        (gloss, entry)
        for gloss, entry in _ready_entries()
        if entry.get("uid") in cislr_uids
    ]

    # The test fixture points paths.py at an empty temp data dir, so feed the
    # real ready-uids set in rather than letting gloss_lookup read the fixture.
    ready = {entry.get("uid") for _gloss, entry in cislr_entries if entry.get("uid")}
    previous = gloss_lookup._landmark_uids
    gloss_lookup._landmark_uids = ready
    try:
        best = {
            gloss: uid
            for gloss, uid, _category, _duration in gloss_lookup.iter_best_cislr_rows(csv_path)
        }
    finally:
        gloss_lookup._landmark_uids = previous
    mismatched = [
        (gloss, entry.get("uid"), best.get(gloss))
        for gloss, entry in cislr_entries
        if best.get(gloss) != entry.get("uid")
    ]
    assert not mismatched, f"seed would pick a different recording: {mismatched}"
