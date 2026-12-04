"""Reviewed Indian Sign Language alphabet clips, separate from word signs.

Never derive a letter from a same-named word sign (notably the pronoun I).
A word is scheduled atomically: all letters must be available and reviewed.
"""
import json
import math
import re
from pathlib import Path

MANIFEST_PATH = Path(__file__).parent / "fingerspelling" / "manifest.json"
MAX_WORD_LENGTH = 32


def reviewed_alphabet(animation_dir: Path) -> dict:
    try:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        if manifest.get("language") != "Indian Sign Language":
            return {}
        entries = manifest.get("letters", {})
        if not isinstance(entries, dict):
            return {}
    except (OSError, ValueError, AttributeError):
        return {}
    alphabet = {}
    for letter, entry in entries.items():
        if not re.fullmatch(r"[A-Z]", letter) or not isinstance(entry, dict):
            continue
        name = entry.get("file", "")
        if (entry.get("reviewed") is not True or not entry.get("reviewed_by")
                or not entry.get("source") or not isinstance(name, str)
                or name != f"fingerspell_{letter.lower()}.json"):
            continue
        path = animation_dir / name
        if path.is_symlink() or path.resolve().parent != animation_dir.resolve():
            continue
        try:
            clip = json.loads(path.read_text(encoding="utf-8"))
            frames = clip["frames"]
            fps = clip["fps"]
            if not isinstance(fps, (int, float)) or not math.isfinite(fps) or not 1 <= fps <= 120:
                continue
            if not isinstance(frames, list) or not 2 <= len(frames) <= 1200:
                continue
            for frame in frames:
                bones = frame["bones"]
                if not isinstance(bones, list) or not bones:
                    raise ValueError("empty frame")
                for bone in bones:
                    if not isinstance(bone["name"], str) or not bone["name"]:
                        raise ValueError("missing bone name")
                    values = [bone["rotation"][axis] for axis in "xyzw"]
                    if any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
                        raise ValueError("invalid quaternion")
                    if not 0.9 <= sum(v * v for v in values) <= 1.1:
                        raise ValueError("unnormalized quaternion")
            if clip.get("frameCount", len(frames)) != len(frames):
                continue
        except (OSError, ValueError, KeyError, TypeError):
            continue
        alphabet[letter] = f"/animations/{name}"
    return alphabet


def spell_word(word: str, alphabet: dict) -> tuple[list, dict | None]:
    if not re.fullmatch(r"[A-Za-z]+", word) or len(word) > MAX_WORD_LENGTH:
        return [], {"word": word, "reason": "unsupported_characters_or_length"}
    letters = list(word.upper())
    missing = sorted(set(letters) - alphabet.keys())
    if missing:
        return [], {"word": word, "reason": "missing_reviewed_letters", "missing_letters": missing}
    clips = [
        {"gloss": word, "url": alphabet[letter], "kind": "fingerspelling",
         "letter": letter, "letter_index": i}
        for i, letter in enumerate(letters)
    ]
    return clips, None
