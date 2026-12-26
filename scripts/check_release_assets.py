"""Read-only release preflight: required runtime assets, no model downloads."""
import json
import re
from pathlib import Path

root = Path(__file__).resolve().parents[1]
contract = (root / "frontend/src/components/unityPlayback.js").read_text(encoding="utf-8")
player = re.search(r"UNITY_PLAYER_URL = '([^'?]+)", contract).group(1)
player_path = root / "frontend/public" / player.lstrip("/")
build = player_path.parent / "Build"
required = [
    player_path, root / "frontend/public/unity/mesh-variants/model_isl_palm_pose_candidate.vrm",
    root / "backend/animations/anim_rest.json",
    root / "ISL_MediaPipe/sentence_mapping.json", root / "ISL_MediaPipe/gloss_landmarks.json",
    root / "backend/models/isl_gloss_t5/config.json",
    root / "backend/models/isl_gloss_t5/model.safetensors",
    root / "backend/models/faster-whisper-large-v3-turbo/model.bin",
    *[build / (player_path.parent.name + suffix)
      for suffix in (".loader.js", ".data.unityweb", ".framework.js.unityweb", ".wasm.unityweb")],
]
missing = [str(p.relative_to(root)) for p in required if not p.is_file() or p.stat().st_size == 0]
mapping = root / "ISL_MediaPipe/sentence_mapping.json"
if mapping.is_file() and not json.loads(mapping.read_text(encoding="utf-8")):
    missing.append("sentence mapping is empty")
if len(list((root / "backend/animations").glob("anim_gloss_*.json"))) < 4700:
    missing.append("incomplete dictionary bake corpus")
if missing:
    print("Release blocked: " + "; ".join(missing))
    raise SystemExit(1)
print("Required release assets present (not a substitute for real inference, licence or linguistic validation).")
