"""Non-destructive smoke checks against a private staging/production URL.

Run from project root with the backend venv, e.g.:
    python scripts/smoke_production.py --url http://localhost:8082 \
        --origin https://isl-release-qa.example --audio path/to/test.wav
Only send synthetic/demo text and optional authorized audio. No API key needed.
"""
import argparse
import json
import re
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from websockets.sync.client import connect

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--url", default="http://localhost:8082")
parser.add_argument("--origin", help="Configured HTTPS origin for the WebSocket handshake")
parser.add_argument("--audio", type=Path, help="Optional synthetic English speech test WAV")
args = parser.parse_args()
base = args.url.rstrip("/")
client = httpx.Client(base_url=base, timeout=180)
ready = client.get("/api/ready")
ready.raise_for_status()
checks = ready.json()["checks"]
assert all(checks.values()), checks
print("Readiness:", checks)

for path in ("/api/history", "/api/sessions", "/api/ratings/summary", "/api/evaluation/runs"):
    assert client.get(path).status_code == 401, path
assert client.get("/docs").status_code == 404
assert client.get("/unity/palm-qa-20261226.html").status_code == 404
contract = (root / "frontend/src/components/unityPlayback.js").read_text(encoding="utf-8")
player = re.search(r"UNITY_PLAYER_URL = '([^'?]+)", contract).group(1)
for path in ("/", player, "/unity/mesh-variants/model_isl_palm_pose_candidate.vrm",
             "/animations/anim_rest.json", "/animations/anim_gloss_congratulations.json"):
    with client.stream("GET", path) as response:
        assert response.status_code == 200, (path, response.status_code)

for phrase in ("congratulations", "help me", "food", "सुप्रभात", "I need water"):
    start = time.monotonic()
    r = client.post("/api/translate", json={"text": phrase, "use_rag": True, "top_k": 5})
    r.raise_for_status()
    data = r.json()
    assert data.get("animation_url") or data.get("animation_clips"), phrase
    if phrase.startswith("स"):
        assert data["translation"]["translated_text"].lower() == "good morning"
    print(ascii(phrase), "=>", data["gloss_sequence"], f"{time.monotonic()-start:.2f}s")
coverage = client.get("/api/coverage").json()
assert not coverage["missing_glosses"]
print("Canonical coverage:", coverage["sentences"], coverage["unique_glosses"])

parsed = urlsplit(base)
ws_url = ("wss" if parsed.scheme == "https" else "ws") + "://" + parsed.netloc
origin = args.origin or f"{parsed.scheme}://{parsed.netloc}"
with connect(ws_url + "/api/pipeline/ws", origin=origin, open_timeout=15) as ws:
    ws.send(json.dumps({"input_mode": "text", "text": "good morning", "use_rag": True}))
    for _ in range(20):
        msg = json.loads(ws.recv(timeout=120))
        if msg.get("stage") == "complete":
            assert msg["status"] == "done", msg
            print("WebSocket:", msg["result"]["gloss_sequence"])
            break
    else:
        raise RuntimeError("No terminal WebSocket result")
try:
    with connect(ws_url + "/api/avatar/ws", origin=origin, open_timeout=15):
        raise AssertionError("Legacy broadcast socket remained available")
except AssertionError:
    raise
except Exception:
    print("Legacy broadcast socket rejected")

if args.audio:
    start = time.monotonic()
    response = client.post("/api/pipeline",
        files={"file": (args.audio.name, args.audio.read_bytes(), "audio/wav")},
        data={"use_rag": "true", "language": "en"})
    response.raise_for_status()
    data = response.json()
    assert data.get("transcript") and (data.get("animation_url") or data.get("animation_clips"))
    print("Speech:", data["transcript"], "=>", data["gloss_sequence"],
          f"{time.monotonic()-start:.2f}s")
print("Smoke checks passed.")
