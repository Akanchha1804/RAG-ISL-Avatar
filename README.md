# RAG-ISL-Avatar

**English or Hindi in. ISL glosses and 3D avatar playback out.**

[![CI](https://github.com/Akanchha1804/RAG-ISL-Avatar/actions/workflows/ci.yml/badge.svg)](https://github.com/Akanchha1804/RAG-ISL-Avatar/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

![The app translating सुप्रभात: Hindi input, translated English, ISL glosses and the avatar mid-sign](Docs/assets/demo.png)

A final-year accessibility project that runs on a laptop: English or Hindi
text (or English speech) goes in, the pipeline translates Hindi to English,
converts the sentence into Indian Sign Language glosses — retrieval first, a
fine-tuned Flan-T5 second — and retargets recorded sign motion onto a VRM
avatar. It reports what it could *not* sign instead of dropping words, and the
whole stack runs on CPU.

The defensible capability is **recorded sentence retrieval and replay**. Novel
sentences fall back to **experimental gloss-by-gloss playback**: isolated
recorded signs in sequence, not a fluent ISL translation. This is a demo, not
a substitute for a human interpreter, and it has not been validated with Deaf
signers.

## 60-second demo

1. **Windows:** double-click `start-dev.bat`. It picks a free port, waits for
   the API, warms the models, and opens <http://localhost:5173>.
2. Click one of the four demo sentences under the text box:
   `hi how are you` · `help me` · `do not worry` · `congratulations`. The two
   extra chips (`are you free today`, `can you repeat that please`) and the
   Hindi chip are verified alternatives if there is time.
3. Follow the panel: input → `TRANSLATED (HI → EN)` (Hindi only) → ISL glosses
   in ISL order → avatar. The composed path is labelled `Experimental gloss
   playback`; a curated sentence plays its sentence-level capture with a
   neutral face. The Hindi chip uses the composed path.
4. **Voice works too.** Click `Voice Input`, speak, and press the square button
   to stop (recording stops by itself after 30 s). The clip is transcribed
   on-device (`large-v3-turbo`, CPU) and sent through the same pipeline. Whisper
   loads in about 10 s at startup, then runs at roughly a tenth of real time, so
   a 2 s sentence takes ~25 s — the spinner stays up until the glosses arrive.
   The microphone is only exposed on a secure origin, so use
   `http://localhost:5173` on the host machine (or HTTPS); a LAN URL such as
   `http://192.168.1.15:5173` shows a "needs a secure page" hint instead.

What the demo shows:

- **Hindi → English → ISL** in one request: `सुप्रभात` → *Good morning* →
  `MORNING GOOD`.
- **ISL word order from the gloss model**, not English order: *are you free
  today* → `TODAY YOU FREE`.
- **Non-manual markers (composed playback):** WH questions raise the brows,
  negation furrows them, timed to the sign they accompany. Recorded sentence
  clips keep a neutral face because the corpus has hand landmarks only.
- **Honest coverage:** when a gloss has no recorded motion the panel says
  `Playing 2 of 3 gloss clips` and names the missing word.
- **Coarticulation:** back-to-back clips crossfade at the wrist when the jump is
  small, with a neutral pass at sentence edges.

## How it works

```text
text / speech
   │  (Hindi) OPUS-MT hi→en
   ▼
glossing ── FAISS retrieval of 101 curated sentences (≥0.75 similarity)
   │      └─ else fine-tuned Flan-T5 → token-validated → word-by-word fallback
   ▼
animation resolver ── sentence landmark file, else per-gloss clip playlist
   ▼
WebSocket / REST → React + Unity WebGL avatar
```

1. **Retrieve** with `all-MiniLM-L6-v2` and FAISS (`similarity = 1/(1+L2)`); a
   hit at or above `0.75` reuses that sentence's curated glosses and landmark
   file. Retrieved examples are deliberately *not* injected into the T5 prompt —
   the few-shot wrapper made the model stitch retrieved glosses together.
2. **Generate** with the fine-tuned T5 on the bare training-format prompt,
   accepting a sequence only when every token appears in the input; otherwise
   fall back word by word.
3. **Normalize** every non-curated token onto a canonical CISLR gloss (`hi` →
   `namaste`, `going` → `go`, be-verbs dropped) so it resolves wherever a
   recorded sign exists.
4. **Resolve + retarget** onto the avatar: retargeters cluster detections and
   assign hands by nearest wrist instead of trusting MediaPipe's handedness
   label, hold brief dropouts for 0.5 s, and crossfade between clips.

The long version (and the data-repair story behind the landmarks) is in
[Architecture](#architecture) and [Landmark hygiene](#landmark-hygiene).

## What works, and what does not

| Works | Not yet |
|---|---|
| English + Hindi text; English speech | Languages other than Hindi/English |
| 101 curated sentences; **101/101 fully covered by recorded motion** | 5 of 4,784 dictionary entries have no source landmarks |
| **Recorded sentence playback** (one source clip) | Composed playback is experimental — isolated clips, not fluent ISL |
| Experimental per-gloss playback, with named misses | Fingerspelling unknown words — source-frame audited, not native-signer verified |
| NMM (brow raise/furrow) timed per gloss in composed playback | Full ISL grammar/word-order rules — needs signer validation |
| One-handed sources replay faithfully | Two-handed output for a one-handed source — that would invent signs |
| Clip crossfades and dropout holds | Reference footage is 10 GB and is not checked in |
| Web avatar + Unity WebGL | Unity artifact is git-ignored and needs a Unity licence to rebuild; no PlayMode CI |
| History via Postgres, degrades gracefully without it | No end-user auth; no Deaf comprehension study |

The coverage table below has the exact numbers and how to reproduce them.

### Scope and limits

- **Not fluent ISL.** Composed playback concatenates isolated gloss clips. It
  does not add ISL grammar, spatial agreement, or non-manual grammar beyond the
  timed brow raise/furrow.
- **One-handed source clips.** Many recorded signs use one hand; the signer's
  other hand rests at the hip. The avatar copies the source. Making the resting
  hand sign would invent language. Every per-gloss clip now carries body pose
  (`output_landmarks_pose/gloss_*.json`), so the idle arm is placed from the
  signer's own shoulder/elbow/wrist instead of freezing in the previous clip's
  position, and which arm is signing is decided by the pose wrists rather than
  the detector's handedness label.
- **Recorded clips keep a neutral face.** The corpus has hand landmarks only,
  so the avatar does not add a synthetic brow marker to a recorded sentence.
  Composed playback applies the timed NMM channel.
- **Not validated with Deaf signers.** There has been no comprehension study;
  treat the output as a visualisation of retrieved sign footage, not an
  accessibility substitute.
- **Coverage is nearly complete.** All 101 curated sentences are fully covered by
  per-gloss motion, and 4,779 of 4,784 dictionary entries have a baked clip.
  The five entries with no usable footage (`brave`, `fir`, `heavier`, `pump`,
  `waist`) are named in the coverage report and never faked. Tokens outside the
  dictionary are fingerspelt letter by letter when the reviewed A–Z alphabet is
  present.

## Quick start

### Windows: one click

```bat
start-dev.bat
```

Uses `backend\.venv`, does not reinstall packages, picks port `8000` or `8010`
if 8000 is taken, waits for `/api/health`, pre-warms the models with one
translation, starts Vite with the matching proxy, and opens the browser. Node
is required for the frontend; the launcher prints the install link if it is
missing.

### Manual

Python **3.12+** (numpy's floor) and Node **22+** (CI uses 24).

```bash
# Backend
cd backend
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt      # Windows
# source .venv/bin/activate && pip install -r requirements.txt   # macOS/Linux
.venv\Scripts\python serve.py --host 127.0.0.1 --port 8000 --strict-port

# Frontend (second terminal)
cd frontend
npm ci
npm run dev        # http://localhost:5173
```

If port 8000 is occupied, start uvicorn on 8010 and point Vite at it:
`$env:ISL_BACKEND_URL = "http://127.0.0.1:8010"` before `npm run dev` (the
one-click launcher does this automatically).

### Another device on the same Wi-Fi

Vite listens on the development LAN while the backend remains loopback-only. A phone or a second computer can open the proxied UI. Run `ipconfig` on the host and use the **IPv4 Address** of the Wi-Fi
adapter:

```text
http://192.168.1.15:5173      # UI — Vite proxies /api, so this is all you need
```

Only port 5173 has to be reachable for the app itself; the proxy on the host
forwards `/api`, `/landmarks`, `/clips` and `/avatar` (WebSocket included) to the
backend. `start-dev.bat` prints both URLs when it starts.

Voice input is the one exception: browsers only expose the microphone on a
secure origin, so over plain `http://<lan-ip>:5173` the mic button reports that
it needs a secure page. Use text from the second device, or put the UI behind
HTTPS (a tunnel such as `cloudflared`/`ngrok` is the quickest route) if the mic
has to work there.

If the second device times out, in this order:

1. **Windows Firewall** blocks the inbound port by default. Approve the prompt
   the first time Node/Python starts, or add the rule once from an
   **Administrator** terminal:

   ```powershell
   New-NetFirewallRule -DisplayName "ISL Avatar dev" -Direction Inbound `
     -Protocol TCP -LocalPort 5173 -Action Allow -Profile Private
   ```

2. **Network profile** — if the Wi-Fi is marked *Public*, Windows applies
   stricter rules; set it to *Private* (Settings → Network → Wi-Fi → Private).
3. **Client isolation** — guest/corporate Wi-Fi often drops device-to-device
   traffic even when the firewall is open. Use a phone hotspot or a normal home
   network for the demo.

Docker publishes the frontend on loopback by default. For public deployment, use the strict production overlay and a trusted HTTPS reverse proxy described in [Docs/PRODUCTION.md](Docs/PRODUCTION.md). Do not expose the database or backend API directly.

```bash
# Tests — no GPU and no real models required
cd backend
.venv\Scripts\python -m pytest -q    # API, pipeline, retrieval, eval metrics,
                                     # path resolution, landmark hygiene
cd ../frontend
npm test                             # vitest + jsdom: gloss panel, text input,
                                     # websocket reconnect, config
```

The metrics tests and eval harnesses also need the WordNet corpus, a one-time
download: `python -m nltk.downloader wordnet omw-1.4` (without it that one
metric skips).

### Docker

```bash
cp .env.example .env          # set a real POSTGRES_PASSWORD
docker compose up -d          # start; build only when the image really changed
# frontend http://localhost:5173, API http://localhost:8000
```

Rebuild deliberately, not on every start:

| Change | Command |
|---|---|
| Backend Python source | `docker compose up -d --build backend` |
| Frontend source | `docker compose up -d --build frontend` |
| `backend/requirements.txt` or `backend/Dockerfile` | `docker compose build backend` then `docker compose up -d` |
| A bake completed | **No rebuild.** `backend/animations` is already a read-only bind mount. |
| Troubleshooting only | Add `--no-cache` / `--pull` only with a stated reason and a storage preflight. |

The default backend image deliberately excludes `backend/animations` (4.5 GB of
JSON) to keep rebuilds small. Use `docker/Dockerfile.animations` only for a
deployment that cannot mount the corpus. See `Docs/STORAGE.md` for the full
storage policy and monitoring commands.

The compose stack includes PostgreSQL on host port `5433`, healthchecks, and
read-only mounts for landmarks, mapping data, gloss ranking, the baked avatar
clips (`backend/animations`), and the model directory. The backend entrypoint
applies Alembic migrations before serving, runs as a non-root user, and the
healthcheck uses the strict `/api/ready` endpoint. Ports and binds are
overridable through `.env` (`POSTGRES_PORT`, `BACKEND_PORT`, `FRONTEND_PORT`,
`BACKEND_BIND`); see [`.env.example`](.env.example) and
[`Docs/SECURITY.md`](Docs/SECURITY.md) for the security controls.

The Unity WebGL player is committed under `frontend/public/unity/`, so the
frontend image contains the primary renderer without a Unity licence. The
fine-tuned T5 checkpoint is **not** in git; place it at
`backend/models/isl_gloss_t5/` or the service starts degraded (set
`ISL_REQUIRE_MODELS=0` to allow that deliberately). The two small text models
(MiniLM and OPUS-MT) are baked into the image, so the first translation does not
wait on a Hugging Face download. Full production steps, backup, Render, and
troubleshooting: `Docs/DEPLOYMENT.md`.

CI builds both images and smoke-starts them on every push, so a broken
Dockerfile cannot reach `main` unnoticed.

### Database

The app expects PostgreSQL at `isl_user` / `isl_password`, database
`isl_avatar`, on the host port the backend can reach (compose maps `5433`).
Set `POSTGRES_PASSWORD` in `.env` for a new database; an existing volume keeps
the password it was initialised with (see `Docs/SECURITY.md` for rotation).

**Without Docker:** a bare local PostgreSQL listens on 5432, so override the
URL rather than editing the repo:

```bash
$env:DATABASE_URL = "postgresql+asyncpg://isl_user:isl_password@localhost:5432/isl_avatar"
```

Create the role/database once:

```sql
CREATE ROLE isl_user LOGIN PASSWORD 'isl_password';
CREATE DATABASE isl_avatar OWNER isl_user;
```

Then apply the schema (same env var, so Alembic and the app target the same
server):

```bash
cd backend
python -m alembic upgrade head
```

A missing database degrades development gracefully: `/api/history` returns a
degraded payload and translation logging is skipped (logged as
`[DB] Translation log skipped (non-fatal)`). In the production Compose stack
this is not the intended mode: the entrypoint applies migrations first and
`/api/ready` returns 503 until Postgres is reachable.

### Voice (STT)

Speech runs on `faster-whisper` with `large-v3-turbo` (int8, CPU). The backend
uses `backend/models/faster-whisper-large-v3-turbo/` when that directory holds a
`model.bin`, and otherwise downloads the model into the Hugging Face cache on
first use. A half-written cache entry is a common failure: the request then
spends minutes completing a 1.6 GB download and the UI times out. If voice is
slow or hangs, check `backend/models/.../model.bin` exists (1,617,884,929 bytes)
or clear the cache under `%USERPROFILE%\.cache\huggingface\hub`.

To fetch the weights explicitly (one time, ~1.6 GB, resumable):

```bash
cd backend
.venv\Scripts\python -c "from faster_whisper.utils import download_model; download_model('mobiuslabsgmbh/faster-whisper-large-v3-turbo', local_dir='models/faster-whisper-large-v3-turbo')"
```

| Env var | Default | Purpose |
|---|---|---|
| `STT_MODEL_SIZE` | `large-v3-turbo` | Hub name (`small` is ~4× faster, worse Hindi) |
| `STT_MODEL_PATH` | — | Explicit local model directory, wins over everything |
| `ISL_WARMUP_STT` | `0` | Load Whisper in the background at startup (`start-dev.bat` sets `1`) |

Whisper is warmed in the background even when `ISL_WARMUP_MODELS=0` (the demo
launcher's fast-start path) as long as `ISL_WARMUP_STT=1`, because the voice tab
is enabled.

Frontend API base defaults to **same-origin** (proxied by Vite in dev and
nginx in Docker). Set `VITE_API_URL` only when the backend is on another host —
see `frontend/.env.example`. Landmark and avatar URLs follow it too, so a
cross-origin build can still load clips.

## Architecture

**Retrieve-then-generate:** sentences are embedded with `all-MiniLM-L6-v2`, searched in FAISS (distance converted with `similarity = 1/(1+L2)`), and the index is built from the **train split only** (`backend/data/splits.json`), so evaluation sentences cannot be retrieved. With a context-capable checkpoint (`prompt_format=context_v1` in `TRAINING_INFO.txt`), RAG ON passes the retrieved English/ISL pairs into the same T5 that RAG OFF calls without them — the only difference between the two conditions is the context block. Generation is accepted only when every token appears in the input, else a word-by-word fallback. Legacy checkpoints (no marker) cannot read the context prompt; for those the pipeline keeps a clearly labelled `rag_mode=curated_lookup` shortcut so the demo still works, and evaluation passes `allow_exact_match=false` so neither that shortcut nor the exact lookup can be scored as a translation. All model/fallback paths are normalized onto canonical CISLR gloss tokens (`hi` → `namaste`, `going` → `go`, be-verbs dropped) so a token resolves to a canonical gloss wherever a recorded sign exists. The viewport shows only the project's VRM avatar: it signs the sentence landmark file when one exists, and otherwise signs per-gloss landmark clips (`/landmarks/gloss_<gloss>.json`, built by `ISL_MediaPipe/batch_gloss_landmarks.py`) in sequence. Full pipeline: STT → retrieval → generation → animation resolution → WebSocket/REST response.

**Measured status (not aspirational):** over 30 held-out sentences (test+val) RAG ON and RAG OFF produce **identical glosses on all 30** (exact 0.967, 29/30; BLEU 93.23 both), and RAG ON costs about 35–45 ms more per sentence for retrieval plus the longer prompt. The prompt carries at most 2 retrieved pairs — the checkpoint's trained shape and Slide 13's "2–3" — while `top_k` (default 5) still controls how many neighbours are retrieved for evidence. Retrieval neighbours are weak at this corpus size (mean top-1 similarity ~0.50), so the block mostly reinforces ordering the model already picks. One ON sentence is rejected by the faithfulness guards and falls back to the labelled rule-based path; its output matches the reference exactly. The single remaining exact miss is a clause-ordering disagreement with the curated reference (`i am fine. thank you sir`), shared by both arms. See `Docs/EVALUATION.md` for tables, per-stage latency, and reproduction commands.

## API summary

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Service name/version |
| `/api/transcribe` | POST | Audio (multipart `file`) → text |
| `/api/translate` | POST | Text → gloss sequence (`use_rag`, `top_k`, `allow_exact_match`; response carries `rag_mode`, `context_examples`) |
| `/api/animate` | POST | Gloss sequence → clip playlist |
| `/api/pipeline` | POST | Full pipeline from an audio file (REST fallback for the WS path) |
| `/api/search` | GET | Raw FAISS retrieval (`?q=&top_k=`) |
| `/api/sentences` | GET | All mapped corpus sentences |
| `/api/gloss-vocabulary` | GET | CISLR gloss vocabulary (uid/category/duration) |
| `/api/history` | GET | Paginated translation history (degrades if the DB is down; `X-API-Key` when configured) |
| `/api/sessions` | GET | Recent interactive sessions + turn counts (degrades if the DB is down; `X-API-Key`) |
| `/api/ratings` | POST | Record a reviewer 1–5 fluency rating for a gloss sequence |
| `/api/ratings/summary` | GET | Stored rating counts and means, split by RAG condition (`X-API-Key`) |
| `/api/evaluation/runs` | GET | Persisted RAG ON/OFF evaluation runs (`X-API-Key`) |
| `/api/health` | GET | Model/DB/mount status |
| `/api/pipeline/ws` | WS | Full pipeline with stage streaming |
| `/api/avatar/ws` | WS | Avatar protocol (file URL / landmark update metadata; data via HTTP `/landmarks/...`) |
| `/landmarks/{file}` | GET | Sentence landmark JSON (corpus sentences) |
| `/clips/{uid}.mp4` | GET | Per-gloss CISLR sign video (local dataset) |
| `/clips_web/{uid}.mp4` | GET | Same clip transcoded to H.264 on first request (browser-playable) |
| `/animations/{file}.json` | GET | Baked per-frame bone rotations for the avatar |
| `/api/fidelity` | GET | Measured avatar-vs-signer handshape agreement per gloss |
| `/avatar/model.vrm` | GET | Project VRM avatar model (driven by landmark sequences in the viewport) |

Similarity exact match = `1.0`; threshold for the extractive shortcut = `0.75`.
Full spec: `Docs/Description/05_API_Specification-1.md`.

## Project layout

- `backend/` - FastAPI app, RAG, gloss generator, animation resolver, tests (`backend/tests/`, run in CI)
- `frontend/` — React + Vite UI
- `ISL_MediaPipe/` — offline landmark extraction: `batch_process.py` (video → landmark JSON + `sentence_mapping.json`), `generate_mapping.py` (mapping repair), `scripts/`
- `ISL-3D Avatar/` — Unity 6 + UniVRM project: the avatar model (`model_isl.vrm`), the retargeter (`Assets/Scripts/SignRetarget.cs`), the baker (`Assets/Editor/SignBake.cs`), and the WebGL player (`Assets/Scripts/SignWebPlayer.cs`, built by `Assets/Editor/BuildWebGL.cs`). See [Avatar animation](#avatar-animation).
- `Dataset/` — ISL-CSLTR and CISLR corpora (10 GB, gitignored)
- `Docs/Description/` - SRS, system design, API spec, test plan
- `notebooks/` — data augmentation and Flan-T5 fine-tuning scripts (run on Colab)

## Regenerating landmarks

```bash
# Optional: ISL_CSLTR_DIR=<path to ISL_CSLRT_Corpus> to override auto-detection
cd ISL_MediaPipe
python batch_process.py      # writes output_landmarks/*.json + sentence_mapping.json
python generate_mapping.py   # optional repair; validates content, not just existence
```

`batch_process.py` keeps MediaPipe timestamps increasing **across** videos and
marks a sentence `ready` only when the written file actually contains hand
landmarks. The current corpus yields 101/101 sentences with usable landmarks
(min detection rate 0.72, mean 0.96).

## Training note

`backend/models/isl_gloss_t5/` holds the fine-tuned weights but is **not**
checked in. Fine-tune via `notebooks/finetune_t5.py` (Colab) and drop the
weights there. Without them, `/api/translate` still works by falling back
(RAG extractive / word-by-word) and `GET /api/health` reports
`"t5_model": "not loaded"`.

The shipped weights predate the `CONGRATULATIIONS` → `CONGRATULATIONS`
correction in `augmented_glosses.csv` (the misspelling was flagged by
`backend/eval/flag_references.py` and reached the corpus CSV, both
`sentence_mapping.json` copies, the eval references and the training data), so
the model path can still emit the old spelling. Re-run the fine-tune to bring
the weights in line with the data; the curated/RAG path is already correct.

## Coverage

How much of the language the avatar can actually sign, as opposed to how much
the pipeline can gloss. Numbers come from `backend/eval/results/` and
`ISL_MediaPipe/output_landmarks/`; re-run `backend/eval/run_all.py` to refresh.

| | |
|---|---|
| Curated corpus sentences (what RAG can retrieve) | 101 |
| Sentences signable end to end with per-gloss clips | **101** (0 partial, 0 none) |
| Per-gloss landmark clips | **4,779** |
| Landmark files total (incl. sentence-level) | 4,879 |
| Tokens in the 101-sentence corpus with per-token motion | **100%** |
| Tokens with CISLR reference footage | 93.4% |
| CISLR gloss vocabulary | 4,765 |
| Full dictionary entries with a bake | **4,779 of 4,784 (99.9%)** |

Every dictionary entry with usable footage now has a baked clip. Five entries
(`brave`, `fir`, `heavier`, `pump`, `waist`) have no usable source landmarks;
they are reported by name as `no_landmarks`, never filled with a stand-in
handshape. The 101 curated sentences still sign end to end gloss by gloss.
Input that resolves onto a corpus sentence plays in full; a token with no bake
is reported as unsupported rather than silently skipped (`_playable` in
`retrieval.py`), and the result panel says `Signed N of M glosses` and names
the words with no motion. Unknown words, names, and abbreviations are
fingerspelt with the reviewed A–Z clips when the alphabet is complete; see
[Docs/FINGERSPELLING.md](Docs/FINGERSPELLING.md).
The composition backlog is `missing_bake_top` in `animation_eval.json`
(empty for the curated corpus; a novel gloss with no bake appears here).
`backend/tests/test_coverage_gate.py` fails if any of these numbers drops.

The CISLR videos behind `/clips` (10 GB) and the Flan-T5 weights are not
checked in, so a fresh clone runs without reference footage and with
`"t5_model": "not loaded"`.

### Landmark hygiene

The MediaPipe pass trusted the tracker's per-frame handedness label and kept
every detection it emitted, which produced two artefacts that reached the
avatar: a label that flipped mid-clip (79 of the per-gloss clips, 283
flips) and one physical hand reported twice (113 clips, 520 frames). The web
and Unity retargeters bucket hands by that label, so a flip moved the sign to
the other arm - across the body, into the space the resting hand occupied - and
a duplicate drove two arms to the same place. That was the overlapping
hands in composed playback.

`ISL_MediaPipe/clean_landmarks.py` repairs the data in place: merge duplicate
detections, stabilise labels, keep one hand per frame in strongly
single-handed clips, and splice out stretches of 0.5 s or more with no
detection at all (7 clips, 242 frames) so a sign cannot freeze halfway
through. It is idempotent and prints before/after counts:
`python ISL_MediaPipe/clean_landmarks.py --apply`.
`backend/tests/test_landmark_hygiene.py` re-audits all 288 clips in CI, so a
regenerated dataset cannot quietly reintroduce the artefacts or the dead
stretches.

Accuracy is measured, not asserted. FreiHAND's labelled evaluation split
scores the same hand model against 21-joint ground truth (300 frames: 2D
median 2.66% of image width, 16 mm similarity-aligned 3D shape error), and
`backend/eval/audit_landmark_accuracy.py` audits the clips the avatar plays
(97.9% of gloss frames contain a hand, the tracker label agrees with the
nearer pose wrist on 97.4% of instances, no label flips or duplicate-label
frames after cleaning). The ISL corpus has no landmark ground truth, so no
"accuracy on ISL" figure is claimed. Method, caveats and reproduction:
`Docs/MEDIAPIPE_ACCURACY.md`.

The hand-only pass still leaves the arm to be invented and the signing side to
the detector's label. `ISL_MediaPipe/scripts/add_gloss_pose.py --all` runs
PoseLandmarker on the same source video and merges the body pose into each
cleaned per-gloss clip (`output_landmarks_pose/gloss_*.json`), keeping the
measured handshape and frame timing. `SignRetarget` then uses the pose wrists to
decide which arm owns each hand, places the non-signing arm from the signer's
own arm, and falls back to the old IK only where pose is missing. The
`gloss_landmarks.json` mapping records the `uid` of the recording each bake was
made from, so the reference panel and the avatar cannot drift onto two
different takes of the same gloss (`backend/tests/test_gloss_source_match.py`).
`backend/tests/test_body_placement.py` checks the chest-level placement and the
resting arm on the pose-based bakes.

The retargeter that used to consume these clips (the three.js/VRM web
renderer) was removed in the animation reset: the motion never converged, so
no animation was present in that build. The landmark data, the hygiene audit
and the animation resolver were kept, and the avatar pipeline was rebuilt on
top of them — see below.

## Avatar animation

The avatar is the project's own VRM model. Unity authors the animation and also
ships the sole browser player:
`Assets/Scripts/SignRetarget.cs` drives the Unity humanoid rig from the
landmark clips, `Assets/Editor/SignBake.cs` bakes every frame's local bone
rotation to JSON, and `Assets/Scripts/SignWebPlayer.cs` replays those clips in
the Unity WebGL build under `frontend/public/unity/`. Unity is the only
renderer. Nothing Unity-related runs on the server; the WebGL player is a
static client-side asset. If it is unavailable, the UI shows a clear error.

```
ISL_MediaPipe/output_landmarks_pose/gloss_*.json   (body pose + signer hands)
        -> Unity: SignRetarget + SignBake           (Tools > ISL > Bake Sign Animations)
        -> backend/animations/anim_gloss_*.json
        -> browser: UnityAvatar.jsx (Unity WebGL only)
```

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/animations/{file}.json` | GET | Baked per-frame bone rotations |
| `/clips_web/{uid}.mp4` | GET | Source signer clip, transcoded to H.264 on first request |
| `/api/fidelity` | GET | The measurement below, so the UI can show it per gloss |
| `/api/coverage` | GET | Curated corpus + full-dictionary coverage vs. bakes the server can serve |

`backend/animations` is mounted into the backend container, so a new bake is
playable without rebuilding the image. Every deploy should prove the running
server has all of them:

```bash
python backend/scripts/verify_live_coverage.py --base-url http://localhost:8001
```

It exits non-zero and lists the missing glosses if a canonical corpus token has
no `anim_gloss_*.json` on the server. This gate covers the 101 curated
sentences (149 distinct runtime glosses), not open-vocabulary T5 output:
generated glosses outside the local footage inventory are reported per request
in `unsupported_tokens`; unknown words fall back to reviewed fingerspelling,
never to a fabricated handshape.

The CISLR source clips are MPEG-4 Part 2 (`mp4v`), which browsers cannot
decode, so `/clips_web` transcodes to H.264 with PyAV/libx264 and caches the
result in `backend/clips_web/`. The dataset itself is never modified.

### Playback: sentence clip or gloss clips

`/api/translate` and `/api/pipeline/ws` return one of two shapes, built in one
place (`attach_baked_animation` in `backend/main.py`) so the two paths cannot
drift apart:

- `animation_url` - the whole-sentence clip, when the input matched a corpus
  sentence (`anim_<sentence>.json`).
- `animation_clips` - the baked per-gloss clips in signing order, for novel
  sentences (`anim_gloss_<gloss>.json`). Glosses with no bake are left out and
  the UI says how many of the glosses are signed, so the avatar never fakes a
  sign it was not given.

A matched sentence only uses `animation_url` when the recording actually moves:
`backend/sentence_clip_quality.py` rejects a baked clip whose arm/hand bones
never travel more than 40 degrees, because a few corpus takes are rest
recordings with the hands clasped at the waist. `are you free today` is one of
them; it now composes `TODAY -> YOU -> FREE` from the real gloss clips instead of
playing a motionless sentence clip.

The player runs the list back to back, blends 0.12 s at each join, and stops on
the last frame. It does not loop: a looped sequence never reports `done`, so the
`Signing: <gloss>` label stays on the last word and the sentence restarts
forever, which reads as the avatar being stuck. `UnityAvatar` sends `loop:false`
and offers a **Replay** button (re-translating the same sentence also replays
it).
`backend/make_idle_pose.py` writes `animations/anim_rest.json`: a hands-at-sides
stance solved from the VRM skeleton. Both wrists hang beside the thighs, the
elbows keep a soft bend, and the palms turn in towards the legs with a small
finger curl. That stance is shown when a result has no baked sign and after a
sequence finishes, because the VRM's own rest pose is a T-pose. It replaces an
earlier chordal mean of every clip's first frame, which produced a half-raised,
asymmetric stance. Re-run it only when the avatar model changes; it is not
derived from the clips.

### Does the avatar sign what the signer signed?

Measured, not asserted. `backend/eval/compare_avatar_vs_signer.py` forward-
kinematics the baked quaternions through the VRM skeleton and compares
per-joint handshape angles against the same angles computed from the signer's
landmarks, over 273 gloss clips (266,970 joint samples):

| Measure | Value |
| --- | --- |
| Overall MAE | **2.53°** |
| Median error | **0.0°** |
| Within 10° / 20° | **93.1% / 97.1%** |
| Mean per-joint correlation | **0.950** |
| Median per-joint correlation | **0.964** |

`backend/eval/control_test.py` checks that the metric is not measuring generic
hand motion: the same avatar animation correlated against a *different* sign's
landmarks scores **r = 0.026**, against **r = 0.928** for its own sign.

The weakest channels are the finger MCP curls, which are the joints whose
direction is hardest to recover from 2D-recorded landmarks: `little.prox` 7.5°
and `index.prox` 7.4° mean error. Every other channel is within 4.0°, and the
distal/mid joints that carry most handshape information are at r ≥ 0.93.

**Why the MCP curl error is larger than it was (1.53° → 2.53° over the
expanded corpus).** These two channels are the only ones that depend on the
hand's *roll*, and the roll is now filtered: 3.4% of signer hand-frames report
a palm normal pointing the opposite way from the frame before, with a
well-defined palm plane, which is a mirrored detection rather than a real hand
turnover (a hand cannot turn over in 40 ms). Left uncorrected each one is a
180° hand roll for one frame — the sharpest "shaky" artefact in the animation
(982 such rolls over the corpus). Keeping the previous sign removes them (163
remain) at the cost of diverging from those frames' measurements. This is a
deliberate trade in favour of what the clip looks like, and the numbers above
are the unflattering side of it.

### Does it shake?

The signs were right but looked jittery. The cause was in the data, not the
player: the per-frame landmarks handed to the retarget had hands that teleported
between two tracks, hands that froze mid-sign while the detector dropped them,
and frames where two detections both claimed one arm and the last one won. All
of it is fixed before the bake, and the player does no smoothing, so these
measurements describe exactly what the browser plays.

Whole-corpus, per-bone `mean |Δ angular speed|` in degrees per 40 ms frame over
the baked clips:

| Measure | Before | After | Change |
| --- | --- | --- | --- |
| Median jerk | 5.804 | **4.805** | −17.2% |
| Mean jerk | 6.035 | **4.878** | −19.2% |
| 90th percentile | 9.860 | **7.511** | −23.8% |
| Frames with \|Δspeed\| > 40° | 19,071 | **12,269** | −35.7% |

Single-frame hand rolls, which are the pops that read as "shaky" — a wrist
turning 90–180° and back in 40 ms:

| Roll in one frame | Before | After |
| --- | --- | --- |
| > 90° | 982 | **163** |
| > 140° | 457 | **28** |

What was actually wrong, in the order it was found:

* `clean_landmarks.py` merged two hand detections whenever they carried the same
  label *or* sat close together. MediaPipe labels both hands of a two-handed
  sign "Right" often enough that this deleted a real hand in **787 frames of 181
  clips** (`gloss_promise` lost a hand in 34 of its 44 frames). The surviving
  label then alternated frame to frame, so the hand jumped between two tracks
  with 130–180° of roll. Merging is now by wrist distance only.
* A hand was detected on 69% of frame-sides. Gaps up to 8 frames are now bridged
  by linear interpolation of the landmarks and longer re-entries ease in over
  200 ms, instead of holding the last pose and snapping back. Boundary frames
  were 16.5% of all frames but carried 50% of the jerk (46.3° vs 9.3° per frame).
* `Apply` applied every detection that matched an arm, so when two did, the last
  in the array won and the winner alternated. Each arm now takes the single best
  claimant (nearest pose wrist, else confidence).
* Side resolution discarded real detections: a 0.08 gate rejected 3.6% of them
  and fell back to the wrong detector label, which flipped the hand 162° in
  `what_is_your_phone_number`. The gate is now 0.15, the corpus p99.9.

Of the 163 remaining >90° rolls, 125 have a measured wrist in both frames and
88 of those coincide with a wrist that also teleported more than 5% of the frame
width — the detection is spurious, not the retarget. The other 37 turn with the
wrist position almost unchanged (under 5% of the frame width), which is a hand
orientation the data really reports; separating a mirrored frame from a real
turnover there is the open problem described above.

### Is the bake reproducible?

It was not, and nothing said so. `SignRig` captures the hand's rest frame -
`RestHandRotation`, `RestForward`, `RestNormal` - when it is built for a clip,
and every retargeted wrist rotation is measured from that frame. `RestoreRest`
remembered only the hand chain, so the arm bones were left in the last frame of
the clip just baked, and the next clip captured its "rest" from a hand still
raised in another sign.

A fixed bake order hid it. Adding the two new gloss body-pose clips (MY, NAME)
shifted the order and rewrote 271 of the 286 animations. The arm values moved by
about a degree; the wrist moved far more, because it is the hand rotation that
absorbs the difference. Against the order-independent bake, **140 clips** - every
clip baked from a body pose except those early enough to start from a clean
skeleton - have a different hand world orientation, by a median of **78.6°** per
clip (p90 86.5°, worst single frame 179°). IK-only gloss clips were untouched.

`RememberArms` now puts `UpperArm` and `LowerArm` into the same rest snapshot as
the hand, so every clip starts from the model's rest pose. A diagnostic logged
the upper-arm rotation after each of the 286 clips and got one distinct value;
after that:

| Test | Result |
| --- | --- |
| Full bake run twice | 286 / 286 files byte-identical |
| Full bake with and without the two new pose clips | 284 / 284 other clips byte-identical |
| One clip baked alone vs in the corpus (`BakeSelected`) | byte-identical |

None of the existing metrics can see any of this: handshape MAE and
placement (0.081 m / 0.069 m) are unchanged by that fix, because a rigid wrist
roll leaves both the in-hand joint angles and the wrist position where they
were. "The numbers did not move" was not evidence that the bake was right.

### Where the hands go (placement)

`backend/eval/compare_placement.py` compares the avatar's wrist *and elbow* to
the signer's pose joints, shoulder-midpoint-relative, over all 100 sentence
clips:

| Measure | Value |
| --- | --- |
| Mean wrist error | **0.081 m** |
| Median / max wrist error | **0.080 m / 0.123 m** |
| Mean wrist bias X / Y / Z | **−0.022 m / −0.030 m / +0.039 m** |
| Mean elbow error | **0.069 m** |
| Mean elbow bias X / Y / Z | **−0.028 m / +0.033 m / +0.039 m** |
| Elbow angle (avatar − signer) | **+14.6° mean, 14.7° \|error\|** |

The elbow row is recent. Scoring only the elbow *angle* hides a limb that
bends correctly but sits in the wrong place, so the elbow's position is now
measured too. It is what caught the last placement bug.

### Where the arm hangs (body anchor)

MediaPipe's shoulder landmarks sit on the outside of the signer's shoulders,
343 mm apart on this corpus. This avatar's shoulder *joints* are only 208 mm
apart while its shoulder *mesh* is 400 mm across, so the rig's joints are about
65 mm inboard of where a human's are, on each side.

Hand goals used to be built as `signer's offset from their shoulder → added to
this rig's shoulder joint`. That pushed every hand outboard of where it belonged
relative to the body, and the error was then hidden by shrinking lateral
distances by 208/343 = 0.61. The shrink also squashed the arms' lateral spread:
regressing the baked wrist against the signer's over the same sentence clips gave
`avatar_x = 0.65 × signer_x`, both elbows landed ~85 mm inside the signer's, and
the forearms tucked into the torso — which is what made the arms read as short.

Goals are now anchored on the avatar's own **shoulder midpoint** and the offset
is a uniform scale by arm length (`reachScale`, ~1.02), with no per-axis term.
The regression is now `avatar_x = 1.10 × signer_x` (r = 0.982), the elbows land
within 2 cm of the signer's laterally on the three clips A/B'd frame-for-frame,
and the elbow-to-torso clearance is restored. Mean wrist error fell
0.089 m → **0.081 m** on the identical frames.

Reproduce:

```bash
cd backend
.venv/Scripts/python.exe eval/compare_avatar_vs_signer.py
.venv/Scripts/python.exe eval/compare_placement.py
.venv/Scripts/python.exe eval/control_test.py
```

### Coordinate conversion (Unity → VRM/glTF)

The baker writes the VRM skeleton's own local rotations into `backend/animations/*.json`.
Unity is left-handed and this model's left-arm bones run along local −X while
glTF runs along +X, so a naive copy of Unity's `localRotation` put every arm
~180° about X from where the signer had it (hands above the shoulders, palms
backwards). The fix is baked into the JSON once, in `SignBake.VrmFrame`:
`(x, y, z, w) → (x, −y, −z, w)` — a 180° rotation about X applied to every
bone. Applied to all 36 bones of the unposed model it reproduces the glTF rest
rotations to within float noise (worst 0.09°), so it is the frame change itself,
not a fitted correction. Converting in the player instead would split the source
of truth, so the JSON is the single source of truth for Unity playback and the Python
evaluators alike.

The same handedness issue affected the hand's palm normal: `PalmFrame` used
Unity's left-handed cross product, rolling each hand 180° about the fingers so
palms faced backwards. Fixed in `SignRetarget.cs` by building a genuine
right-handed frame and feeding the physical normal into the hand rotation. After
the fix, the avatar's palm normal matches the signer's within **2.4° mean,
0° median**.

Reproduce:

```bash
cd backend
.venv/Scripts/python.exe eval/compare_avatar_vs_signer.py
.venv/Scripts/python.exe eval/compare_placement.py
.venv/Scripts/python.exe eval/control_test.py
```

**Scope.** These numbers show the avatar reproduces the recorded signers'
handshapes. They do not show the animations are linguistically correct ISL:
that needs the ISL reviewer, and only reviewer-approved sentences may be
described as accurate signing. Novel sentences use gloss-by-gloss
concatenation and are experimental, not fluent ISL.

## Deploy notes

Docker Compose is the supported production target: nginx serves the React build
(including the committed Unity player), proxies the API/WebSocket and media
routes, the backend applies Alembic migrations before starting, and PostgreSQL
is the system of record. See `Docs/DEPLOYMENT.md`.

`render.yaml` is a secondary CPU-only Render blueprint. It provisions Postgres
and runs migrations, but Render has no local model directory: set
`T5_MODEL_URL` (and `T5_MODEL_SHA256`) to a hosted checkpoint bundle, then set
`ISL_REQUIRE_MODELS=1`. Without that it is an explicitly degraded word-by-word
deployment. The frontend can be served as a static build with `VITE_API_URL`,
or by the Compose nginx image, which is preferred for the same-origin proxy.

## License / scope

MIT - see `LICENSE`.

Academic final-year project. No auth or rate limiting in demo scope; CORS is
`*`, so do not expose it publicly without adding both (see API spec §5).


### Production release

Use [Docs/PRODUCTION.md](Docs/PRODUCTION.md) for the secure Unity-only Docker deployment and release acceptance criteria. The local demo and public release have different configuration; do not use demo credentials publicly.
