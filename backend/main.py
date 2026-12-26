"""
ISL Avatar Backend - FastAPI Application

Pipeline (stages are separate functions so REST and WebSocket share them):

    Speech/Text
      -> 1. STT                (stage_transcribe)
      -> 1b. Translation       (stage_translate, Hindi->English; English passthrough)
      -> 2. Sentence retrieval (stage_retrieve)      [only when use_rag=True]
      -> 3. Gloss generation   (stage_generate)      [receives retrieved context]
      -> 4. Animation resolve  (stage_resolve_animation)  (gloss -> clip playlist)
      -> 5. Landmark/clip delivery (REST response, WS broadcast, Unity HTTP fetch)

RAG architecture: retrieval runs BEFORE generation and, when the checkpoint
was trained for the structured context prompt, the retrieved English/ISL
pairs are passed into the same model. use_rag=False calls that model without
context, so an ON/OFF comparison changes only the context block.

Legacy checkpoints (no prompt_format marker) cannot read the context prompt;
for those, a high-confidence retrieval hit reuses the curated glosses and the
response is labelled rag_mode="curated_lookup". `allow_exact_match=False`
(used by evaluation) disables both the exact lookup and that legacy shortcut.

Similarity convention (similarity.py): similarity = 1 / (1 + L2 distance),
range (0, 1]; exact corpus match reports 1.0 (distance 0).
"""

import json
import os
import asyncio
import threading
import re
from pathlib import Path
from typing import Optional
from urllib.parse import quote
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, HTTPException, Query, WebSocket, WebSocketDisconnect, BackgroundTasks, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse

from database import engine, Base, AsyncSessionLocal
from crud import log_translation_background
from limits import (
    MAX_AUDIO_BYTES,
    MAX_AUDIO_B64_CHARS,
    MAX_SESSION_ID_CHARS,
    MAX_TEXT_CHARS,
    MAX_WS_CONNECTIONS,
)
from paths import get_paths
from security import (
    RateLimitMiddleware,
    RequestSizeLimitMiddleware,
    SecurityHeadersMiddleware,
    cors_settings,
    docs_enabled,
    origin_allowed,
    require_admin_key,
    startup_warnings,
    production_mode,
    allow_legacy_avatar,
    validate_production_config,
    client_key,
)
from schemas import (
    TextInput,
    RatingInput,
    TranslationResponse,
    AnimateRequest,
    AnimateResponse,
    GlossEntry,
)
from similarity import exact_match_similarity, EXTRACTIVE_MATCH_THRESHOLD
from sentence_clip_quality import has_identifiable_signing

# =====================================================
# PATHS (DATA_DIR mechanism, resolved explicitly in paths.py)
# =====================================================

_paths = get_paths()
BACKEND_DIR = _paths.model_dir.parent.parent
DATA_DIR = _paths.data_dir
LANDMARKS_DIR = _paths.landmarks_dir
MAPPING_FILE = _paths.mapping_file
CISLR_VIDEOS_DIR = _paths.cislr_videos_dir
# The VRM avatar model shipped with the project (single source of truth;
# served read-only so the web viewport can load the actual avatar). Resolved
# via paths.py so both the DATA_DIR layout and the backend-local copy the
# Docker image carries are honoured.
VRM_MODEL_PATH = _paths.vrm_model

# Baked avatar animations authored in Unity (per-frame bone rotation JSON).
# Served to the Unity WebGL player at runtime. Bake with
# Tools > ISL > Bake Sign Animations in the Unity Editor.
ANIMATIONS_DIR = BACKEND_DIR / "animations"

# Pose landmarks carry the source `video_name` for each sentence clip, and the
# original ISL-CSLTR sentence videos let the UI show the actual footage behind
# a sentence-level bake instead of unrelated per-gloss dictionary clips. Both
# are optional (the source corpus is not shipped in the backend image).
POSE_LANDMARKS_DIR = DATA_DIR / "ISL_MediaPipe" / "output_landmarks_pose"
ISL_SENTENCE_VIDEOS_DIR = (
    DATA_DIR
    / "Dataset"
    / "data"
    / "isl_csltr"
    / "ISL_CSLRT_Corpus"
    / "ISL_CSLRT_Corpus"
    / "Videos_Sentence_Level"
)

# Measured handshape agreement between each baked gloss animation and its
# source signer, produced by eval/compare_avatar_vs_signer.py. Served so the UI
# can show the number instead of asking anyone to take it on trust.
FIDELITY_REPORT = BACKEND_DIR / "eval" / "avatar_vs_signer.json"

# Minimum retrieval similarity before a retrieved sentence's glosses or
# landmark file are trusted for the extractive "rag" method. Single source
# of truth: similarity.EXTRACTIVE_MATCH_THRESHOLD (M3); this alias keeps
# the pipeline call sites readable.
SIMILARITY_MATCH_THRESHOLD = EXTRACTIVE_MATCH_THRESHOLD

# =====================================================
# LIFESPAN
# =====================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    validate_production_config()
    # Production startup proves real inference assets, not just directory names.
    app.state.production_models = {}
    if production_mode():
        from rag import search as check_retrieval
        from gloss_generator import load_model as check_t5
        from mt import load_model as check_mt
        from stt import get_model as check_stt
        for name, fn in [
            ("rag_encoder", lambda: bool(check_retrieval("hello", top_k=1))),
            ("t5_model", check_t5),
            ("hindi_model", check_mt),
            ("speech_model", check_stt),
        ]:
            try:
                app.state.production_models[name] = bool(await _run_sync(fn))
            except Exception:
                app.state.production_models[name] = False
            if not app.state.production_models[name]:
                raise RuntimeError(f"Required production model failed: {name}")
    try:
        async with engine.begin() as conn:
            if not production_mode():
                await conn.run_sync(Base.metadata.create_all)
        print("[Startup] Database tables created/verified.")
    except Exception as e:
        print(f"[Startup] Database not available: {type(e).__name__}")
        if production_mode():
            raise RuntimeError("Production database is not reachable") from None
        print("[Startup] Running without database - translations won't be persisted.")
    if not production_mode() and os.environ.get("ISL_WARMUP_MODELS", "1") != "0":
        try:
            async def prefetch():
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(None, lambda: __import__("rag", fromlist=["search"]))
                print("[Startup] RAG module prefetched.")
                # M1: STT (Whisper large-v3-turbo, ~1.5 GB) is only needed for
                # voice. Keep it opt-in so a text demo does not compete with
                # T5 for RAM on a small machine. The request path loads it
                # lazily, so voice still works without the warm-up.
                if os.environ.get("ISL_WARMUP_STT", "0") != "0":
                    try:
                        from stt import get_model as _get_stt_model
                        await loop.run_in_executor(None, _get_stt_model)
                        print("[Startup] STT model prefetched.")
                    except Exception as e:
                        print(f"[Startup] STT prefetch skipped: {e}")
                # M2: warm the gloss model so the first text request does not
                # pay the ~17 s CPU load cost. Failures never block startup.
                try:
                    from gloss_generator import load_model as _load_t5
                    loaded = await loop.run_in_executor(None, _load_t5)
                    if loaded:
                        print("[Startup] T5 gloss model prefetched.")
                    else:
                        print("[Startup] T5 gloss model unavailable - word_by_word fallback active.")
                except Exception as e:
                    print(f"[Startup] T5 prefetch skipped: {e}")
                # MT (OPUS-MT, ~300 MB) is only used for Devanagari input and
                # loads lazily on the first Hindi request. Prefetching it next
                # to Whisper + T5 exhausted this 13 GB machine and surfaced as
                # "DefaultCPUAllocator: not enough memory: ... 4194304 bytes".
                # Keep it opt-in via ISL_WARMUP_MT=1.
                if os.environ.get("ISL_WARMUP_MT", "0") != "0":
                    try:
                        from mt import load_model as _load_mt
                        loaded = await loop.run_in_executor(None, _load_mt)
                        if loaded:
                            print("[Startup] MT model prefetched.")
                        else:
                            print("[Startup] MT model unavailable - Hindi input will passthrough/fail.")
                    except Exception as e:
                        print(f"[Startup] MT prefetch skipped: {e}")
            await prefetch()
        except Exception as e:
            print(f"[Startup] RAG prefetch skipped: {e}")

    # The voice tab is enabled, and the demo launcher starts with
    # ISL_WARMUP_MODELS=0 so startup stays fast. Load Whisper in the background
    # anyway: doing it inside the first request made that request look hung for
    # 10-20 s on a CPU box. Failure is non-fatal - the request path loads the
    # model lazily.
    stt_warmup_task = None
    if not production_mode() and os.environ.get("ISL_WARMUP_STT", "0") != "0":
        async def warm_stt():
            try:
                from stt import get_model as _get_stt_model

                loop = asyncio.get_running_loop()
                await loop.run_in_executor(None, _get_stt_model)
                print("[Startup] STT model ready.")
            except Exception as e:
                print(f"[Startup] STT warmup skipped: {e}")

        stt_warmup_task = asyncio.create_task(warm_stt())

    for warning in startup_warnings():
        print(f"[Startup][Security] {warning}")

    yield

    if stt_warmup_task is not None:
        stt_warmup_task.cancel()
    await engine.dispose()

# =====================================================
# APP SETUP
# =====================================================

_docs_on = docs_enabled()
app = FastAPI(
    title="ISL Avatar Backend",
    description="RAG-Augmented Text-to-ISL Avatar Generator API",
    version="2.0.0",
    lifespan=lifespan,
    # Interactive docs are a development tool. They expose the full route and
    # schema surface, so they are off unless ENABLE_API_DOCS=1.
    docs_url="/docs" if _docs_on else None,
    redoc_url=None,
    openapi_url="/openapi.json" if _docs_on else None,
)

_cors = cors_settings()
# Innermost first: request-size -> rate limit -> security headers -> CORS.
# CORS is added last so the browser can read 413/429 responses too.
app.add_middleware(RequestSizeLimitMiddleware)
app.add_middleware(RateLimitMiddleware)
app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(
    CORSMiddleware,
    # Same-origin deployments (nginx/Vite proxy) do not need CORS at all.
    # The default accepts localhost development servers only; a public
    # deployment sets ALLOWED_ORIGINS=https://your-frontend.example. No cookies
    # or HTTP auth are used by the public routes, so credentials stay disabled.
    allow_origins=_cors["allow_origins"],
    allow_origin_regex=_cors["allow_origin_regex"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
    max_age=600,
)

if LANDMARKS_DIR.exists():

    class LandmarkFiles(StaticFiles):
        """Landmark JSONs, always revalidated with the server.

        Clips are rewritten in place by `ISL_MediaPipe/clean_landmarks.py` and
        added by batch jobs. A browser that heuristically cached one kept
        signing the stale motion after a data fix, so these responses carry
        `Cache-Control: no-cache`: the ETag still turns an unchanged file into
        a 304, but a changed one is always re-read.
        """

        async def get_response(self, path, scope):
            response = await super().get_response(path, scope)
            response.headers["Cache-Control"] = "no-cache"
            return response

    app.mount("/landmarks", LandmarkFiles(directory=str(LANDMARKS_DIR)), name="landmarks")
else:
    print(
        "[Startup][ERROR] Landmarks directory not found - /landmarks disabled. "
        f"Tried: {LANDMARKS_DIR} (source={_paths.landmarks_dir_source}); "
        f"DATA_DIR={DATA_DIR}"
    )

# Per-gloss CISLR sign videos (<uid>.mp4), served read-only as reference
# footage for a gloss. The 10 GB source dataset is deliberately not shipped,
# so absence is expected on a clone and is reported as a notice, not a fault.
if CISLR_VIDEOS_DIR.exists():
    app.mount("/clips", StaticFiles(directory=str(CISLR_VIDEOS_DIR)), name="clips")
else:
    print(
        "[Startup][INFO] CISLR video directory not found - /clips disabled. "
        "Reference footage needs Dataset/ (not in the repo); motion is driven "
        "by landmark JSON and is unaffected. "
        f"Tried: {CISLR_VIDEOS_DIR} (source={_paths.cislr_videos_dir_source}); "
        f"DATA_DIR={DATA_DIR}"
    )

# Browsers cannot decode the CISLR source clips: they are MPEG-4 Part 2
# (`mp4v`), which Chromium and Firefox do not ship. This route transcodes a
# clip to H.264 on first request and caches it, so the reference signer is
# visible in the web app without altering the source dataset.
CLIPS_WEB_DIR = Path(__file__).resolve().parent / "clips_web"
_clip_lock = threading.Lock()


def _transcode_h264(src: Path, dst: Path) -> None:
    import av

    CLIPS_WEB_DIR.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".tmp.mp4")
    try:
        with av.open(str(src)) as inp:
            vs = inp.streams.video[0]
            vs.thread_type = "AUTO"
            rate = vs.average_rate or 25
            with av.open(str(tmp), mode="w", options={"movflags": "+faststart"}) as out:
                st = out.add_stream("libx264", rate=rate)
                st.width = vs.codec_context.width
                st.height = vs.codec_context.height
                st.pix_fmt = "yuv420p"
                st.options = {"crf": "23", "preset": "veryfast"}
                for frame in inp.decode(vs):
                    frame = frame.reformat(format="yuv420p")
                    for pkt in st.encode(frame):
                        out.mux(pkt)
                for pkt in st.encode():
                    out.mux(pkt)
        tmp.replace(dst)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


@app.get("/sentence_clips/{sentence}/{filename}")
def get_sentence_clip(sentence: str, filename: str):
    """Serve an original ISL-CSLTR sentence recording for the reference panel.

    Sentence-level avatar playback comes from ISL-CSLTR pose, not from the
    per-gloss CISLR dictionary clips. Paths are restricted to one directory
    level under the sentence-video root and .mp4 files only.
    """
    safe_sentence = sentence.strip()
    if (
        not safe_sentence
        or Path(safe_sentence).name != safe_sentence
        or Path(filename).name != filename
        or not filename.lower().endswith(".mp4")
    ):
        raise HTTPException(status_code=404, detail="clip not found")
    base = ISL_SENTENCE_VIDEOS_DIR.resolve()
    src = (base / safe_sentence / filename).resolve()
    if base not in src.parents or not src.is_file():
        raise HTTPException(status_code=404, detail="clip not found")
    return FileResponse(
        src,
        media_type="video/mp4",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.get("/clips_web/{filename}")
def get_web_clip(filename: str):
    safe = Path(filename).name
    if safe != filename or not safe.lower().endswith(".mp4"):
        raise HTTPException(status_code=404, detail="clip not found")
    src = CISLR_VIDEOS_DIR / safe
    if not src.exists():
        raise HTTPException(status_code=404, detail="clip not found")
    dst = CLIPS_WEB_DIR / safe
    if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
        with _clip_lock:
            if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
                _transcode_h264(src, dst)
    return FileResponse(
        dst,
        media_type="video/mp4",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.get("/api/fidelity")
def get_fidelity():
    """Measured handshape agreement between baked animations and signers.

    Returns the report written by eval/compare_avatar_vs_signer.py: overall
    error, per-joint correlation, the matched/mismatched control, and a
    per-gloss entry the UI can show next to each reference clip.
    """
    if not FIDELITY_REPORT.exists():
        raise HTTPException(
            status_code=404,
            detail="no fidelity report; run backend/eval/compare_avatar_vs_signer.py",
        )
    return json.loads(FIDELITY_REPORT.read_text(encoding="utf-8"))


# Baked avatar animations (Unity-authored JSON bone rotations per frame).
# Served read-only to the three.js web player. Absence is expected before the
# first bake; the avatar viewport then shows glosses only.
if ANIMATIONS_DIR.exists():
    app.mount("/animations", StaticFiles(directory=str(ANIMATIONS_DIR)), name="animations")
else:
    print(
        "[Startup][INFO] Animations directory not found - /animations disabled. "
        f"Tried: {ANIMATIONS_DIR}; bake with Tools > ISL > Bake Sign Animations "
        "in the Unity Editor."
    )

if not VRM_MODEL_PATH.exists():
    print(
        "[Startup][ERROR] VRM avatar model not found - /avatar/model.vrm will 404. "
        f"Tried: {VRM_MODEL_PATH} (source={_paths.vrm_model_source}); "
        f"DATA_DIR={DATA_DIR}"
    )

# =====================================================
# DATA MODELS (re-exported; schemas.py is the single source)
# =====================================================

# =====================================================
# LAZY LOADERS
# =====================================================

_mapping = None
_mapping_warned = False


def load_mapping():
    global _mapping, _mapping_warned
    if _mapping is None:
        if MAPPING_FILE.exists():
            with open(MAPPING_FILE, "r", encoding="utf-8") as f:
                _mapping = json.load(f)
        else:
            if not _mapping_warned:
                print(f"[Config][ERROR] Sentence mapping not found: {MAPPING_FILE}")
                _mapping_warned = True
            _mapping = {}
    return _mapping


def gloss_to_sequence(glosses: str) -> list:
    """Tokenize a gloss string into a gloss sequence (empty tokens dropped)."""
    if not glosses:
        return []
    return [
        token
        for token in (t.strip(".,!?;:'\"") for t in glosses.split())
        if token
    ]


def _canonical_gloss_tokens(text_lower: str) -> list:
    """Canonical ISL signs the source maps to (HELLO -> NAMASTE, ...).

    The fine-tuned model legitimately emits the canonical sign (e.g. NAMASTE)
    even though the source sentence said "hello". The faithfulness guards used
    to reject that as an invented word, so RAG ON silently fell back to
    word_by_word. Grounding the checks against the canonical signs fixes the
    false rejection without weakening the invented-word guard.
    """
    from isl_grammar import canonicalize

    try:
        canonical, _dropped = canonicalize(
            gloss_to_sequence(str(text_lower).upper())
        )
    except Exception:
        return []
    tokens = []
    for token in canonical:
        tokens.extend(str(token).lower().split())
    return tokens


def gloss_tokens_in_input(gloss_sequence: list, text_lower: str) -> bool:
    """True when every gloss token appears in the source text, no more often.

    The fine-tuned model is small and sometimes invents a word that
    was never in the input ("i am going to school" -> "I WANT TO
    SCHOOL", "hello" -> "HAPPY") or repeats one it did see
    ("how can i trust you" -> "I I YOU TRUST HOW"). Accepting either
    would show a gloss the speaker did not produce, so such a generation
    is treated as a failure and the faithful word-by-word translation is
    used instead. Dropping or reordering input words (e.g. "nice to meet
    you" -> "NICE MEET YOU") still passes, and canonical signs of input
    words (HELLO -> NAMASTE) count as grounded.
    """
    from collections import Counter

    input_counts = Counter(
        token.strip(".,!?;:'\"").lower() for token in text_lower.split()
    )
    for token in _canonical_gloss_tokens(text_lower):
        input_counts.setdefault(token, 1)
    output_counts = Counter(str(token).lower() for token in gloss_sequence)
    return all(
        count <= input_counts.get(token, 0) for token, count in output_counts.items()
    )


# A generation is rejected when it keeps less than this share of the input's
# content words. 0.5 catches severe truncation ("i am fine. thank you sir" ->
# "I SIR") while still allowing the function-word omission ISL expects. It is a
# floor, not a completeness check.
MIN_CONTENT_COVERAGE = 0.5

# Closed-class words ISL routinely omits or fuses into the sign. Content words
# (nouns, verbs, adjectives, adverbs, wh-words) drive the coverage score.
_FUNCTION_WORDS = frozenset(
    """
    a an the is am are was were be been being do does did done
    will would shall should can could may might must
    have has had to of for and or but so that this these those
    there here it its it's i me my mine you your yours he him his
    she her hers we us our ours they them their theirs
    in on at by with from into onto about over under again
    very just also too then than as if because while
    """.split()
)

_NEGATIONS = frozenset({"not", "no", "never", "nothing", "nobody", "none", "nowhere"})


def _stem(word: str) -> str:
    """Light suffix strip so CHAT and CHATTING, GO and GOING compare equal."""
    if len(word) <= 3:
        return word
    for suffix, minimum in (("ing", 5), ("ed", 4), ("es", 4), ("s", 3)):
        if word.endswith(suffix) and len(word) >= minimum:
            base = word[: -len(suffix)]
            if len(base) > 1 and base[-1] == base[-2]:
                base = base[:-1]
            return base
    return word


def _content_tokens(tokens) -> set:
    out = set()
    for token in tokens:
        word = str(token).strip().strip(".,!?;:'\"").lower()
        if not word or word in _FUNCTION_WORDS:
            continue
        out.add(_stem(word))
    return out


def gloss_preserves_content(gloss_sequence, text_lower: str) -> bool:
    """True when a generation keeps enough of the input's content words.

    `gloss_tokens_in_input` stops invented words but cannot stop a truncation
    that only reuses real input words ("i am fine. thank you sir" -> "I SIR").
    Function words ISL omits are ignored, and a light stem lets base forms
    match ("chatting" -> "CHAT"), so legitimate reordering is not penalised.
    Negation is never allowed to disappear. Anything below MIN_CONTENT_COVERAGE
    falls back to the faithful word-by-word translation.
    """
    input_tokens = set(str(text_lower).split())
    canonical_tokens = set(_canonical_gloss_tokens(text_lower))

    # Canonicalise content words by replacement (HELLO -> NAMASTE), not by
    # adding both forms: adding both inflates the denominator and makes a
    # valid gloss like "YOU HOW" fall below the coverage floor.
    input_content = set()
    for token in input_tokens:
        mapped = _canonical_gloss_tokens(token)
        input_content |= _content_tokens(mapped or [token])
    if not input_content:
        return True

    output_tokens = [str(t).strip().strip(".,!?;:'\"").lower() for t in gloss_sequence]
    output_content = set()
    for token in output_tokens:
        mapped = _canonical_gloss_tokens(token)
        output_content |= _content_tokens(mapped or [token])

    # Negation flips meaning; dropping it is never an acceptable omission.
    if ((input_tokens | canonical_tokens) & _NEGATIONS) and not (
        set(output_tokens) & _NEGATIONS
    ):
        return False

    return len(input_content & output_content) / len(input_content) >= MIN_CONTENT_COVERAGE


def _needs_fingerspelling(token: str) -> bool:
    """True when attach_baked_animation would fingerspell this token.

    Mirrors the resolver's order: a baked gloss clip keeps the sign, a
    dictionary entry without a bake is reported missing (never replaced by
    letters), and only tokens with neither path are fingerspelled.
    """
    cleaned = str(token or "").strip(".,!?;:'\"()[]{}")
    if not cleaned:
        return False
    try:
        if baked_animation_name(cleaned) is not None:
            return False
        from animation_resolver import resolve_gloss_token
        return resolve_gloss_token(cleaned) is None
    except Exception:
        return False


def _normalise_gloss(
    gloss: str,
    input_text: str | None = None,
    keep_fingerspelled_amplifiers: bool = False,
) -> str:
    """Normalise a generated ISL gloss to handle predictable model quirks.

    Fixed issues (6 shared exact misses from the ablation study):
    1. Droppers like "really" are stripped (they are ISL-omittable amplifiers).
    2. Possessive "your" is kept as-is (ISL accepts both orders; exact-match
       differences here are normalisation, not retrieval, errors).
    3. "to" is dropped after modal/raising verbs: "want to X" → "want X",
       "going to X" → "go X", "have to X" → "have X".
    4. Adverb–verb order is normalised: if the input contains an adverb
       that the gloss front‑loads, we reorder so the verb comes first (matching
       the curated reference order without penalising legitimate ISL variation).
    5. Extra "have" inserted after "your X" is removed.
    6. Function-word reordering that ISL routinely permits (copula omission,
       base forms) is left untouched – the stem matching in
       gloss_preserves_content already handles it.
    """
    if not gloss:
        return gloss

    g = gloss.upper()  # work in canonical case for matching
    src = (input_text or "").lower()

    # ── 1. Strip amplifiers really / very / extremely ──────────────────────
    # The fallback keeps an intensifier when the word it modifies has no
    # recorded sign and will be fingerspelled (e.g. "VERY INTERESTING"):
    # dropping it would silently lose the source emphasis.
    for amp in ("REALLY", "VERY", "EXTREMELY"):
        # only strip when it stands alone as a separate token
        if f" {amp} " in f" {g} ":
            if keep_fingerspelled_amplifiers:
                tokens = g.split()
                kept = []
                for idx, token in enumerate(tokens):
                    if token == amp:
                        next_token = (
                            tokens[idx + 1].strip(".,!?;:'\"")
                            if idx + 1 < len(tokens) else ""
                        )
                        if next_token and _needs_fingerspelling(next_token):
                            kept.append(token)
                        continue
                    kept.append(token)
                g = " ".join(kept)
            else:
                g = g.replace(f" {amp} ", " ")
    g = " ".join(g.split())  # collapse whitespace

    # ── 5. Remove extra "have" after a possessive ─────────────────────────
    # e.g. "YOUR FOOD HAVE" -> "YOUR FOOD". Only strip when a possessive is
    # present: "I CAR HAVE" keeps HAVE as the main verb.
    if g.endswith(" HAVE") and re.search(
        r"\b(YOUR|MY|HIS|HER|THEIR|OUR|ITS)\b", g
    ):
        g = g[:-5].rstrip()
    # also catch mid‑sentence: "YOUR FOOD HAVE" surrounded by spaces
    g = re.sub(r"\b YOUR \w+ HAVE \b", lambda m: m.group(0).replace(" HAVE", ""), g, flags=re.IGNORECASE)
    g = " ".join(g.split())

    # ── 3. Drop "to" after modal/raising verbs ────────────────────────────
    # "WANT TO X" → "WANT X", "GOING TO X" → "GO X", "HAVE TO X" → "HAVE X"
    # We do this only when "to" is a separate token not part of "too" or other.
    tokens = g.split()
    cleaned: list[str] = []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t == "TO" and i + 1 < len(tokens):
            # look back at the previous content word (skip function words)
            prev_content = None
            for j in range(i - 1, -1, -1):
                if tokens[j] not in _FUNCTION_WORDS and tokens[j] not in _NEGATIONS:
                    prev_content = tokens[j]
                    break
            # also check ahead for "going" two tokens back
            going_two = False
            if i >= 2 and tokens[i - 2] == "GOING":
                going_two = True
            if prev_content == "WANT" or going_two or (prev_content == "HAVE" and t == "TO"):
                # skip the "to" token
                i += 1
                continue
        cleaned.append(t)
        i += 1
    g = " ".join(cleaned)

    # ── 4. Adverb–verb order normalisation ────────────────────────────────
    # SOV movement can front-load an adverb inside one clause: "speak softly"
    # -> "SOFTLY SPEAK".  Restore the verb-first order for an adverb directly
    # before a verb, but never move an adverb across a verb that already
    # precedes it ("SPEAK SOFTLY WALK QUICKLY") or across clause boundaries.
    adverbs = {
        "SOFTLY", "QUIETLY", "QUICKLY", "SLOWLY", "CAREFULLY",
        "FAST", "SLOW", "HARD", "EASY", "WELL", "BADLY",
        "FASTER", "SLOWER", "LOUDER", "SOFTER", "QUIETER", "QUICKER",
        "HARDER", "BETTER", "WORSE",
    }
    from isl_grammar import CORE_VERBS
    gloss_tokens = list(g.split())
    idx = 0
    while idx + 1 < len(gloss_tokens):
        token = gloss_tokens[idx]
        if token.upper() in adverbs:
            prev_token = gloss_tokens[idx - 1] if idx > 0 else ""
            next_token = gloss_tokens[idx + 1]
            if (
                next_token in CORE_VERBS
                and prev_token not in CORE_VERBS
            ):
                gloss_tokens[idx], gloss_tokens[idx + 1] = (
                    next_token, token,
                )
                idx += 2
                continue
        idx += 1
    g = " ".join(gloss_tokens)

    # ── 2. Possessive "your" – keep as-is; the exact-match difference
    #     "YOUR HAIR COMB" vs "HAIR YOUR COMB" is ISL‑grammar variation that
    #     the content‑coverage guard already tolerates. No op needed.
    #     (If we wanted to normalise, we could move "YOUR" after the noun,
    #     but ISL permits both orders, so we leave it.)

    return " ".join(g.split())


def landmark_url_for(landmark_file: str) -> str:
    return f"/landmarks/{landmark_file}" if landmark_file else ""


def clamp_top_k(top_k) -> int:
    try:
        value = int(top_k)
    except (TypeError, ValueError):
        return 5
    return max(1, min(value, 20))


# Limit simultaneous model work in the single production worker. Release the
# slot only when the actual blocking inference completes, including if a
# client disconnects while it is running.
_inference_slots = asyncio.Semaphore(2)


async def _run_sync(fn, *args):
    loop = asyncio.get_running_loop()
    if not production_mode():
        return await loop.run_in_executor(None, fn, *args)
    try:
        await asyncio.wait_for(_inference_slots.acquire(), timeout=20)
    except TimeoutError:
        raise HTTPException(status_code=503, detail="Translation service busy; retry shortly") from None
    try:
        future = loop.run_in_executor(None, fn, *args)
    except Exception:
        _inference_slots.release()
        raise
    future.add_done_callback(lambda _: _inference_slots.release())
    return await asyncio.shield(future)


async def _read_upload_capped(file: UploadFile) -> bytes:
    """Read an upload without buffering more than MAX_AUDIO_BYTES.

    Nginx caps the whole multipart body at 25 MB; this is the application
    backstop for direct-to-uvicorn deployments and chunked uploads.
    """
    content = await file.read(MAX_AUDIO_BYTES + 1)
    if len(content) > MAX_AUDIO_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Audio upload exceeds {MAX_AUDIO_BYTES // (1024 * 1024)} MB",
        )
    return content


def translation_log_kwargs(result, input_text, session_id=None):
    """Fields shared by the REST background write and the WebSocket write."""
    stt = result.get("stt") or {}
    return {
        "input_text": input_text,
        "output_glosses": result.get("glosses"),
        "matched_sentence": result.get("matched_sentence"),
        "similarity": result.get("similarity"),
        "landmark_file": result.get("landmark_file"),
        "method": result.get("method"),
        "stt_transcript": stt.get("transcript"),
        "stt_language": stt.get("language"),
        "stt_duration": stt.get("duration"),
        "session_id": session_id,
    }


def log_translation_in_background(background_tasks, result, input_text, session_id=None):
    """Schedule the non-fatal translation history write (shared by REST routes).

    Every failure is swallowed inside crud.log_translation_background, so a
    missing database never fails the request.
    """
    if not background_tasks:
        return
    background_tasks.add_task(
        log_translation_background,
        **translation_log_kwargs(result, input_text, session_id),
    )


# =====================================================
# PIPELINE STAGES (shared by REST and WebSocket)
# =====================================================

async def stage_transcribe(
    text: Optional[str],
    audio_bytes: Optional[bytes],
    filename: str = "audio.wav",
    language: Optional[str] = None,
):
    """Stage 1: speech -> text. Returns (transcript, stt_result|None)."""
    if audio_bytes:
        from stt import transcribe_bytes
        stt_result = await _run_sync(transcribe_bytes, audio_bytes, filename, language)
        return stt_result.get("transcript", ""), stt_result
    return text or "", None


def stage_translate(transcript: str, source_language: Optional[str] = None) -> tuple:
    """M2 translation stage: Hindi -> English before retrieval/generation.

    Returns (english_text, translation|None) where translation is
    {detected_language, source_text, translated_text} when a translation
    decision was made, else None (plain English path).

    Rules:
      - Devanagari present (or explicit "hi" from STT) -> OPUS-MT hi->en.
        Translated English flows into retrieval (M3) and gloss generation,
        so no Hindi-specific branches exist downstream.
      - Explicit "hi" but Latin-script (romanized Hinglish) -> left as-is
        with a warning: the hi->en model mistranslates romanized input,
        which is worse than the English best-effort path.
      - MT unavailable -> original text flows through, flagged with
        "translation unavailable" (degraded, never silent).
      - Non-Latin, non-Devanagari scripts -> ("", unsupported marker);
        the caller short-circuits to method "unsupported_language".
    """
    text = transcript or ""
    if not text.strip():
        return text, None
    from mt import is_hindi_text, is_unsupported_script, translate_hi_to_en

    if is_unsupported_script(text):
        return "", {
            "detected_language": "unsupported",
            "source_text": transcript,
            "translated_text": "",
        }

    lang = (source_language or "").strip().lower()
    if lang.startswith("hi") or (not lang and is_hindi_text(text)):
        if not is_hindi_text(text):
            return text, {
                "detected_language": "hi-latn",
                "source_text": transcript,
                "translated_text": None,
                "warning": "romanized Hindi is not translated; English path used",
            }
        english = translate_hi_to_en(text)
        if english:
            return english, {
                "detected_language": "hi",
                "source_text": transcript,
                "translated_text": english,
            }
        return text, {
            "detected_language": "hi",
            "source_text": transcript,
            "translated_text": None,
            "warning": "translation unavailable; original text used",
        }
    return text, None


def unsupported_language_result(translation: dict) -> dict:
    """Explicit result for scripts no pipeline stage can handle."""
    return {
        "glosses": "",
        "gloss_sequence": [],
        "method": "unsupported_language",
        "matched_sentence": None,
        "similarity": None,
        "landmark_file": "",
        "landmark_url": "",
        "translation": translation,
    }


def stage_retrieve(text: str, use_rag: bool, top_k: int = 5) -> list:
    """Stage 2: sentence retrieval.

    Returns [] when use_rag is False (the generator then operates without
    retrieved context). Otherwise returns up to top_k corpus examples ordered
    by descending similarity.
    
    If RAG model loading fails (e.g., Windows SAC blocks torch), logs a warning
    and returns [] so the pipeline gracefully falls back to non-RAG generation.
    """
    if not use_rag or not text or not text.strip():
        return []
    try:
        from rag import search
        return search(text, top_k=clamp_top_k(top_k))
    except RuntimeError as e:
        if "Windows Application Control" in str(e) or "torch_python.dll" in str(e):
            print(f"WARNING: RAG retrieval disabled - {e}")
            return []
        raise


def stage_generate(
    text: str,
    retrieved: list,
    use_rag: bool,
    allow_exact_match: bool = True,
) -> dict:
    """Stage 3: gloss generation.

    The research path is retrieve-then-generate: RAG ON feeds the retrieved
    English/ISL pairs into the same model that RAG OFF calls without them.
    `allow_exact_match` is a demo convenience only (deterministic corpus
    lookup + curated near-match reuse); evaluation MUST pass False so a
    handed-in answer cannot masquerade as a translation.

    Priority when allow_exact_match=True:
      1. exact corpus lookup (direct_lookup)
      2. legacy checkpoint only: high-confidence curated reuse (rag)
      3. model generation (t5_context with RAG, t5 without)
      4. word-by-word fallback (word_by_word)

    With a context-capable checkpoint, step 2 is skipped entirely and RAG ON
    always generates from retrieved context. Before that checkpoint exists,
    the legacy extractive path is kept so the demo keeps working, and every
    response carries `rag_mode` so the distinction is visible.
    """
    from isl_grammar import canonicalize, split_gloss_tokens
    from gloss_generator import (
        MAX_CONTEXT_EXAMPLES,
        generate_gloss,
        is_model_available,
        supports_context_prompt,
    )

    text_lower = text.lower().strip()
    mapping = load_mapping()
    context_capable = supports_context_prompt()

    # 1. Exact corpus hit (demo only).
    if allow_exact_match:
        entry = mapping.get(text_lower)
        if entry is None:
            for key, candidate in mapping.items():
                if isinstance(candidate, dict) and key.lower().strip() == text_lower:
                    entry = candidate
                    break
        if entry is not None and isinstance(entry, dict):
            landmark_file = entry.get("landmark_file", "")
            # Corpus glosses are raw; canonicalize first, then apply the targeted
            # normalisation fixes for the 6 shared exact misses.
            raw_glosses = entry.get("glosses", "")
            sequence, _dropped = canonicalize(gloss_to_sequence(raw_glosses))
            glosses = " ".join(sequence)
            glosses = _normalise_gloss(glosses, text)
            sequence = split_gloss_tokens(glosses)
            return {
                "glosses": glosses,
                "gloss_sequence": sequence,
                "method": "direct_lookup",
                "rag_mode": "none",
                "context_examples": 0,
                "matched_sentence": text_lower,
                "similarity": exact_match_similarity(),
                "landmark_file": landmark_file,
                "landmark_url": landmark_url_for(landmark_file),
            }

    # 2. Legacy checkpoint only: reuse curated glosses for a near-identical
    #    sentence. A context-capable checkpoint must not take this path, or
    #    RAG ON would bypass the model again.
    if allow_exact_match and use_rag and retrieved and not context_capable:
        top = retrieved[0]
        if top["similarity"] >= SIMILARITY_MATCH_THRESHOLD:
            landmark_file = top.get("landmark_file", "")
            sequence, _dropped = canonicalize(
                gloss_to_sequence(top.get("glosses", ""))
            )
            return {
                "glosses": " ".join(sequence),
                "gloss_sequence": sequence,
                "matched_sentence": top["sentence"],
                "similarity": top["similarity"],
                "landmark_file": landmark_file,
                "landmark_url": landmark_url_for(landmark_file),
                "method": "rag",
                "rag_mode": "curated_lookup",
                "context_examples": 0,
            }

    # 3. Model generation. RAG ON passes context only when the checkpoint was
    #    trained to read it; otherwise the bare prompt is the only valid input.
    model_ready = is_model_available()
    if not model_ready and allow_exact_match and use_rag and retrieved:
        # Model unavailable: keep the demo usable with a clearly labelled
        # curated reuse rather than a silent word-by-word degradation.
        top = retrieved[0]
        if top["similarity"] >= SIMILARITY_MATCH_THRESHOLD:
            landmark_file = top.get("landmark_file", "")
            sequence, _dropped = canonicalize(
                gloss_to_sequence(top.get("glosses", ""))
            )
            return {
                "glosses": " ".join(sequence),
                "gloss_sequence": sequence,
                "matched_sentence": top["sentence"],
                "similarity": top["similarity"],
                "landmark_file": landmark_file,
                "landmark_url": landmark_url_for(landmark_file),
                "method": "rag",
                "rag_mode": "curated_lookup_model_unavailable",
                "context_examples": 0,
            }

    if model_ready:
        context_examples = retrieved if (use_rag and context_capable) else None
        t5_gloss = generate_gloss(
            text,
            retrieved_examples=context_examples,
            use_rag=bool(context_examples),
        )
        if t5_gloss:
            # Normalise the generated gloss to handle predictable model quirks
            # (6 shared exact misses from the ablation study: really-drop, your
            # possessive, to-drop, adverb order, have-insertion).
            t5_gloss = _normalise_gloss(t5_gloss, text)

            # Gloss convention is UPPERCASE (word_by_word uppercases too);
            # without this a T5 echo leaks lowercase tokens downstream.
            sequence = [t.upper() for t in gloss_to_sequence(t5_gloss)]
            # Reject a generation that invents words absent from the
            # input and fall through to the faithful word-by-word
            # translation (see gloss_tokens_in_input).
            if (
                sequence
                and gloss_tokens_in_input(sequence, text_lower)
                and gloss_preserves_content(sequence, text_lower)
            ):
                # Canonical ISL order (drops + SOV/WH/NEG). Empty (e.g.
                # only be-verbs) falls through to the word-by-word fallback.
                canonical, _dropped = canonicalize(sequence)
                if canonical:
                    # Re-apply the normaliser after reordering: canonicalize
                    # can move HAVE to the end ("HAD YOUR FOOD" ->
                    # "YOUR FOOD HAVE"), which the pre-canonical pass could
                    # not see.
                    canonical_gloss = _normalise_gloss(" ".join(canonical), text)
                    canonical = split_gloss_tokens(canonical_gloss)
                if canonical:
                    used_context = bool(context_examples)
                    return {
                        "glosses": " ".join(canonical),
                        "gloss_sequence": canonical,
                        "method": "t5_context" if used_context else "t5",
                        "rag_mode": "context" if used_context else "none",
                        # Retrieval returns top_k, but only MAX_CONTEXT_EXAMPLES
                        # pairs enter the prompt (the trained shape). Report
                        # what the model actually saw, not what was retrieved.
                        "context_examples": min(
                            len(context_examples or []), MAX_CONTEXT_EXAMPLES
                        ),
                        "matched_sentence": None,
                        "similarity": None,
                        "landmark_file": "",
                        "landmark_url": "",
                    }

    # 4. Word-by-word fallback (no model, or generation failed).
    # Clause-aware rules keep multi-clause sentences from applying one SOV
    # reorder across every clause; no sign is invented (unknown words are
    # fingerspelled by the animation resolver from the reviewed A-Z clips).
    from fallback_gloss import fallback_gloss
    glosses = fallback_gloss(text)
    # Apply the same normalisation fixes that T5 output gets (amplifiers,
    # adverb order, to-drop, have-insertion, etc.) so the fallback path
    # matches the curated references on the 6 shared exact misses.
    glosses = _normalise_gloss(
        glosses, text, keep_fingerspelled_amplifiers=True
    )
    canonical = split_gloss_tokens(glosses)
    return {
        "glosses": glosses,
        "gloss_sequence": canonical,
        "landmark_file": "",
        "landmark_url": "",
        "matched_sentence": None,
        "similarity": None,
        "method": "word_by_word",
        "rag_mode": "none",
        "context_examples": 0,
    }


def sentence_clip_name(sentence: str) -> str | None:
    """File name of the baked sentence clip, or None for empty text."""
    sentence = (sentence or "").strip()
    if not sentence:
        return None
    return f"anim_{sentence.lower().replace(' ', '_')}.json"


def sentence_source_video(sentence: str, landmark_file: str) -> tuple[str, str] | None:
    """Return (sentence folder, video filename) for a sentence's source footage.

    The baked pose landmarks record the exact `video_name` they were extracted
    from; sentence_mapping.json's `video_used` can be stale and is only a last
    resort. Returns None when the source corpus is not mounted.
    """
    if not sentence or not landmark_file:
        return None
    safe_sentence = sentence.strip()
    if not safe_sentence or Path(safe_sentence).name != safe_sentence:
        return None
    folder = ISL_SENTENCE_VIDEOS_DIR / safe_sentence
    if not folder.is_dir():
        return None

    safe_landmark = Path(landmark_file).name
    candidates: list[str] = []
    for directory in (POSE_LANDMARKS_DIR, LANDMARKS_DIR):
        path = directory / safe_landmark
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        name = data.get("video_name") if isinstance(data, dict) else None
        if isinstance(name, str) and name.strip():
            candidates.append(Path(name.strip()).name)

    entry = load_mapping().get(safe_sentence) or load_mapping().get(safe_sentence.lower())
    if isinstance(entry, dict) and entry.get("landmark_file") == safe_landmark:
        name = entry.get("video_used")
        if isinstance(name, str) and name.strip():
            candidates.append(Path(name.strip()).name)

    for name in candidates:
        if (folder / name).is_file():
            return safe_sentence, name
    return None


def sentence_clip_usable(sentence: str, gloss_sequence: list) -> bool:
    """Whether the baked sentence clip can stand in for the whole sentence.

    A clip that exists and moves is used as before, and a missing bake keeps
    the sentence-level retrieval result (there is simply no clip to play). A
    clip whose signer never signs (the corpus has a few rest takes) is
    rejected in favour of the baked per-gloss clips, which do contain the
    individual signs. If no per-gloss clip exists either, keep the sentence
    clip: a still recording is not worse than nothing.
    """
    name = sentence_clip_name(sentence)
    if not name:
        return False
    path = ANIMATIONS_DIR / name
    if not path.is_file():
        return True
    if has_identifiable_signing(path):
        return True
    return not baked_gloss_animation_clips(gloss_sequence)


def sentence_hit_from_generated(
    generated: dict, gloss_sequence: list | None = None
) -> dict | None:
    """Level-1 retrieval evidence from the generation result.

    Only exact/rag hits with a landmark file qualify: the sentence clip
    covers the whole sequence. Anything else composes sign clips. A sentence
    clip that contains no sign is not level-1 evidence - the playback must
    fall back to the per-gloss clips instead of showing a motionless avatar.
    """
    if generated.get("method") in ("direct_lookup", "rag") and generated.get("landmark_file"):
        sentence = generated.get("matched_sentence")
        glosses = (
            gloss_sequence
            if gloss_sequence is not None
            else generated.get("gloss_sequence") or []
        )
        if not sentence_clip_usable(sentence, glosses):
            return None
        # A one-word input is a dictionary word, not a phrase: when the
        # dictionary has a baked citation clip for that gloss, play it
        # instead of the sentence take. The sentence corpus holds one take
        # per signer and a single take can be a different sign altogether -
        # "congratulations" take 4 raises an index finger and take 5 wipes a
        # flat hand, while the ISLRTC dictionary clip is the held thumbs-up.
        clean_sentence = (sentence or "").strip()
        if (
            len(clean_sentence.split()) == 1
            and len(glosses) == 1
            and baked_gloss_animation_clips(glosses)
        ):
            return None
        return {
            "sentence": sentence,
            "landmark_file": generated.get("landmark_file"),
            "similarity": generated.get("similarity"),
        }
    return None


def gloss_animation_name(token: str) -> str:
    """File name the player requests for a canonical gloss token."""
    return f"anim_gloss_{'_'.join(token.lower().split())}.json"


def baked_animation_name(token: str) -> Optional[str]:
    """File name of the bake for a gloss, derived from its landmark clip.

    Landmark files sanitise punctuation and repeated spaces ("x-ray" ->
    gloss_x_ray.json), so deriving the bake name from the raw token misses
    those clips. The baker always writes anim_<landmark file>, which is the
    only name that stays in step with the landmark inventory.
    """
    from animation_resolver import resolve_gloss_token

    entry = resolve_gloss_token(token)
    url = (entry or {}).get("landmark_clip_url") or ""
    if url:
        name = "anim_" + url.rsplit("/", 1)[-1]
        if (ANIMATIONS_DIR / name).is_file():
            return name
    name = gloss_animation_name(token)
    return name if (ANIMATIONS_DIR / name).is_file() else None


def baked_gloss_animation_clips(gloss_sequence: list) -> list[dict]:
    """Baked avatar clips for a canonical gloss sequence, in signing order.

    The Unity bake writes one anim_gloss_<gloss>.json per gloss landmark
    clip, so a novel sentence can be signed gloss by gloss instead of
    showing nothing. Tokens without a bake are skipped; the returned list
    keeps the gloss text so the UI can say exactly which glosses were
    signed.
    """
    clips: list[dict] = []
    for token in gloss_sequence or []:
        if not isinstance(token, str) or not token.strip():
            continue
        name = baked_animation_name(token)
        if name:
            clips.append({"gloss": token, "url": f"/animations/{name}"})
    return clips


def dictionary_bake_coverage() -> dict:
    """Coverage for the whole CISLR dictionary, not just curated sentences.

    `gloss_landmarks.json` is the authoritative gloss -> landmark inventory
    (4,784 rows at the time of writing). A ready row is playable only when
    the baker wrote `anim_<landmark file>`. Rows marked `no_landmarks` are
    reported by name because they are genuine footage gaps, not bake bugs.
    """
    from animation_resolver import load_gloss_landmarks

    entries = load_gloss_landmarks()
    ready: dict[str, dict] = {}
    no_landmarks: list[str] = []
    for key, entry in entries.items():
        if (
            isinstance(entry, dict)
            and entry.get("status") == "ready"
            and entry.get("file")
        ):
            ready[key] = entry
        else:
            no_landmarks.append(key)

    bake_names = (
        {path.name for path in ANIMATIONS_DIR.glob("anim_gloss_*.json")}
        if ANIMATIONS_DIR.exists()
        else set()
    )
    missing = [
        key
        for key, entry in ready.items()
        if f"anim_{Path(entry['file']).stem}.json" not in bake_names
    ]
    return {
        "scope": "full_dictionary",
        "entries": len(entries),
        "ready": len(ready),
        "baked": len(ready) - len(missing),
        "no_landmarks": sorted(no_landmarks),
        "missing_bakes": sorted(missing),
    }


def gloss_bake_coverage() -> dict:
    """Baked-clip coverage: curated corpus first, whole dictionary alongside.

    A bake can exist on disk and still be useless if the runtime emits a
    different token. The corpus block mirrors the direct-lookup
    canonicalisation (canonicalize + _normalise_gloss) so the report matches
    the playlist the player will actually request. The dictionary block
    proves whether every sign in CISLR has a bake, including the five rows
    with no usable footage.
    """
    from isl_grammar import canonicalize, split_gloss_tokens

    mapping = load_mapping()
    tokens: list[str] = []
    missing_by_sentence: dict[str, list[str]] = {}
    for sentence, entry in mapping.items():
        if not isinstance(entry, dict):
            continue
        sequence, _dropped = canonicalize(gloss_to_sequence(entry.get("glosses", "")))
        sequence = split_gloss_tokens(_normalise_gloss(" ".join(sequence), sentence))
        tokens.extend(sequence)
        missing = [token for token in sequence if baked_animation_name(token) is None]
        if missing:
            missing_by_sentence[sentence] = missing

    unique = set(tokens)
    missing = sorted({token for values in missing_by_sentence.values() for token in values})
    bake_files = (
        len({path.name for path in ANIMATIONS_DIR.glob("anim_gloss_*.json")})
        if ANIMATIONS_DIR.exists()
        else 0
    )
    return {
        # Basename only: absolute paths are deployment detail and were
        # previously disclosed by /api/health and this endpoint.
        "animations_dir": ANIMATIONS_DIR.name,
        "scope": "curated_corpus",
        "sentences": len(mapping),
        "canonical_tokens": len(tokens),
        "unique_glosses": len(unique),
        "covered_glosses": len(unique) - len(missing),
        "missing_glosses": missing,
        "sentences_with_missing": missing_by_sentence,
        "bake_files": bake_files,
        "dictionary": dictionary_bake_coverage(),
    }


def attach_baked_animation(result: dict, generated: dict) -> None:
    """Attach the baked animation the web player should run.

    Sentence level: one clip covering the whole reviewer-approved sentence
    (animation_url). Composed level: the baked per-gloss clips in signing
    order (animation_clips) - experimental, not fluent ISL.

    Shared by the REST and WebSocket paths so they cannot drift apart;
    the WebSocket path returning animation_url while REST did not is what
    left most sentences with no animation at all.
    """
    sentence_hit = sentence_hit_from_generated(
        generated, result.get("gloss_sequence") or []
    )
    if sentence_hit:
        name = sentence_clip_name(sentence_hit.get("sentence"))
        if name and (ANIMATIONS_DIR / name).is_file():
            result["animation_url"] = f"/animations/{name}"
            source = sentence_source_video(
                sentence_hit.get("sentence") or "",
                sentence_hit.get("landmark_file") or "",
            )
            if source:
                folder, filename = source
                animation = result.get("animation")
                if not isinstance(animation, dict):
                    animation = {}
                    result["animation"] = animation
                animation["sentence_source"] = {
                    "sentence": sentence_hit.get("sentence"),
                    "clip_url": (
                        f"/sentence_clips/{quote(folder, safe='')}/"
                        f"{quote(filename, safe='')}"
                    ),
                    "landmark_file": sentence_hit.get("landmark_file"),
                }
            return

    from animation_resolver import resolve_gloss_token
    from fingerspelling import reviewed_alphabet, spell_word

    clips = []
    spelled = []
    unavailable = []
    alphabet = None
    for token in result.get("gloss_sequence", []):
        if not isinstance(token, str) or not token.strip():
            continue
        baked = baked_gloss_animation_clips([token])
        if baked:
            clips.extend(baked)
            continue
        # An existing word sign needs its own bake, not an alphabet substitute.
        if resolve_gloss_token(token) is not None:
            unavailable.append({"word": token, "reason": "word_animation_missing"})
            continue
        if alphabet is None:
            alphabet = reviewed_alphabet(ANIMATIONS_DIR)
        letters, failure = spell_word(token, alphabet)
        if failure:
            unavailable.append(failure)
        else:
            clips.extend(letters)
            spelled.append({"word": token, "letters": list(token.upper())})
    if spelled or unavailable:
        result.setdefault("animation", {})["fingerspelling"] = {
            "words": spelled, "unavailable": unavailable,
        }
    if clips:
        result["animation_clips"] = clips


async def stage_resolve_animation(
    gloss_sequence: list,
    sentence_hit: dict | None = None,
) -> dict:
    """Stage 4: canonical gloss sequence -> hierarchical clip playlist."""
    from retrieval import resolve_playlist
    return await resolve_playlist(gloss_sequence, sentence_hit=sentence_hit)


async def run_pipeline(
    text: str = None,
    audio_bytes: bytes = None,
    filename: str = "audio.wav",
    use_rag: bool = True,
    top_k: int = 5,
    language: Optional[str] = None,
    allow_exact_match: bool = True,
):
    """Run the full pipeline. See module docstring for the architecture."""
    top_k = clamp_top_k(top_k)
    result = {}

    # Stage 1: transcription (or text passthrough)
    transcript, stt_result = await stage_transcribe(text, audio_bytes, filename, language)
    result["transcript"] = transcript
    result["input_text"] = transcript
    if stt_result is not None:
        result["stt"] = stt_result

    if audio_bytes and not (transcript or "").strip():
        # Nothing was heard (silent mic, wrong input device, too-short clip).
        # Skip translation/retrieval/generation - a cold T5 run costs ~20 s and
        # cannot do anything with an empty sentence - and let the endpoint
        # answer with a clear "No speech detected" message.
        result["animation"] = await stage_resolve_animation([])
        return result

    # Stage 1b (M2): Hindi -> English. Retrieval and generation below always
    # see English; the original transcript is preserved above and in
    # result["translation"].
    stt_language = (stt_result or {}).get("language") or language
    english_text, translation = await _run_sync(stage_translate, transcript, stt_language)
    if translation is not None:
        result["translation"] = translation
    if translation and translation.get("detected_language") == "unsupported":
        result["retrieved_examples"] = []
        result["use_rag"] = bool(use_rag)
        result["top_k"] = top_k
        result.update(unsupported_language_result(translation))
        result["animation"] = await stage_resolve_animation([])
        return result

    # Stage 2: retrieval (skipped entirely when use_rag=False)
    retrieved = await _run_sync(stage_retrieve, english_text, use_rag, top_k)
    result["retrieved_examples"] = retrieved
    result["use_rag"] = bool(use_rag)
    result["top_k"] = top_k

    # Stage 3: gloss generation with retrieved context
    generated = await _run_sync(
        stage_generate, english_text, retrieved, use_rag, allow_exact_match
    )
    result.update(generated)
    if translation is not None and "translation" not in generated:
        result["translation"] = translation

    # Stage 4: animation resolution (hierarchical retrieval)
    animation = await stage_resolve_animation(
        result.get("gloss_sequence", []),
        sentence_hit_from_generated(
            generated, result.get("gloss_sequence", [])
        ),
    )
    result["animation"] = animation

    # Baked animation for the web player: the sentence clip when the input
    # matched corpus text, else the baked per-gloss clips in signing order.
    attach_baked_animation(result, generated)

    return result


# =====================================================
# WEBSOCKET CONNECTION MANAGER
# =====================================================

# Keep strong references to fire-and-forget writes: asyncio only holds weak
# references to tasks, so an unreferenced DB write can be collected while it
# awaits the database.
_background_tasks: set = set()


def spawn_background(coro) -> "asyncio.Task":
    task = asyncio.create_task(coro)
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)
    return task


class ConnectionManager:
    def __init__(self):
        self.frontend_connections: list[WebSocket] = []
        self.avatar_connections: list[WebSocket] = []

    @staticmethod
    async def _accept(websocket: WebSocket, connections: list[WebSocket]) -> bool:
        """Accept a socket only from an allowed Origin and under the cap.

        Browsers always send Origin, so a page on another site cannot open a
        socket to this API. Native clients (Unity) send none and remain
        supported. Rejections use 1008 (policy) or 1013 (try again later).
        """
        if not origin_allowed(websocket.headers.get("origin")):
            await websocket.close(code=1008)
            return False
        if len(connections) >= MAX_WS_CONNECTIONS:
            await websocket.close(code=1013)
            return False
        await websocket.accept()
        connections.append(websocket)
        return True

    async def connect_frontend(self, websocket: WebSocket) -> bool:
        return await self._accept(websocket, self.frontend_connections)

    async def connect_avatar(self, websocket: WebSocket) -> bool:
        if not allow_legacy_avatar():
            await websocket.close(code=1008)
            return False
        return await self._accept(websocket, self.avatar_connections)

    def disconnect_frontend(self, websocket: WebSocket):
        if websocket in self.frontend_connections:
            self.frontend_connections.remove(websocket)

    def disconnect_avatar(self, websocket: WebSocket):
        if websocket in self.avatar_connections:
            self.avatar_connections.remove(websocket)

    async def broadcast_to_avatars(self, data: dict):
        if not allow_legacy_avatar():
            return
        for connection in self.avatar_connections[:]:
            try:
                await connection.send_json(data)
            except Exception:
                self.avatar_connections.remove(connection)

ws_manager = ConnectionManager()
_ws_rate_limiter = RateLimitMiddleware(None)

# =====================================================
# REST ROUTES
# =====================================================

@app.get("/")
def root():
    return {"message": "ISL Avatar Backend", "version": "2.0.0"}


@app.get("/api/coverage")
async def coverage():
    """Baked-clip coverage for every canonical gloss the corpus can emit.

    The avatar can only sign a token that has an anim_gloss_*.json bake in
    ANIMATIONS_DIR. This is the live view of that mapping, so a deployment
    can prove it has the corpus assets instead of trusting the repo checkout.
    """
    return gloss_bake_coverage()


@app.get("/api/health")
async def health():
    mapping = load_mapping()

    db_ok = False
    db_error = None
    try:
        from sqlalchemy import text

        async with AsyncSessionLocal() as session:
            # The database may be unreachable (e.g. a remote Postgres behind a
            # refused connection). Without a timeout this await blocks the
            # whole health response for tens of seconds, so readiness probes
            # and the launcher's wait loop time out even though the API is up.
            await asyncio.wait_for(
                session.execute(text("SELECT 1")), timeout=1.5
            )
            db_ok = True
    except Exception as e:
        # Type only: exception text can contain the absolute data path or the
        # database host, which this unauthenticated diagnostic must not leak.
        db_error = type(e).__name__

    from gloss_generator import is_model_available
    from gloss_lookup import load_vocabulary

    landmark_files = (
        len(list(LANDMARKS_DIR.glob("*.json"))) if LANDMARKS_DIR.exists() else 0
    )

    try:
        from clip_store import store_name as _clip_store_name

        clip_store = await _clip_store_name()
    except Exception:
        clip_store = "json_fallback"

    index_info = {"exists": _paths.index_dir.exists(), "vectors": None}
    metadata_file = _paths.index_dir / "metadata.json"
    if metadata_file.exists():
        try:
            with open(metadata_file, "r", encoding="utf-8") as f:
                index_info["vectors"] = json.load(f).get("count")
        except (OSError, json.JSONDecodeError) as e:
            index_info["error"] = type(e).__name__

    try:
        from rag import configured_encoder

        embedding_encoder = configured_encoder()
    except Exception as e:
        embedding_encoder = f"unavailable ({type(e).__name__})"

    return {
        "status": "healthy",
        "version": app.version,
        "landmark_files": landmark_files,
        "sentence_mappings": len(mapping),
        "gloss_coverage": {
            key: value
            for key, value in gloss_bake_coverage().items()
            if key not in ("animations_dir", "sentences_with_missing")
        },
        "database": "connected" if db_ok else "disconnected",
        "database_error": db_error,
        "t5_model": "loaded" if is_model_available() else "not loaded",
        "embedding_encoder": embedding_encoder,
        "embedding_model": "all-MiniLM-L6-v2",
        "gloss_vocabulary_size": len(load_vocabulary()),
        "faiss_index": index_info,
        "clip_store": clip_store,
        # Absolute paths used to be returned here. Keep the diagnostic useful
        # without disclosing the deployment filesystem.
        "landmarks_mounted": LANDMARKS_DIR.exists(),
        "animations_mounted": ANIMATIONS_DIR.exists(),
    }


@app.get("/api/ready")
async def ready():
    """Strict readiness for orchestrators.

    /api/health is diagnostic and stays 200 so the UI can explain a degraded
    backend. /api/ready is what a load balancer or compose healthcheck should
    use: it returns 503 when a dependency needed for the claimed pipeline is
    missing.
    """
    from gloss_generator import is_model_available

    checks = {}
    detail = {}

    try:
        from sqlalchemy import text

        async with AsyncSessionLocal() as session:
            await asyncio.wait_for(session.execute(text("SELECT 1")), timeout=1.5)
        checks["database"] = True
    except Exception as e:
        checks["database"] = False
        detail["database_error"] = type(e).__name__

    mapping = load_mapping()
    checks["sentence_mapping"] = len(mapping) > 0
    detail["sentence_mappings"] = len(mapping)

    landmark_files = (
        len(list(LANDMARKS_DIR.glob("*.json"))) if LANDMARKS_DIR.exists() else 0
    )
    checks["landmarks"] = landmark_files > 0
    detail["landmark_files"] = landmark_files

    checks["animations"] = (ANIMATIONS_DIR / "anim_rest.json").is_file() and any(ANIMATIONS_DIR.glob("anim_gloss_*.json"))
    checks["vrm_model"] = VRM_MODEL_PATH.is_file()

    require_models = os.environ.get("ISL_REQUIRE_MODELS", "1") != "0"
    model_ok = is_model_available()
    checks["t5_model"] = model_ok if require_models else True
    if production_mode():
        for name in ("rag_encoder", "t5_model", "hindi_model", "speech_model"):
            checks[name] = getattr(app.state, "production_models", {}).get(name, False)
        # The full release must contain every canonical sentence bake/token.
        checks["canonical_gloss_coverage"] = not gloss_bake_coverage()["missing_glosses"]
    detail["t5_model_required"] = require_models
    detail["t5_model_available"] = model_ok

    ok = all(checks.values())
    return JSONResponse(
        status_code=200 if ok else 503,
        content={"status": "ready" if ok else "not_ready", "checks": checks, "detail": detail},
    )


@app.post("/api/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    language: Optional[str] = Query(None, max_length=16),
):
    content = await _read_upload_capped(file)
    if not content:
        raise HTTPException(status_code=400, detail="Empty audio upload")
    from stt import transcribe_bytes
    try:
        result = await _run_sync(transcribe_bytes, content, file.filename or "audio.wav", language)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return result


@app.post("/api/translate")
async def translate(
    input_data: TextInput,
    background_tasks: BackgroundTasks = None,
):
    if not input_data.text.strip():
        raise HTTPException(status_code=400, detail="text must not be empty")

    result = await run_pipeline(
        text=input_data.text,
        use_rag=input_data.use_rag,
        top_k=input_data.top_k,
        allow_exact_match=input_data.allow_exact_match,
    )

    log_translation_in_background(
        background_tasks, result, input_data.text, input_data.session_id
    )

    return TranslationResponse(
        input_text=input_data.text,
        transcript=result.get("transcript"),
        translation=result.get("translation"),
        matched_sentence=result.get("matched_sentence"),
        glosses=result.get("glosses", ""),
        gloss_sequence=result.get("gloss_sequence", []),
        retrieved_examples=result.get("retrieved_examples", []),
        use_rag=result.get("use_rag", input_data.use_rag),
        top_k=result.get("top_k", input_data.top_k),
        landmark_file=result.get("landmark_file", ""),
        similarity=result.get("similarity"),
        landmark_url=result.get("landmark_url", ""),
        method=result.get("method", "unknown"),
        rag_mode=result.get("rag_mode", "none"),
        context_examples=result.get("context_examples", 0),
        animation=result.get("animation"),
        animation_url=result.get("animation_url"),
        animation_clips=result.get("animation_clips"),
    )


@app.post("/api/animate", response_model=AnimateResponse)
async def animate(request: AnimateRequest):
    """Resolve a gloss sequence to a hierarchical clip playlist.

    Unknown gloss tokens are reported in unresolved_tokens, tokens with no
    playable clip or landmark in unsupported_tokens; this endpoint never
    crashes on them and never substitutes other signs.
    """
    result = await stage_resolve_animation(request.gloss_sequence)
    return AnimateResponse(**result)


@app.get("/avatar/model.vrm")
def get_avatar_model():
    """Serve the project's VRM avatar model (single file, read-only).

    The web viewport loads this exact file (ISL-3D Avatar/Assets),
    so the avatar on screen is the project's own model.
    """
    if not VRM_MODEL_PATH.exists():
        raise HTTPException(status_code=404, detail="VRM avatar model not found on server")
    return FileResponse(
        path=str(VRM_MODEL_PATH),
        media_type="application/octet-stream",
        filename="model_isl.vrm",
    )


@app.post("/api/pipeline")
async def full_pipeline(
    file: UploadFile = File(...),
    background_tasks: BackgroundTasks = None,
    use_rag: bool = Query(True),
    top_k: int = Query(5, ge=1, le=20),
    language: Optional[str] = Query(None, max_length=16),
    session_id: Optional[str] = Query(None, max_length=MAX_SESSION_ID_CHARS),
):
    content = await _read_upload_capped(file)
    if not content:
        raise HTTPException(status_code=400, detail="Empty audio upload")
    try:
        result = await run_pipeline(
            audio_bytes=content,
            filename=file.filename or "audio.wav",
            use_rag=use_rag,
            top_k=top_k,
            language=language,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if not (result.get("transcript") or "").strip():
        # Silent/too-short clip: without this the endpoint returned 200 with an
        # empty gloss list and the UI drew a blank result card.
        raise HTTPException(
            status_code=400,
            detail="No speech detected - check the microphone and try again",
        )

    log_translation_in_background(
        background_tasks, result, result.get("transcript", ""), session_id
    )

    return result


@app.get("/api/history", dependencies=[Depends(require_admin_key)])
async def get_history(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    try:
        from crud import get_translation_history, get_translation_count
        async with AsyncSessionLocal() as db:
            history = await get_translation_history(db, limit=limit, offset=offset)
            total = await get_translation_count(db)
        return {
            "total": total,
            "showing": len(history),
            "history": [
                {
                    "id": str(h.id),
                    "input_text": h.input_text,
                    "output_glosses": h.output_glosses,
                    "matched_sentence": h.matched_sentence,
                    "similarity": h.similarity,
                    "method": h.method,
                    "created_at": h.created_at.isoformat() if h.created_at else None,
                }
                for h in history
            ],
        }
    except Exception as e:
        return {
            "total": 0,
            "showing": 0,
            "history": [],
            "note": "Database not available",
            "error": type(e).__name__,
        }


@app.get("/api/sessions", dependencies=[Depends(require_admin_key)])
async def get_sessions(limit: int = Query(20, ge=1, le=200)):
    """Recent interactive sessions (Slide 15: Postgres stores sessions).

    A session is one browser tab; turns counts the translations it ran. This
    is a read-only view of the rows the pipeline writes, not a new source of
    truth, and it degrades to an empty list when Postgres is down.
    """
    try:
        from crud import get_recent_sessions, get_session_count

        async with AsyncSessionLocal() as db:
            sessions = await get_recent_sessions(db, limit=limit)
            total = await get_session_count(db)
        return {
            "total": total,
            "showing": len(sessions),
            "sessions": [
                {
                    "id": str(s.id),
                    "created_at": s.created_at.isoformat() if s.created_at else None,
                    "last_seen_at": s.last_seen_at.isoformat() if s.last_seen_at else None,
                    "turns": s.turns,
                    "last_input": s.last_input,
                }
                for s in sessions
            ],
        }
    except Exception as e:
        return {
            "total": 0,
            "showing": 0,
            "sessions": [],
            "note": "Database not available",
            "error": type(e).__name__,
        }


@app.post("/api/ratings")
async def submit_rating(payload: RatingInput):
    """Store one reviewer fluency rating (Slide 13, stage 7: BLEU + ratings).

    BLEU cannot judge sign grammar, so the DFD pairs it with human ratings.
    This records exactly what was rated (input, glosses, method, RAG mode).
    It never invents a score: until a reviewer submits, the table stays empty.
    """
    if production_mode() and os.environ.get("ISL_ENABLE_PUBLIC_RATINGS", "0") != "1":
        raise HTTPException(status_code=403, detail="Public feedback is disabled")
    try:
        from models import HumanRating

        async with AsyncSessionLocal() as db:
            db.add(
                HumanRating(
                    input_text=payload.text.strip(),
                    glosses=payload.glosses.strip(),
                    method=payload.method,
                    use_rag=payload.use_rag,
                    rating=payload.rating,
                    comment=payload.comment,
                    rater=payload.rater,
                )
            )
            await db.commit()
        return {"stored": True, "rating": payload.rating}
    except Exception as e:
        raise HTTPException(
            status_code=503, detail=f"Rating store unavailable: {type(e).__name__}"
        )


@app.get("/api/ratings/summary", dependencies=[Depends(require_admin_key)])
async def get_rating_summary():
    """Aggregate stored ratings by RAG condition (degrades if Postgres is down)."""
    try:
        from sqlalchemy import func, select

        from models import HumanRating

        async with AsyncSessionLocal() as db:
            total = (
                await db.execute(select(func.count()).select_from(HumanRating))
            ).scalar_one()
            mean = (await db.execute(select(func.avg(HumanRating.rating)))).scalar()

            async def mean_for(use_rag: bool):
                return (
                    await db.execute(
                        select(func.avg(HumanRating.rating)).where(
                            HumanRating.use_rag.is_(use_rag)
                        )
                    )
                ).scalar()

            on_mean = await mean_for(True)
            off_mean = await mean_for(False)

        def rounded(value):
            return round(float(value), 3) if value is not None else None

        return {
            "total": total,
            "mean": rounded(mean),
            "rag_on_mean": rounded(on_mean),
            "rag_off_mean": rounded(off_mean),
        }
    except Exception as e:
        return {
            "total": 0,
            "mean": None,
            "rag_on_mean": None,
            "rag_off_mean": None,
            "note": "Database not available",
            "error": type(e).__name__,
        }


@app.get("/api/evaluation/runs", dependencies=[Depends(require_admin_key)])
async def get_evaluation_runs(limit: int = Query(20, ge=1, le=200)):
    """Persisted RAG ON/OFF evaluation runs (Slide 13, stage 7 -> D2)."""
    try:
        from eval_store import list_runs

        runs = await list_runs(limit=limit)
        return {"total": len(runs), "runs": runs}
    except Exception as e:
        return {
            "total": 0,
            "runs": [],
            "note": "Database not available",
            "error": type(e).__name__,
        }


@app.get("/api/gloss-vocabulary")
def get_gloss_vocabulary(limit: int = Query(100, ge=1, le=10000)):
    from gloss_lookup import load_vocabulary
    vocab = load_vocabulary()
    entries = []
    for i, (gloss, info) in enumerate(sorted(vocab.items())):
        if i >= limit:
            break
        entries.append({
            "gloss": gloss,
            "uid": info["uid"],
            "category": info["category"],
            "duration": info["duration"]
        })
    return {"total": len(vocab), "showing": len(entries), "entries": entries}


@app.get("/api/sentences")
def get_sentences():
    mapping = load_mapping()
    sentences = []
    for sentence, info in mapping.items():
        sentences.append({
            "sentence": sentence,
            "glosses": info.get("glosses", ""),
            "landmark_file": info.get("landmark_file", "")
        })
    return {"total": len(sentences), "sentences": sentences}


@app.get("/api/search")
async def search_sentences(q: str = Query(..., min_length=1, max_length=500), top_k: int = Query(5, ge=1, le=20)):
    from rag import search
    results = await _run_sync(search, q, top_k)
    return {"query": q, "results": results}


# =====================================================
# WEBSOCKET: Frontend Pipeline (stage streaming)
# =====================================================

@app.websocket("/api/pipeline/ws")
async def pipeline_websocket(websocket: WebSocket):
    if not await ws_manager.connect_frontend(websocket):
        return
    limiter = _ws_rate_limiter
    try:
        while True:
            raw = await websocket.receive_json()
            if limiter.check(client_key(websocket)):
                await websocket.send_json({"stage": "complete", "status": "error",
                    "result": {"error": "Too many requests; wait a minute and retry."}})
                await websocket.close(code=1008)
                return

            if not isinstance(raw, dict):
                problem = "Invalid message"
                await websocket.send_json(
                    {"stage": "input", "status": "error", "message": problem}
                )
                await websocket.send_json(
                    {
                        "stage": "complete",
                        "status": "error",
                        "result": {"error": problem},
                    }
                )
                continue

            input_mode = raw.get("input_mode", "text")
            text = raw.get("text") or ""
            audio_base64 = raw.get("audio_base64")
            session_id = raw.get("session_id")
            language = raw.get("language") or None

            problem = None
            if input_mode not in ("text", "speech"):
                problem = "input_mode must be 'text' or 'speech'"
            elif not isinstance(text, str) or len(text) > MAX_TEXT_CHARS:
                problem = f"text must be at most {MAX_TEXT_CHARS} characters"
            elif audio_base64 is not None and (
                not isinstance(audio_base64, str)
                or len(audio_base64) > MAX_AUDIO_B64_CHARS
            ):
                problem = "audio payload is too large"
            elif session_id is not None and (
                not isinstance(session_id, str)
                or len(session_id) > MAX_SESSION_ID_CHARS
            ):
                problem = "session_id is invalid"
            elif language is not None and (
                not isinstance(language, str) or len(language) > 16
            ):
                problem = "language is invalid"
            if problem:
                await websocket.send_json(
                    {"stage": "input", "status": "error", "message": problem}
                )
                await websocket.send_json(
                    {
                        "stage": "complete",
                        "status": "error",
                        "result": {"error": problem},
                    }
                )
                continue

            use_rag = bool(raw.get("use_rag", True))
            allow_exact_match = bool(raw.get("allow_exact_match", True))
            top_k = clamp_top_k(raw.get("top_k", 5))
            current_stage = "transcribing"

            try:
                # Stage 1: transcription
                await websocket.send_json({"stage": "transcribing", "status": "in_progress"})

                audio_bytes = None
                if input_mode == "speech" and audio_base64:
                    import base64
                    try:
                        audio_bytes = base64.b64decode(audio_base64, validate=True)
                    except Exception:
                        raise ValueError("Invalid audio_base64 payload")
                    if len(audio_bytes) > MAX_AUDIO_BYTES:
                        raise ValueError(
                            f"Audio upload exceeds {MAX_AUDIO_BYTES // (1024 * 1024)} MB"
                        )

                transcript, stt_result = await stage_transcribe(
                    text if input_mode == "text" else None,
                    audio_bytes,
                    "audio.webm" if audio_bytes else "audio.wav",
                    language,
                )
                if not transcript.strip():
                    raise ValueError(
                        "No speech detected - check the microphone and try again"
                        if input_mode == "speech"
                        else "Empty input: nothing to translate"
                    )

                result = {
                    "transcript": transcript,
                    "input_text": transcript,
                    "use_rag": use_rag,
                    "top_k": top_k,
                }
                if stt_result is not None:
                    result["stt"] = stt_result

                await websocket.send_json({
                    "stage": "transcribing",
                    "status": "done",
                    "transcript": transcript,
                })

                # Stage 1b (M2): Hindi -> English; retrieval/generation see English.
                stt_language = (stt_result or {}).get("language") or language
                english_text, translation = await _run_sync(
                    stage_translate, transcript, stt_language
                )
                if translation is not None:
                    result["translation"] = translation

                if translation and translation.get("detected_language") == "unsupported":
                    generated = unsupported_language_result(translation)
                    result.update(generated)
                    result["retrieved_examples"] = []
                    animation = await stage_resolve_animation([])
                    result["animation"] = animation
                    await websocket.send_json({
                        "stage": "retrieving",
                        "status": "done",
                        "retrieved_count": 0,
                        "retrieved_examples": [],
                        "similarity": None,
                    })
                    await websocket.send_json({
                        "stage": "generating",
                        "status": "done",
                        "glosses": "",
                        "gloss_sequence": [],
                        "method": "unsupported_language",
                    })
                    await websocket.send_json({
                        "stage": "animating",
                        "status": "done",
                        "landmark_url": "",
                        "landmark_file": "",
                        "clip_playlist": [],
                        "resolved_count": 0,
                        "unresolved_tokens": [],
                    })
                else:
                    # Stage 2: retrieval
                    current_stage = "retrieving"
                    retrieved = await _run_sync(stage_retrieve, english_text, use_rag, top_k)
                    result["retrieved_examples"] = retrieved
                    await websocket.send_json({
                        "stage": "retrieving",
                        "status": "done",
                        "retrieved_count": len(retrieved),
                        "retrieved_examples": retrieved,
                        "similarity": retrieved[0]["similarity"] if retrieved else None,
                    })

                    # Stage 3: gloss generation (receives retrieved context)
                    current_stage = "generating"
                    generated = await _run_sync(
                        stage_generate, english_text, retrieved, use_rag, allow_exact_match
                    )
                    result.update(generated)
                    if translation is not None and "translation" not in generated:
                        result["translation"] = translation
                    await websocket.send_json({
                        "stage": "generating",
                        "status": "done",
                        "glosses": result.get("glosses", ""),
                        "gloss_sequence": result.get("gloss_sequence", []),
                        "method": result.get("method"),
                        "rag_mode": result.get("rag_mode", "none"),
                        "context_examples": result.get("context_examples", 0),
                    })

                    # Stage 4: animation resolution (hierarchical retrieval)
                    current_stage = "animating"
                    animation = await stage_resolve_animation(
                        result.get("gloss_sequence", []),
                        sentence_hit_from_generated(
                            generated, result.get("gloss_sequence", [])
                        ),
                    )
                    result["animation"] = animation
                    await websocket.send_json({
                        "stage": "animating",
                        "status": "done",
                        "landmark_url": result.get("landmark_url", ""),
                        "landmark_file": result.get("landmark_file", ""),
                        "clip_playlist": animation["clip_playlist"],
                        "resolved_count": len(animation["resolved_tokens"]),
                        "unresolved_tokens": animation["unresolved_tokens"],
                        "unsupported_tokens": animation.get("unsupported_tokens", []),
                    })

                # Complete
                # Baked animation for the web player (sentence clip, else the
                # per-gloss clips in signing order).
                attach_baked_animation(result, generated)

                await websocket.send_json({
                    "stage": "complete",
                    "status": "done",
                    "result": {
                        "input_text": result.get("input_text"),
                        "transcript": result.get("transcript"),
                        "stt": result.get("stt"),
                        "translation": result.get("translation"),
                        "matched_sentence": result.get("matched_sentence"),
                        "glosses": result.get("glosses"),
                        "gloss_sequence": result.get("gloss_sequence"),
                        "retrieved_examples": result.get("retrieved_examples"),
                        "use_rag": result.get("use_rag", use_rag),
                        "top_k": result.get("top_k", top_k),
                        "similarity": result.get("similarity"),
                        "landmark_file": result.get("landmark_file"),
                        "landmark_url": result.get("landmark_url"),
                        "method": result.get("method"),
                        "rag_mode": result.get("rag_mode"),
                        "context_examples": result.get("context_examples"),
                        "animation": result.get("animation"),
                        "animation_url": result.get("animation_url"),
                        "animation_clips": result.get("animation_clips"),
                    },
                })

                # Notify Unity avatars: sentence file + per-gloss motion playlist.
                # Sentence level: landmark_file set, playlist empty -> play file.
                # Composed level: landmark_file empty, playlist carries the
                # per-gloss landmark clips in signing order -> play in sequence.
                # (Data over HTTP; WS carries references only.)
                await ws_manager.broadcast_to_avatars({
                    "type": "landmark_update",
                    "landmark_file": result.get("landmark_file", ""),
                    "landmark_url": result.get("landmark_url", ""),
                    "glosses": result.get("glosses", ""),
                    "playlist": [
                        {"gloss": e.get("gloss", ""),
                         "landmark_clip_url": e.get("landmark_clip_url", "")}
                        for e in (result.get("animation") or {}).get("clip_playlist", [])
                        if e.get("landmark_clip_url")
                    ],
                })

                # The WebSocket path is the primary UI path for speech, so it
                # writes the same session/history rows as the REST routes.
                spawn_background(
                    log_translation_background(
                        **translation_log_kwargs(
                            result,
                            result.get("transcript") or text,
                            session_id,
                        )
                    )
                )

            except WebSocketDisconnect:
                raise
            except Exception as e:
                # Validation errors are written for the user; anything else is
                # reduced to its type so internal paths/hosts stay server-side.
                message = (
                    str(e) if isinstance(e, ValueError)
                    else str(e.detail) if isinstance(e, HTTPException)
                    else f"Pipeline failed ({type(e).__name__})"
                )
                await websocket.send_json({
                    "stage": current_stage,
                    "status": "error",
                    "message": message,
                })
                # Always finish so connected frontends stop showing a spinner.
                await websocket.send_json({
                    "stage": "complete",
                    "status": "error",
                    "result": {"error": message},
                })

    except WebSocketDisconnect:
        ws_manager.disconnect_frontend(websocket)
    except Exception:
        # A malformed frame must not leak the connection: without this the
        # dead socket stays in frontend_connections forever.
        ws_manager.disconnect_frontend(websocket)
        try:
            await websocket.close()
        except Exception:
            pass


# =====================================================
# WEBSOCKET: Unity Avatar (file notifications; data via HTTP)
# =====================================================

@app.websocket("/api/avatar/ws")
async def avatar_websocket(websocket: WebSocket):
    if not await ws_manager.connect_avatar(websocket):
        return
    try:
        while True:
            data = await websocket.receive_json()
            if not isinstance(data, dict):
                await websocket.send_json(
                    {"type": "error", "message": "Invalid message"}
                )
                continue

            if data.get("action") == "request_landmark":
                landmark_file = data.get("landmark_file", "")
                if not isinstance(landmark_file, str) or len(landmark_file) > 256:
                    await websocket.send_json(
                        {"type": "error", "message": "Invalid landmark file name"}
                    )
                    continue

                # Reject path traversal and empty names explicitly. A plain
                # prefix check is not enough: "../landmarks_backup/x.json"
                # still starts with the landmarks directory as a string, so
                # containment must be checked against the resolved path.
                candidate = (LANDMARKS_DIR / landmark_file).resolve() if landmark_file else None
                inside = candidate is not None and candidate.is_relative_to(
                    LANDMARKS_DIR.resolve()
                )

                if not inside:
                    await websocket.send_json({
                        "type": "error",
                        "message": f"Invalid landmark file name: {landmark_file!r}",
                    })
                    continue

                try:
                    from landmarks import load_landmark_dataset, LandmarkValidationError
                    load_landmark_dataset(candidate)
                except LandmarkValidationError as e:
                    await websocket.send_json({"type": "error", "message": str(e)})
                    continue

                # WebSocket carries the file name/URL only; the landmark data
                # itself is fetched over HTTP to avoid duplicate transfer.
                await websocket.send_json({
                    "type": "landmark_file",
                    "landmark_file": landmark_file,
                    "landmark_url": f"/landmarks/{landmark_file}",
                })

    except WebSocketDisconnect:
        ws_manager.disconnect_avatar(websocket)
    except Exception:
        ws_manager.disconnect_avatar(websocket)
        try:
            await websocket.close()
        except Exception:
            pass
