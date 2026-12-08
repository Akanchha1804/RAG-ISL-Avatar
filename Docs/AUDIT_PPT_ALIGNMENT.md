# Audit: implementation vs. proposed RAG-ISL-Avatar architecture

Date: 2026-12-01
Scope: `D:\FY PROJECT` at HEAD `00168a7` plus uncommitted work.
Source of truth: `Docs/Presentation/Abstract Presentation.pptx` (18 slides), verified against
source code, data files, artifacts, tests, and running configuration.

This audit is read-only. No production behaviour was changed.

---

## 1. Verdict

The project is a **working assistive gloss-to-avatar prototype** with an honest coverage
story, a real speech path, and real baked motion. It is **not yet** the RAG-augmented
generator the proposal describes.

Three findings dominate:

1. **RAG ON does not augment generation.** A top-1 hit at similarity >= 0.75 returns that
   sentence's stored glosses and never calls the model. When it does call the model, it
   calls it with **no retrieved context**. Retrieval and generation are alternative paths,
   not retrieve-then-generate.
2. **The evaluation is fully leaked.** The 101 evaluation sentences *are* the 101 indexed
   sentences, and every one of the 477 T5 training rows derives from those same 101
   sentences. Recall@1 = 1.0 and exact-match = 81.19% measure memorisation, not generalisation.
3. **The avatar motion is real**, not a placeholder: 378 baked animation files, 275 per-gloss
   clips, sequential playback with blending in Three.js/VRM. Two placement tests were
   untracked and failing when this audit was written; both are now tracked and pass
   (`backend/tests/test_body_placement.py`).

Everything below is graded on evidence, not on the README.

---

## 2. Method

- Extracted all 18 slides from the PPTX with Python stdlib (`zipfile` + XML text).
- Read the pipeline, retrieval, generator, grammar, STT, MT, resolver, schemas, DB, and
  frontend modules end to end.
- Counted artifacts on disk (sentences, glosses, clips, landmarks, videos, index vectors).
- Cross-referenced `sentence_mapping.json`, `index/metadata.json`, `augmented_glosses.csv`,
  `ISL Corpus sign glosses.csv`, and `eval/references.csv` by normalised key.
- Ran the backend suite in the project venv (`backend/.venv`, Python 3.12.15) to get a
  real baseline.

Baseline (2026-12-01):

```
188 passed, 2 failed, 1 warning in 443.43s
FAILED tests/test_body_placement.py::... [my]
FAILED tests/test_body_placement.py::... [name]
```

Both failures are in `backend/tests/test_body_placement.py`, which is **untracked user work**
(new arm-placement assertions), not a regression in the committed suite.

Installed versions in `backend/.venv` match the pins: torch 2.14.1, transformers 5.20.1,
faiss-cpu 1.15.1, sentence-transformers 6.1.0, faster-whisper 1.2.1, SQLAlchemy 2.1.5.

---

## 3. Discrepancy register

Legend — **Type**: bug / missing / partial / architectural difference / unverified claim.
**Status**: what is actually true today.

| ID | Claim / expectation | Type | Priority | Status |
|----|--------------------|------|----------|--------|
| D1 | RAG retrieves context and feeds it into generation | bug | P0 | **Fixed:** context-capable checkpoint receives retrieved pairs; verified over REST (`t5_context`) |
| D2 | Evaluation on held-out data | missing | P0 | **Fixed:** 71/15/15 split; index ∩ test = 0 |
| D3 | Reproducible train/val/test splits | missing | P0 | **Fixed:** `build_splits.py` + `splits.json`, seed 42, corpus SHA-256 |
| D4 | FAISS index built from train split only | bug | P0 | **Fixed:** 71 train vectors, manifest digest recorded |
| D5 | RAG ON vs OFF controlled comparison | bug | P0 | **Fixed:** same checkpoint, `allow_exact_match=false`, k ∈ {2,3,5}; result is negative (ON ≤ OFF) |
| D6 | Avatar motion works | verified | P0 | **Fixed:** stale MY/NAME bakes re-generated; 264 backend tests pass |
| D7 | Unity WebGL is the renderer | architectural difference | P0/P1 | Resolved 2026-12-04: WebGL player + build pipeline added; Three.js is the labelled fallback |
| D8 | Distil-Whisper speech input | architectural difference | P1 | Unchanged: faster-whisper large-v3-turbo; noisy/Hindi mic cases untested |
| D9 | Hindi -> English normalisation | partial | P1 | Unchanged: Devanagari-gated OPUS-MT; romanised/mixed Hindi not handled |
| D10 | Contextual gloss generation + validation | partial | P1 | Context prompt live; token guard + content-coverage guard added; quality gain not measured |
| D11 | Gloss -> animation mapping | partial | P1 | Unchanged: exact token -> clip + narrow map + fingerspelling fallback |
| D12 | PostgreSQL integrated | verified | P2 | **Fixed:** system of record for clips, sessions, history, eval runs, and ratings; JSON fallback only when unreachable. Asset cross-check still absent |
| D13 | Evaluation breadth (20-300 sentences, latency, cross-browser) | missing | P2 | **Improved:** 30 held-out (test+val) with per-stage latency; cross-browser still missing |
| D14 | React + Tailwind frontend | verified | — | Accurate (Tailwind v4 via Vite plugin) |
| D15 | Configurable top-k (2-5) | verified | P2 | **Fixed:** 2-5 selector in `TextInput.jsx`; REST and WebSocket both send `top_k` |
| D16 | README describes the RAG path correctly | unverified claim | P0 | **Fixed:** architecture + measured status documented |
| D17 | Structured retrieved-context prompt | missing | P1 | **Fixed:** `context_v1` in use by the retrained checkpoint |
| D18 | Reproducible deployment | verified | — | Docker, Compose, Render, CI build + smoke all present |

---

## 4. Detailed findings

### D1 — RAG ON does not feed retrieved context to the generator

**Expected.** Speech/Text -> Normalise -> MiniLM -> FAISS top-k (2-5) -> retrieved
English/ISL pairs -> context prompt -> fine-tuned Flan-T5 -> gloss sequence.

**Actual.** `backend/main.py:504-627` (`stage_generate`):

1. `main.py:536-555` — exact dictionary lookup returns stored glosses (`direct_lookup`).
2. `main.py:563-578` — if `use_rag and retrieved` and `top[0].similarity >= SIMILARITY_MATCH_THRESHOLD`
   (0.75), return the stored glosses (`method="rag"`). **No model call.**
3. `main.py:585-589` — otherwise call `generate_gloss(text, retrieved_examples=None, use_rag=False)`.
4. `main.py:612-627` — word-by-word fallback.

`backend/gloss_generator.py:5-12` states this outright: generation "ALWAYS runs on the bare
training-format prompt ... with NO retrieved examples injected", and the few-shot builder
"must not be used in the live pipeline" because injecting pairs made the model stitch
retrieved glosses together.

**Root cause.** The fine-tuned checkpoint was trained *only* on
`"translate English to ISL: <sentence>"` (`models/isl_gloss_t5/TRAINING_INFO.txt`,
`notebooks/finetune_t5.py:25,97-101`). A context-formatted prompt is out of distribution, so
the initial attempt produced degenerate output. The workaround replaced RAG with a lookup
instead of retraining for the context format.

**Consequence.** `retrieved_examples` is still computed and returned to the UI, which makes
the response *look* RAG-augmented while generation is context-free.

**Proposed solution (P0).**
- Train one model on **both** prompt forms (context and no-context) with the same base model
  and decoding parameters. This satisfies "same model, only context differs".
- New structured prompt (see D17).
- `stage_generate` becomes: RAG ON -> retrieve -> build context prompt -> generate;
  RAG OFF -> bare prompt -> generate. Exact lookup moves behind an explicit
  `allow_exact_match` flag, default **off** in evaluation and clearly labelled in the demo.
- Keep `word_by_word` only as a last-resort fallback and mark it as such (already does).

**Dependencies.** GPU/CPU fine-tuning run (`notebooks/finetune_t5.py`), new prompt template,
updated tests, regenerated `TRAINING_INFO.txt`.

**Acceptance tests.**
- Unit: with `use_rag=True`, `generate_gloss` is called with a non-empty `retrieved_examples`
  list; with `use_rag=False`, it is called with `None`. (Monkeypatch the generator.)
- Unit: no code path returns `method="rag"` without a model call when `allow_exact_match=False`.
- Integration: same sentence under ON/OFF returns different inputs to the model; the only
  difference is the context block.

---

### D2 — Evaluation and index share the same 101 sentences (total leakage)

Measured on disk:

```
index sentences : 101
eval refs       : 101
refs in index   : 101 / 101
eval == index   : True
```

`index/metadata.json` lists exactly `sentence_mapping.json`'s keys, and
`eval/references.csv` is those same 101 sentences. `eval/run_retrieval_eval.py` probes include
verbatim corpus sentences (e.g. `"hi how are you"`), so `recall_at_1 = 1.0` is trivially
guaranteed: the answer is in the index, often at similarity 1.0.

`eval/run_translation_eval.py` routes every reference through the **exact** path
(`direct_lookup`, deterministic, no model), producing `exact_match = 82/101 = 81.19%`. That is
a dictionary-consistency check, not a translation score.

**Root cause.** The corpus is 101 sentences and was used simultaneously as vocabulary source,
T5 training input, FAISS content, and evaluation set. There is no held-out partition anywhere.

**Acceptance tests.**
- Assert `set(test_sentences) & set(index_sentences) == empty`.
- Assert `test_sentences` do not appear as substrings/near-duplicates of index entries above a
  fixed cosine threshold.
- Eval harness refuses to run if the split manifest is missing or the index was built from a
  split containing test data.

---

### D3 — No reproducible splits; row-level random split leaks paraphrases

`notebooks/finetune_t5.py:105` does `dataset.train_test_split(test_size=0.1, seed=...)` on
**rows**. `notebooks/augment_data.py:16-25,150-172` generates template paraphrases of the same
source sentences and dedupes only on exact lowercase string. The result: paraphrases of one
source sentence can land in both train and validation; the 477-row CSV is 101 source sentences
expanded by templates and rule transforms.

**Proposed solution (P0).**
- Introduce a stable `source_id` per corpus sentence and a `split` column
  (`train`/`val`/`test`) assigned by **group** (all paraphrases of a source stay together).
- Near-duplicate detection (normalised token Jaccard or embedding cosine >= 0.9) across groups
  before assigning splits; drop cross-split collisions.
- Commit `backend/data/splits.json` (seed, counts, hash of inputs) and a build timestamp.
- Index only `train`; keep `val`/`test` out of `sentence_mapping.json` used by retrieval.

**Acceptance tests.**
- Split manifest exists, is deterministic for a fixed seed, and its hashes match the CSV.
- Group membership is disjoint across splits.
- Rebuilding the index from the manifest never includes a test sentence.

---

### D4 — FAISS index is built from the whole corpus, not a train split

`backend/rag.py:67-92` embeds `load_mapping()` (all 101) and writes `IndexFlatL2`. There is no
split awareness, and `stage_retrieve` (`main.py:491-501`) queries that index directly.

**Proposed solution.** Point `rag.py` at `splits.json`; build from `train` only; store
`split` and content hash in `index/metadata.json`; rebuild automatically when the hash changes
(the existing `_index_matches_mapping` check already provides the hook).

**Acceptance tests.** Index metadata records `split="train"` and a hash; a test fails if any
test-sentence id appears in metadata.

---

### D5 — RAG ON vs OFF is not a controlled comparison

Because ON takes the extractive path and OFF takes the bare-prompt path (D1), the two
conditions differ in *whether a model runs*, not merely in *context availability*. Any
ON > OFF result would be an artifact.

Additionally, the eval harnesses are single-condition: retrieval measures recall/admission;
translation measures the exact path; animation measures landmark hits. No harness runs the
same sentences through ON and OFF with per-stage latency.

**Proposed solution (P0).**
- `eval/run_rag_ablation.py`: fixed `test` split, same model/decoding, `top_k` in {2,3,5},
  `use_rag` ON/OFF, record per-sentence gloss, BLEU / exact match / ISL-fluency rubric,
  per-stage latency (normalise, embed, search, generate, validate, resolve, animate).
- Report means, medians, and paired differences; only claim ON > OFF if the paired CI excludes 0.

**Acceptance tests.** The script writes `eval/results/rag_ablation.json` with both conditions
and latency for every sentence; a unit test asserts both conditions use the same model id.

---

### D6 — Avatar motion is real (verified), with one caveat

On disk:

```
backend/animations total: 378   (275 anim_gloss_*.json + 103 sentence-level)
backend/landmarks: 104 json
ISL_MediaPipe/output_landmarks: 379 json
ISL_MediaPipe/output_landmarks_pose: 375 json
CISLR videos: 7,050 mp4
ISL-CSLTR sentence folders: 101
ISL-CSLTR word folders: 114
```

`frontend/src/components/AvatarView.jsx` loads `model_isl.vrm` with Three.js, plays
`animation_url` for sentence hits or sequences `animation_clips` per gloss with a blend
window, and reports clips that are missing. `backend/main.py:720+` (`stage_resolve_animation`)
builds the playlist; `animation_resolver.py` resolves tokens and reports
`unresolved_tokens`. Baked clips come from `ISL-3D Avatar/Assets/Editor/SignBake.cs`.

**Caveat.** `tests/test_body_placement.py` (untracked) fails both parametrisations:
left hand 0.427 m from hip vs. the 0.10 m assertion. This is arm placement in the new
placement work, not a missing animation pipeline. It must be fixed or the assertion
re-baselined before claiming motion is stable.

**Verified coverage (matches README):**

| Metric | Value |
|---|---|
| Curated sentences | 101 |
| Fully animated | 101 |
| Partially animated | 0 |
| Not animated | 0 |
| Per-gloss clips | 275 |
| CISLR vocabulary glosses | 4,765 |
| Vocabulary with motion | 5.8% |
| Corpus token motion coverage | 100% |

---

### D7 — Unity WebGL is the stated target (resolved 2026-12-04)

The PPT targets a Unity WebGL avatar. The repository originally used Unity only as an
**authoring/bake tool** (`SignBake.cs`, `SignRetarget.cs`) and played the baked bone
rotations in the browser with Three.js + VRM (`AvatarView.jsx`).

That gap is closed. `Assets/Scripts/SignWebPlayer.cs` + `SignBridge` +
`Assets/WebGLTemplates/ISL` build to `frontend/public/unity/` through
`Assets/Editor/BuildWebGL.cs`, and `frontend/src/components/UnityAvatar.jsx` hosts the
player as the primary viewport. Three.js/VRM stays as the labelled fallback. The
artifact is git-ignored and needs a licensed Unity 6000.5.8f1 with the WebGL module to
rebuild; CI still does not build it. Verified in Chrome on 2026-12-04: the rebuilt
player animates through `TOMORROW -> YOU -> FREE` with no T-pose and no console errors
(see `Docs/UNITY_WEBGL.md`).

**Trade-offs.**

| | Three.js/VRM (fallback) | Unity WebGL (primary) |
|---|---|---|
| Works today | Yes, in-browser | Yes, built 2026-12-04 (git-ignored) |
| Payload | Small (VRM + JSON clips) | ~16 MB compressed build |
| CI | Headless build + smoke | Needs Unity licence, long builds |
| Mobile Safari | Good | Historically fragile |
| Fidelity | Baked rotations replayed exactly | Native UniVRM skinning |
| Effort to switch | Zero | Build pipeline + WebGL player + asset hosting |

**Resolution.** Unity WebGL is the runtime demo; Three.js/VRM is the labelled fallback.
The artifact is attached to the release rather than committed, and the Unity build is
not part of CI.

---

### D8 — Speech input works; STT model differs from the proposal

- `backend/stt.py` uses faster-whisper `large-v3-turbo` (int8, CPU), local model at
  `backend/models/faster-whisper-large-v3-turbo` (~1.6 GB). The PPT says Distil-Whisper.
  faster-whisper large-v3-turbo is **multilingual**, which is required for Hindi.
- `frontend/src/components/MicRecorder.jsx` probes supported MIME types (Safari fallback),
  caps recording at 30 s, cleans up the stream/URL, and surfaces errors.
- `frontend/src/App.jsx` sends `audio_base64` over `/api/pipeline/ws`;
  `backend/main.py:1100-1134` decodes it, transcribes, and emits the transcript as a stage
  message before generation.
- Empty/no-speech is handled with explicit messages (`main.py:1114-1119`).
- Typed input shares the same pipeline (`input_mode`).

**Discrepancy type:** architectural difference, not a defect. Document the substitution and
its rationale (Hindi support, CPU speed). Verify in the browser with a real microphone over
HTTPS/localhost, and test silence, noise, and long input.

---

### D9 — Normalisation is partial

- `backend/mt.py` uses `Helsinki-NLP/opus-mt-hi-en`, gated on Devanagari detection; English
  passes through unchanged.
- `backend/isl_grammar.py` canonicalises tokens (uppercase, punctuation, contractions,
  greeting/thank/go mapping, function-word dropping, limited SOV/WH/NEG reordering).
- `animation_resolver.normalize_gloss_sequence` widens clip coverage with a narrow map and
  safe suffix stemming.

**Gaps.**
- Romanised Hindi ("aap kaise ho") is not detected, so it reaches the English path.
- Mixed Hindi-English sentences are not segmented by language.
- Transcription errors (homophones, dropped words) are not corrected.
- Reordering is heuristic, not a full ISL grammar.

**Proposed solution (P1).** Add a `detect_language` step (script + a small fastText/langid
fallback), segment mixed input, and add a normalisation test matrix (Hindi, English, mixed,
romanised, noisy). Keep bypass for English.

---

### D10 — Gloss generation validation exists; context does not

Present:
- `main.py:597` rejects T5 output with tokens absent from the input
  (`gloss_tokens_in_input`), falling back rather than inventing signs.
- `isl_grammar.canonicalize` normalises order and records dropped tokens.
- `animation_resolver` reports `unresolved_tokens`; the UI reports unsupported signs and
  coverage (`GlossDisplay.jsx` computes remaining clips from the actual playlist).
- `method` exposes `direct_lookup` / `rag` / `t5` / `word_by_word`, so fallbacks are labelled.

Missing: retrieved-context generation (D1), vocabulary-constrained decoding, and a proper
ISL word-order model. The UI does not silently pretend English order is ISL, because the
method and dropped tokens are visible, but it also does not guarantee grammatical ISL.

---

### D11 — Gloss-to-animation mapping is exact-match plus a narrow normaliser

`animation_resolver.py:157-196` resolves a token to a CISLR vocabulary entry and attaches
`landmark_clip_url` from `gloss_landmarks.json` when status is `ready`. Unknown tokens go to
`unresolved_tokens`. `NORMALIZATION_MAP` covers hello/hi/hey -> namaste, thank(s) -> thank
you, go family, live. `_stem_to_gloss` only stems onto a real gloss.

Playback is per-clip sequencing with a blend (`AvatarView.jsx`), plus a fingerspelling path
(`backend/fingerspelling.py`, untracked) for letters. There is no learned sign mapping and no
smoothing beyond the clip crossfade.

**Acceptance tests.** Every playlist entry either has a valid landmark file or appears in
`unresolved_tokens`; a missing file never produces a blank frame without a UI message; the
playback order equals the gloss sequence; repeated glosses replay.

---

### D12 — PostgreSQL is optional logging, not a system of record

`backend/database.py` creates an async engine from `DATABASE_URL`; startup catches failures
and continues (`main.py:92-95`). `crud.log_translation_background` swallows errors so the
request never fails. Models: `TranslationHistory`, `SentenceClip`.

There is no consistency check between the DB rows, the FAISS metadata, and the motion files.
`docker-compose.yml` runs Postgres 16 plus backend; `render.yaml` deploys the backend; CI
builds both images and smoke-tests health/VRM without a database.

**Proposed solution (P2).** Add a `scripts/verify_assets.py` that cross-checks mapping,
index, landmarks, and animations, and persists a manifest hash. Keep the DB optional for the
demo but log the split/index version with each translation.

---

### D13 — Evaluation breadth

Existing results (`backend/eval/results/`):

| File | What it measures | Limit |
|---|---|---|
| `retrieval_eval.json` | 12 probes, recall@1/@3, admission | Probes include index sentences; recall 1.0 is trivial |
| `translation_eval.json` | 101 refs, exact match 81.19% | Uses the deterministic exact path, not T5/RAG |
| `animation_eval.json` | canonical-token animation coverage, 101/0/0 | Same 101 refs; no runtime playback check |
| `fidelity.json` | 288 files | Landmark fidelity, not end-to-end quality |

Missing: 20+ sentence end-to-end benchmark with latency, cross-browser runs, qualitative ISL
fluency rubric, and a real ON/OFF comparison. The 100-300 sentence target is met only in the
weak sense of a 101-sentence corpus; coverage is 101, not 100-300 independent test sentences.

---

### D14 — Frontend stack matches the proposal

React 19 + Vite 8 + Tailwind 4 (`frontend/src/index.css:1`, `vite.config.js`). This claim is
accurate. `api.js` handles REST; `ws.js` handles the WebSocket with reconnect/backoff. The UI
shows input, transcript, glosses, method, coverage, errors, and an avatar viewport.

### D15 — top-k is not exposed

`schemas.TextInput.top_k` is 1-20 default 5; `main.clamp_top_k` enforces it; the WS reads
`raw.get("top_k", 5)`. `frontend/src/api.js:22-28` sends only `text` and `use_rag`, and
`TextInput.jsx` has no k control. The proposal wants k = 2-5 configurable.

**Fix (P2).** Add a 2-5 selector, send `top_k`, and display the returned k. Keep the default 5.

### D16 — README overstates the RAG path

`README.md:291` accurately describes the current lookup-then-bare-prompt behaviour, but the
same document elsewhere states the curated/RAG path "is already correct" (around lines
348-356). It is correct *as a lookup*, not as retrieval-augmented generation. Relabel once D1
lands.

### D17 — The structured context prompt is not in use

`gloss_generator.build_prompt` emits:

```
Examples:
EN: <sentence> -> ISL: <glosses>
translate English to ISL: <query>
```

The requirement is a structured block with retrieved English/ISL pairs, a target English
line, and an explicit "Generate ISL gloss" instruction. The builder is disabled in the live
pipeline (D1). It will be replaced together with the retrain so the prompt matches the
training distribution exactly.

### D18 — Deployment is real

`backend/Dockerfile` (Python 3.12, CPU torch, libgomp, VRM copied to the fallback path),
`frontend/Dockerfile`, `docker-compose.yml` (Postgres + backend + frontend + volumes),
`render.yaml` (build with CPU torch index, health check, warmup), and CI (backend pytest,
frontend lint/test/build, Docker build + health/VRM smoke). This is stronger than the
proposal requires.

---

## 5. Leakage audit (summary)

| Check | Result |
|---|---|
| Eval refs disjoint from FAISS index | **No** — 101/101 overlap |
| Eval refs disjoint from T5 training inputs | **No** — all 101 sources present in 477 rows |
| Group-aware splits | **No** — row-level 90/10 |
| Near-duplicate detection | **No** — exact-string dedupe only |
| Split manifest / seed recorded | **No** |
| Index provenance (split, hash, build time) | **No** — only sentence list, dim, count |
| KB growth without retraining | Possible technically (index rebuild), but no split/version guard |

This is the single most important scientific defect after D1.

---

## 6. Phased plan

Each phase ends with the relevant tests, and the actual results are reported.

### Phase 0 — Measurement freeze (no behaviour change)
- Record baseline (done: 188 passed / 2 failed, both in untracked placement tests).
- Add per-stage timing to `run_pipeline` (normalise, embed, search, generate, validate,
  resolve, animate) and a 20-sentence smoke benchmark.
- Snapshot current gloss outputs for a fixed sentence list.
- **Exit:** `Docs/BASELINE.md` with reproducible commands and numbers.

### Phase 1 — P0: correct RAG, controlled evaluation, no leakage
1. Build `backend/data/splits.json`: `source_id`, group-aware train/val/test, near-dupe
   removal, seed and hashes.
2. Rebuild FAISS from `train` only; store split + hash in index metadata; auto-rebuild on
   mismatch.
3. Retrain Flan-T5 on both prompt forms (context and bare) with identical base model and
   decoding. Export one checkpoint.
4. Replace `stage_generate`: ON -> retrieve -> context prompt -> generate; OFF -> bare prompt
   -> generate; exact lookup behind `allow_exact_match` (off in eval).
5. Implement the structured context prompt from D17.
6. Add `eval/run_rag_ablation.py` with paired ON/OFF, k in {2,3,5}, per-stage latency,
   BLEU/exact/fluency.
- **Exit:** zero test/index overlap; ON/OFF differs only by context; ablation JSON committed;
  unit tests for the two generation calls pass.

### Phase 2 — P1: speech, normalisation, frontend integration
- Microphone end-to-end over localhost/HTTPS; silence/noise/long-input handling.
- Language detection + mixed-input segmentation; Hindi/English/mixed test matrix.
- Show transcript and normalised English before generation (WS already emits transcript;
  add normalised text).
- Expose top-k 2-5; show method badges and unsupported-sign counts.
- **Exit:** browser checks recorded; normalisation matrix passes.

### Phase 3 — P1: animation quality
- Fix the two `test_body_placement` failures (or re-baseline with evidence).
- Validate every landmark clip (`eval/run_motion_audit.py`) and every playlist file.
- Improve gloss->clip coverage (mapping, fingerspelling policy) and report unsupported signs.
- Verify blends, repeated glosses, and playback order in the browser.
- **Exit:** all motion tests pass; runtime playlist has no silent gaps.

### Phase 4 — P2: data, latency, DB, deployment, docs
- Expand the corpus toward 100-300 independent sentences with provenance.
- Latency profiling and optimisation; cross-browser matrix.
- Asset-consistency script (mapping/index/landmarks/animations); DB version logging.
- Update README and docs to the new architecture; keep the assistive-prototype framing.
- **Exit:** benchmark with 20+ (ideally 100) sentences and honest ON/OFF numbers.

### Phase 5 — Final validation
- Run the full suite, frontend tests, Docker smoke, and the end-to-end benchmark.
- Produce `Docs/EVALUATION.md` comparing targets and actuals, including negative results.
- State clearly: assistive prototype, not a replacement for certified human interpreters.

---

## 7. Honest framing

This system is an **assistive prototype**. Its glosses are heuristic or model-generated, its
motion covers all 101 curated sentences end to end (gloss by gloss) and 5.8% of the
vocabulary, and novel sentences are signed gloss-by-gloss rather than with fluent ISL
grammar. It must not be presented as a substitute for certified human interpreters or as a
production accessibility tool.

---

## 8. Decisions (approved 2026-12-01)

1. **Renderer: Unity WebGL is the primary target.** Three.js/VRM is the labelled fallback.
   The WebGL module, build scene, player, and static host were added, and the artifact was
   built and verified on 2026-12-04. See `Docs/UNITY_WEBGL.md`.
2. **GPU retraining available.** Phase 1 trains one checkpoint on both prompt forms.
3. **Exact lookup stays in the demo, labelled, and is excluded from evaluation** by
   `allow_exact_match=false`.

## 9. Implementation status

### Phase 0 — measurement freeze: done
- Baseline recorded: `188 passed, 2 failed` before changes (`196 passed, 2 failed` after
  adding the RAG-contract tests). Both failures are the untracked
  `tests/test_body_placement.py`, unrelated to the pipeline.

### Phase 1 — P0 RAG + leakage: complete (retrain done, result negative)
- `backend/build_splits.py` + `backend/data/splits.json`: group-aware 71/15/15 split,
  near-duplicate threshold 0.85, corpus SHA-256 recorded, deterministic for seed 42.
- `backend/rag.py`: FAISS now indexes **train only** (71 vectors, 0 test sentences), and
  metadata records split + manifest digest; stale/legacy indexes rebuild automatically.
- `backend/gloss_generator.py`: structured `context_v1` prompt; `supports_context_prompt()`
  selects it only when `TRAINING_INFO.txt` carries the marker, so the old checkpoint keeps
  its valid bare prompt.
- `backend/main.py`: `stage_generate(..., allow_exact_match=True)`; context-capable RAG ON
  calls the model with retrieved pairs, RAG OFF calls it without; the legacy extractive path
  is skipped once context is supported and every response carries `rag_mode` /
  `context_examples`.
- `backend/schemas.py`, REST + WebSocket: `allow_exact_match`, `rag_mode`,
  `context_examples` plumbed through.
- `backend/tests/test_rag_contract.py`: 8 tests pinning the contract (context reaches the
  model, ON/OFF differ only by context, lookup disabled for eval, split has no leakage,
  prompt shape, determinism).
- `notebooks/finetune_t5_context.py`: GPU script that builds context/bare rows from the train
  split, assigns paraphrases by Jaccard (drops ambiguous ones), trains one LoRA checkpoint,
  and writes `prompt_format=context_v1`.
- `backend/eval/run_rag_ablation.py`: paired ON/OFF on the test split, `allow_exact_match`
  False, warmup before timing, BLEU/ROUGE-L/exact/animation coverage, per-stage latency.

**Retrain runbook (CPU fallback used on this machine):** the local torch is CPU-only
(`torch 2.14.1+cpu`, no CUDA device) and HuggingFace `datasets` cannot import because
pyarrow's `_dataset` DLL is blocked by an Application Control policy. The script therefore
has a dependency-free `--simple` loop (plain tensors, no `datasets`/`accelerate`/Trainer):

```
cd backend
.venv\Scripts\python.exe ..\notebooks\finetune_t5_context.py ^
  --simple --epochs 6 --batch-size 16 --max-input 96 --max-target 32 ^
  --out models\isl_gloss_t5_context
```

Measured prompt lengths are p50 41 / p95 62 / max 68 tokens, so 96 is not truncating.
The trained checkpoint is written to `models/isl_gloss_t5_context` first; the legacy
`models/isl_gloss_t5` stays intact until the new one is verified and swapped deliberately.

**Retrain result (2026-12-01, CPU).** 644 rows (322 bare + 322 context), 71 train sources,
251 paraphrases kept, 6 epochs, LoRA r=8 (0.445% trainable). `train_loss 1.8132`,
`eval_loss 1.4533`, `prompt_format=context_v1` written. The new checkpoint was verified to
use the context prompt (`t5_context`, `context_examples=3` at that time; the live
prompt is capped at 2 — see the note below), then swapped into
`backend/models/isl_gloss_t5/`; the previous checkpoint is preserved at
`models/isl_gloss_t5_legacy/`.

Controlled ablation on held-out sentences (`allow_exact_match=false`, same checkpoint
both conditions, warmed, k ∈ {2,3,5}):

> **Superseded 2026-12-03.** The numbers below are the 2026-12-01 run, when the
> prompt carried up to 3 retrieved pairs. The live prompt is now capped at 2
> pairs (the trained shape, matching the DFD's "2–3") and the refreshed run is
> in `Docs/EVALUATION.md`: test 14/15, BLEU 88.70; test+val 29/30, BLEU 93.23;
> ON and OFF identical on all 30; `context_examples = 2`.

| Slice | Condition | Exact | BLEU | ROUGE-L | Total latency (k=3) |
|---|---|---|---|---|---|
| test (15) | RAG ON | 0.867 | 96.48 | 0.9533 | 432.0 ms |
| test (15) | RAG OFF | 0.867 | 96.48 | 0.9533 | 384.7 ms |
| test+val (30) | RAG ON | 0.800 | 79.93 | 0.9534 | 444.4 ms |
| test+val (30) | RAG OFF | 0.800 | 79.93 | 0.9534 | 392.8 ms |

**RAG ON produces identical glosses to RAG OFF on every held-out sentence** and costs
about 50 ms more per sentence. Before the faithfulness guards it cost one sentence
(`i am fine. thank you sir` → `I SIR`); that output is now rejected and falls back to the
faithful word-by-word path, so the two arms tie. Root causes of the null result:
(a) with 71 training sentences the nearest neighbours are weak — mean top-1 similarity
0.509 over 30 held-out sentences, only 4/30 at or above 0.60, so the context block is
mostly noise; (b) Flan-T5-small + 0.45% LoRA trained 6 epochs on CPU produces many
off-target outputs that the guards reject, so the rule-based path carries 21–22 of 30
sentences; (c) the remaining 6 exact misses are shared by both arms and are
normalisation/ordering disagreements with the curated reference (`TO`/`REALLY` retention,
`HAVE` insertion, adverb fronting), not retrieval failures.

This is reported as a negative result. The architecture is real and verifiable (retrieved
pairs reach the same model in ON and not in OFF); its quality is limited by corpus size,
model capacity, and training budget, not by a missing code path. Full numbers, per-stage
latency, method counts and reproduction commands: `Docs/EVALUATION.md`.

The earlier leaky results (`recall_at_1=1.0`, `exact_match_rate=0.8119`) are superseded:
the index now contains only train sentences (71 vectors, 0 test overlap), and retrieval
scores dropped accordingly (R@1 0.714, admission 0.833 — the two misses are test-split
targets that are now correctly unretrievable).

**Faithfulness guards added (both conditions):**
- token multiplicity: a gloss cannot repeat a word more often than the input has it
  (caught `I I YOU TRUST HOW`);
- content coverage (floor 0.5, negation never dropped): a truncation that reuses only
  real input words is rejected (caught `I SIR`).
Tests: `backend/tests/test_content_coverage.py`.

**Open Phase 1 follow-ups (not done):**
- n=30 is enough to rule out a large gain, not a small one; no significance claim is made.
- A GPU run with more epochs / a larger base model is untested and not assumed to help.
- The 6 shared exact misses belong to the P1 grammar/normalisation layer, not RAG.

## 10. Production hardening (2026-12-04)

- **Unity player shipped:** `frontend/public/unity/` is committed; the frontend
  image contains the primary renderer, and the Burst debug folder is ignored.
- **Schema migrations:** the backend entrypoint runs `alembic upgrade head`
  before uvicorn. `create_all()` remains a dev fallback only.
- **Strict readiness:** `/api/ready` returns 503 when the database, mapping,
  landmarks, animations, VRM, or required T5 checkpoint is missing. Compose and
  Render healthchecks use it; `/api/health` stays diagnostic.
- **Proxy completeness:** nginx now proxies `/animations` and `/clips_web` in
  addition to `/api`, `/clips`, `/landmarks`, and `/avatar`; the production
  build no longer falls through to the SPA shell for media.
- **Container hardening:** backend runs as UID 1000, the index cache is a named
  volume, uploads allow 25 MB, and the frontend image uses `npm ci`.
- **No first-request downloads:** the image bakes MiniLM (retrieval) and
  OPUS-MT (Hindi) with `HF_HUB_DISABLE_XET=1`; a live cold start had blocked a
  translate call for minutes while downloading. T5 and Whisper stay mounted.
- **Media mounts:** compose mounts `gloss_landmarks.json` (CISLR clip ranking)
  and the optional `Dataset/` (2D reference clips). Without them the seed warns
  and the Three.js video path is 404, while the Unity landmark path still works.
- **Top-k control:** 2-5 selector wired through REST and WebSocket (D15).
- **Deployment docs:** `Docs/DEPLOYMENT.md` covers Compose, models, migrations,
  backups, Render, and the remaining public-internet hardening (auth, TLS,
  rate limiting, closed database port).

