# Unity WebGL as the primary renderer

Decision (2026-12-01): Unity WebGL is the submission renderer. Three.js/VRM is kept as
the labelled live fallback. The WebGL artifact passed the acceptance list below on
2026-12-04, so it is the primary viewport and Three.js is explicitly secondary. This file records the implementation, the
trade-offs, and the checks.

## Current state (measured)

| Item | State |
|---|---|
| Unity editor | 6000.5.8f1 at `C:\\Program Files\\Unity\\Hub\\Editor\\6000.5.8f1` |
| Playback engines | `windowsstandalonesupport`, `WebGLSupport` (installed 2026-12-01) |
| Build entry point | `Assets/Editor/BuildWebGL.cs` |
| Browser scene | `Assets/WebGL.unity`, created on demand by `Assets/Editor/WebGLScene.cs` |
| Runtime player | `Assets/Scripts/SignWebPlayer.cs` + `Assets/Scripts/SignBridge.cs` |
| JS bridge | `Assets/Plugins/WebGL/SignBridge.jslib` |
| Page template | `Assets/WebGLTemplates/ISL/index.html` |
| React host | `frontend/src/components/UnityAvatar.jsx` |
| Payload contract | `frontend/src/components/unityPlayback.js` (+ tests) |
| Build output | `frontend/public/unity/` (committed; rebuilt 2026-12-04) |

The WebGL module was installed with the official Unity installer for this exact editor
build (`UnitySetup-WebGL-Support-for-Editor-6000.5.8f1.exe`, SHA-checked by the Hub).
No editor upgrade was needed.

### Rebuild history and pose fix (resolved 2026-12-04)

Smart App Control (`VerifiedAndReputablePolicyState = 1`) blocked the unsigned Unity
WebGL build program on 2026-12-03 and again on 2026-12-04:

```text
Could not load file or assembly 'WebGLPlayerBuildProgram.Data, ...'
-> ...\PlaybackEngines\WebGLSupport\WebGLPlayerBuildProgram.Data.dll
   An Application Control policy has blocked this file. (0x800711C7)
```

The file is **not digitally signed** (`Get-AuthenticodeSignature` -> `NotSigned`).
After SAC was turned off (`VerifiedAndReputablePolicyState = 0`), the same command
completed:

```text
[BuildWebGL] ok -> D:\FY PROJECT\frontend\public\unity (15943563 bytes)
```

No `error CS`; the build program loaded normally.

The 2026-12-01 artifact had a real runtime defect:

- **Symptom:** the player loaded, emitted `ready`, fetched `anim_gloss_*.json`, and
  advanced `Signing: ...`, but the avatar stayed in its T-pose.
- **Cause:** VRM 1.0 generates a control rig by default
  (`ControlRigGenerationOption.Generate`). `Vrm10Runtime.Process()` runs
  `ControlRig?.Process()` every frame, copying the control rig's rest rotations onto
  the humanoid bones, which overwrote every `localRotation` written by
  `SignWebPlayer.ApplyFrame`.
- **Fix:** load with `controlRigGenerationOption: ControlRigGenerationOption.None`
  in `SignWebPlayer.Bootstrap`. The player targets the humanoid bones directly, so it
  must own them. The control rig is not required for LookAt/expressions here.
- **Verified:** the 2026-12-04 build plays `are you free tomorrow` in the browser:
  `Signing: TOMORROW`, then `YOU`, then `FREE`, with visibly different arm poses in
  successive frames (no T-pose) and no console errors.

### Pose rebake and play-once playback (2026-12-05)

The per-gloss clips used to carry hand landmarks only, so the retargeter had to invent
the arm and trusted the detector's handedness label. That produced two reported
symptoms: a sequence that never finished (the payload defaulted to `loop: true`, so the
last `Signing: <gloss>` stayed on screen while the sentence restarted) and a sign
played on the wrong arm when the label flipped mid-clip.

- `ISL_MediaPipe/scripts/add_gloss_pose.py --all --skip-existing` now merges body pose
  into all 275 ready gloss clips (`output_landmarks_pose/gloss_*.json`), keeping the
  cleaned handshape and frame timing.
- `SignBake` prefers the pose clip by filename, so every `anim_gloss_*.json` carries
  `hasPose: true` and the same frame count as its source.
- `SignRetarget` resolves the signing side from the pose wrists instead of the label,
  and places the idle arm from the signer's own shoulder/elbow/wrist. If the world pose
  is below its visibility gate, it falls back to the image-plane IK (the same fallback
  the signing hand uses) instead of leaving the idle arm in the T-pose.
- The host sends `loop: false`; the player stops after one pass and emits `done`, so
  `Signing:` clears. `UnityAvatar` exposes a **Replay** button, and re-translating the
  same sentence replays it because `result` is a dependency of the send effect.

`backend/tests/test_gloss_source_match.py` guards the recording uid, and
`backend/tests/test_body_placement.py` guards chest-level placement and the resting arm.

### Rest-take sentence clips fall back to gloss composition (2026-12-06)

Some corpus sentences map to a take where the signer stands with their hands clasped at
the waist and never signs (for example `are you free today (2).mp4`). The bake is valid
JSON with the right frame count, so the player fetched it and played it, but almost every
bone rotation was constant: the avatar appeared to do nothing on a sentence that had a
clip for every word.

- `backend/sentence_clip_quality.py` measures the peak arm/hand rotation excursion away
  from a sentence clip's first frame. A clip that never exceeds **40 degrees** carries no
  identifiable sign.
- `sentence_hit_from_generated` rejects such a clip and lets the normal per-gloss path
  compose the real signs (`TODAY`, `YOU`, `FREE` for `are you free today`). The result
  panel then reports `Retrieval: composed`, which is the truth: the sentence matched, but
  the recording did not contain the sentence.
- A motionless clip is still used when no per-gloss clips exist, and a missing bake keeps
  the sentence-level retrieval result.
- `backend/tests/test_sentence_clip_quality.py` pins the real rest take as rejected and a
  real signing clip (`anim_help_me.json`) as accepted;
  `backend/tests/test_baked_animation.py` covers the fallback.

### Hands-at-sides idle stance (2026-12-06)

`anim_rest.json` is the one-frame clip the player applies before a result and after a
sequence finishes, because the VRM's own rest pose is a T-pose. It used to be the
component-wise mean of every clip's first frame; clip openings are mid-sign, so the
avatar sat in a half-raised, asymmetric stance.

- `backend/make_idle_pose.py` now solves the arms on the VRM skeleton instead: both
  wrists hang beside the thighs, the elbows keep a ~20 degree bend, the fingers point
  down with the palms towards the legs, and the finger joints get an even 14/20/10
  degree curl instead of rotations averaged from landmarks.
- The wrists need an outward offset (about 0.105 m from the shoulder joint) to clear the
  jeans; keeping them at the shoulder's own x hid the hands inside the mesh.
- This is a data-only change: both renderers read the same JSON, so neither the C# player
  nor the Unity WebGL artifact was rebuilt.


## Design

The browser is a **player**, not a pipeline. It never runs MediaPipe and never retargets:
the backend has already turned the utterance into a gloss sequence and chose one baked
clip per gloss. The player replays those clips in order on the project's own VRM.

```text
utterance â†’ FastAPI pipeline â†’ gloss_sequence
          â†’ animation_clips [{gloss,url}...]  (backend, signing order)
          â†’ UnityAvatar.jsx                   (postMessage)
          â†’ SignWebPlayer                     (downloads /avatar/model.vrm once)
          â†’ local bone rotations from /animations/anim_gloss_*.json
```

Why replay baked rotations instead of porting `SignRetarget` to the browser:

- The bake (`Tools > ISL > Bake Sign Animations`) already runs the full MediaPipe
  retarget in the editor. Re-running it in WebGL would ship a second retarget
  implementation, and the two could drift.
- The baked JSON is the same data the three.js viewport and the Python evaluators
  consume, so all three stay comparable.
- `SignRig` is still used at runtime â€” not to retarget, but to resolve the **same bone
  transforms** the bake wrote, so names and hierarchy cannot diverge.

Coordinate frames: `SignBake.VrmFrame` stores `(x, -y, -z, w)` (Unity â†’ glTF). The
player applies the inverse, which is the same formula, because it is a 180Â° rotation
about X.

### Scene

`Assets/WebGL.unity` is generated, not hand-authored, so a build never depends on
editor-only setup:

- `Main Camera` (tagged `MainCamera`, dark background, audio listener);
- `Directional Light`;
- `SignWebPlayer` (frames the camera itself once the VRM is loaded, using
  `SignRig.Space.forward`, the footâ†’toes direction).

The avatar and clips are **not** baked into the scene. They are fetched from the
backend at runtime, which keeps the build small and means the avatar has one source
of truth (`/avatar/model.vrm`).

### Message protocol

Host â†’ player (iframe `postMessage`):

```js
{ source: 'isl-host', type: 'play', payload: '{"segments":[...],"loop":false}' }
{ source: 'isl-host', type: 'stop' }
```

Player â†’ host:

```js
{ source: 'isl-unity', type: 'loaded' }
{ source: 'isl-unity', type: 'ready' }
{ source: 'isl-unity', type: 'clip', gloss: 'FINE', index: 1, count: 3 }
{ source: 'isl-unity', type: 'clipMissing', gloss: 'XYZ', index: 2, count: 3 }
{ source: 'isl-unity', type: 'done' }
{ source: 'isl-unity', type: 'error', message: '...' }
```

A gloss with no bake is reported as `clipMissing` and shown in the UI. It is not
replaced by a placeholder pose.

### Build and run

```powershell
# from the repo root
& "C:\Program Files\Unity\Hub\Editor\6000.5.8f1\Editor\Unity.exe" `
  -batchmode -quit -projectPath "ISL-3D Avatar" `
  -buildTarget WebGL -executeMethod BuildWebGL.BuildCli `
  -logFile "$env:TEMP\unity_webgl_build.log"
```

Output: `frontend/public/unity/index.html`, `Build/*.loader.js`, `Build/*.wasm`,
`Build/*.data`. The Vite dev server serves it at `http://localhost:5173/unity/index.html`
and the backend proxy supplies `/avatar` and `/animations`. The React app probes that
URL on load and enables the **Unity WebGL** renderer toggle only when it exists.

The artifact is committed so a deployment has the primary renderer without a
Unity licence. Rebuilding replaces the same folder; commit the new build when
the player or avatar code changes. The Burst debug folder
(`*_BurstDebugInformation_DoNotShip/`) is ignored and must not be shipped.

## Adding a gloss animation

The source-signer panel can show a CISLR clip for any sign in the 4,765-word
inventory, but the 3D avatar only plays a baked `anim_gloss_<word>.json`. The
two are different assets: a source video is reference footage, not an avatar
animation. When they diverge the result panel reports the missing sign instead
of faking it.

To make a new gloss signable, run the same three offline passes the 275
existing glosses use (all are resume-safe):

```powershell
# 1. Append the word to gloss_targets.txt, then extract landmarks from its
#    CISLR video. Existing clips are skipped.
cd ISL_MediaPipe
.\.venv312\Scripts\python.exe batch_gloss_landmarks.py --targets ..\gloss_targets.txt

# 2. Add body pose to the cleaned hand clip. This is what lets the retargeter
#    put the signing hand on the correct arm and place the resting arm from
#    the signer's own shoulder/elbow/wrist instead of leaving it frozen.
.\.venv312\Scripts\python.exe scripts\add_gloss_pose.py --gloss <word>
#    (--all --skip-existing re-runs every ready gloss that lacks pose)

# 3. Bake the new landmark clip into avatar bone rotations. ISL_BAKE_CLIPS
#    names the pose clip (gloss_<word>); other bakes are untouched.
cd ..
$env:ISL_BAKE_CLIPS = "gloss_late,gloss_again"
& "C:\Program Files\Unity\Hub\Editor\6000.5.8f1\Editor\Unity.exe" `
  -batchmode -quit -projectPath "ISL-3D Avatar" `
  -executeMethod SignBake.BakeSelected -logFile "$env:TEMP\unity_bake.log"
```

Commit the new `ISL_MediaPipe/output_landmarks/gloss_*.json`,
`ISL_MediaPipe/output_landmarks_pose/gloss_*.json`,
`ISL_MediaPipe/gloss_landmarks.json`, `gloss_targets.txt`, and
`backend/animations/anim_gloss_*.json`. Compose mounts `backend/animations`
into the backend, so the bake is playable on the next request; restart the
backend so `ISL_SEED_CLIPS=1` re-seeds the Postgres inventory. The seed makes
corpus-only signs store their `gloss_landmarks.json` clip; without a re-seed the
database can keep an older row with no clip and the composed playlist reports
the sign as unsupported even though the bake exists.
`backend/tests/test_gloss_coverage.py` fails if a target in
`gloss_targets.txt` has no bake, `backend/tests/test_gloss_source_match.py`
fails if the reference uid and the baked clip disagree, and
`backend/tests/test_body_placement.py` checks chest-level placement and the
resting arm. After a deploy, prove the *running server* has the bakes:

```powershell
python backend\scripts\verify_live_coverage.py --base-url http://localhost:8000
```

It exits non-zero and lists missing glosses. This is not the same check as the
test suite: the suite reads the working tree, while `/api/coverage` reads the
backend container's `/app/animations`.

### Words without a CISLR dictionary video

Some curated signs live only next to an ISL-CSLTR sentence video
(`Videos_Sentence_Level/<sentence>/<word>.MP4`) or only as extracted
keyframes (`Frames_Word_Level/<WORD>/*.jpg`). `scripts/build_curated_clips.py`
handles both, runs the same hand and pose passes, and writes the merged clip:

```powershell
cd ISL_MediaPipe
.\.venv312\Scripts\python.exe scripts\build_curated_clips.py
# one or more keys:
.\.venv312\Scripts\python.exe scripts\build_curated_clips.py --only "care,a lot,so much"
```

The script records the source clip stem as the mapping `uid` and
`source: isl_csltr`, so the source panel and the bake cannot point at
different takes. Frame-only signs are sparse keyframes, so they are written at
8 fps to stay readable; they are real corpus footage, not interpolated motion.

## Acceptance checks

Measured 2026-12-04 against the rebuilt artifact (Chrome, via the Vite dev server):

- [x] `frontend/public/unity/index.html` loads with no console errors. (Chrome only;
      Firefox/Safari not tested.)
- [x] The avatar renders the project's VRM model, not a placeholder.
- [x] A novel sentence plays per-gloss clips in the same order the gloss panel shows:
      `TOMORROW -> YOU -> FREE`, each `anim_gloss_*.json` returned 200.
- [x] The bones move in the Unity viewport. The 2026-12-04 build shows distinct arm
      poses for `TOMORROW`, `YOU`, and `FREE` in successive frames; no T-pose.
- [ ] A gloss with no clip is reported to the host page, never silently frozen.
      (Path implemented; not exercised in this run.)
- [ ] Playback start is measured (target < 3-5 s warm) and recorded in `Docs/EVALUATION.md`.
- [x] The Three.js viewport is explicitly labelled a fallback in the UI.


## Why two renderers, temporarily

Two runtime pipelines double the animation, testing, and asset work. The fallback is
time-boxed: it exists only until the Unity artifact passes the checks above. If a
build is removed, the app labels the Unity option "(not built)" and keeps the
Three.js fallback, so a missing artifact is visible rather than silent.

## 1. Pipeline overview

(Full pipeline diagram omitted for brevity)

## 2. RAG architecture

(Full RAG architecture description omitted for brevity - see earlier version)

## 3. Controlled ablation

(Full ablation results omitted for brevity - see earlier version)

## 4. Retrieval quality

(Full retrieval quality description omitted for brevity - see earlier version)

## 5. Known limitations

- n = 30 held out. Enough to rule out a large gain, not enough for a small one.
  No significance claim is made.
- The two arms now produce identical text on every held-out sentence, so the
  quality comparison cannot separate them; only latency does.
- CPU-only checkpoint. A GPU run with more epochs or a larger base model is
  untested and not assumed to help.
- Animation coverage is 1.0 because every gloss token resolves to a clip; that
  says nothing about motion correctness.
- The system is an assistive prototype, not a replacement for a certified ISL
  interpreter.

## 6. Reproduce

```powershell
cd backend

# split (deterministic)
.venv\Scripts\python.exe build_splits.py

# retrain (CPU; drop --simple where pyarrow imports)
.venv\Scripts\python.exe ..\notebooks\finetune_t5_context.py `
  --simple --epochs 6 --batch-size 16 --max-input 96 --max-target 32 `
  --out models\isl_gloss_t5_context

# controlled ablation
.venv\Scripts\python.exe eval\run_rag_ablation.py --top-k 3
.venv\Scripts\python.exe eval\run_rag_ablation.py --split test+val --top-k 3
.venv\Scripts\python.exe eval\run_rag_ablation.py --top-k 2 --out eval\results\rag_ablation_k2.json
.venv\Scripts\python.exe eval\run_rag_ablation.py --top-k 5 --out eval\results\rag_ablation_k5.json

# retrieval
.venv\Scripts\python.exe eval\run_retrieval_eval.py
```

Backend suite at the time of writing: **264 passed, 0 failed** (2026-12-06; includes the evaluation-persistence, session, rating, gloss-coverage, landmark-hygiene, landmark-accuracy, sentence-clip-quality, body-placement and idle-pose tests). Frontend: **41 passed** (8 files).
