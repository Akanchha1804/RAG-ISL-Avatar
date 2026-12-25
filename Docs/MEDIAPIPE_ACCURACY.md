# MediaPipe landmark accuracy - measured

Measured on 2026-12-07 on the same machine as `EVALUATION.md`.

Two questions are answered separately:

1. **How accurate is the hand model on labelled data?** FreiHAND's evaluation
   split ships 21-joint 3D annotations and camera intrinsics, so the same
   `hand_landmarker.task` used by the pipeline can be scored against ground
   truth.
2. **How well did extraction behave on the ISL videos?** The corpus has no
   landmark annotations, so accuracy there cannot be claimed. The audit
   reports detection coverage, tracker consistency, hand-vs-pose wrist
   agreement and temporal jitter instead.

## 1. Ground truth: FreiHAND evaluation split

3,960 real RGB images, 224x224, one hand each. 300 frames sampled evenly.
The reported detection is the highest-confidence hand, never selected using
the annotation.

| Configuration | Detected | 2D median | 2D PCK@10 px | 2D PCK@20 px | 3D aligned mean | 3D PCK@30 mm | 3D PCK@50 mm |
|---|---|---|---|---|---|---|---|
| IMAGE, 1 hand/frame | 272/300 (90.7%) | 5.96 px (2.66% of width) | 74.5% | 92.5% | 15.98 mm | 89.0% | 97.8% |
| VIDEO, 2 hands, production confidences | 264/300 (88.0%) | 8.36 px (3.73% of width) | 57.4% | 81.4% | 19.23 mm | 82.6% | 96.4% |

2D error is the image-plane distance between the annotated joint and the
prediction after projecting the annotation with the supplied intrinsics.

3D error uses MediaPipe's metric `hand_world_landmarks`. Two numbers are
reported:

- **root-relative** (no rotation alignment): mean 41.95 mm (IMAGE) /
  56.78 mm (VIDEO). This is large because the world landmarks are in a
  hand-centric frame, not the camera frame FreiHAND uses, so it mixes shape
  error with a fixed frame rotation.
- **similarity-aligned** (least-squares rotation, uniform scale and
  translation): mean 15.98 mm (IMAGE) / 19.23 mm (VIDEO). This is the
  handshape error, which is what the avatar bake consumes - it retargets
  joint angles, not absolute positions.

Per-joint 3D aligned error is smallest at the MCP joints (10-11 mm) and
largest at the thumb tip (32 mm) and middle fingertip (20 mm); 2D error is
7-11 px across joints. No joint shows the catastrophic offset that a
landmark-order mismatch would produce, so the MediaPipe and FreiHAND joint
orders agree.

### What this benchmark does and does not cover

- FreiHAND is close-up, one hand, studio-like. The ISL footage is a
  full-body 300x300 crop where the hand is much smaller, so the same model
  has fewer pixels per finger. The percentage-of-width figure (2.7%) does
  not transfer directly either: at 300 px it is about 8 px, but the ISL hand
  is also smaller within the frame.
- The VIDEO row feeds unrelated images as a stream, so the tracker has
  nothing real to follow. It is a worst-case tracking number, not the rate
  on the corpus. The corpus audit below is the in-domain measurement.
- 90.7% detection on an easy single-hand benchmark is the ceiling for this
  model at confidence 0.5; two-hand corpus coverage is lower, as expected.

## 2. Corpus audit: the clips the bake consumes

`backend/eval/audit_landmark_accuracy.py` over the cleaned files.

### Per-gloss clips (`output_landmarks_pose/gloss_*.json`, 4,879 clips)

| Measure | Value |
|---|---|
| Frames | 394,635 |
| Frames with at least one hand | 378,064 (95.8%) |
| Frames with a 33-point pose | 394,635 (100%) |
| One hand / two hands / none | 164,235 / 213,829 / 16,571 |
| Clips with an interior empty run | 2,423, longest 0.48 s |
| Handedness label agrees with nearer pose wrist | 96.3% of 591,893 instances |
| Clips whose label flips mid-clip | 0 |
| Frames with two hands sharing a label | 0 |
| Hand wrist vs nearest pose wrist | median 0.063 shoulder widths, p90 0.130, p95 0.164 |
| Within 0.1 / 0.2 shoulder widths | 79.1% / 97.3% |
| Jitter (second difference) | median 0.0271 sw, p90 0.113, p99 0.351 |

### Sentence clips (`output_landmarks/*_landmarks.json`, 102 clips)

| Measure | Value |
|---|---|
| Frames | 6,002 |
| Frames with at least one hand | 5,695 (94.9%) |
| One hand / two hands / none | 2,726 / 2,969 / 307 |
| Interior gaps | 44 clips, longest 0.48 s |
| Clips whose label flips mid-clip | 0 |
| Frames with two hands sharing a label | 0 |

These files have no pose, so the wrist-agreement and jitter columns are not
applicable.

### How to read these numbers

- **96.3% label agreement** means the tracker's handedness label points at
  the nearer pose wrist. It is a cross-model check, not ground truth: the
  pose model can be wrong too. The retargeters already ignore the label and
  resolve the signing side from the pose wrists, so a residual disagreement
  does not move an arm.
- **Hand-vs-pose wrist distance** is likewise consistency evidence. The
  worst clips (`exhaust_pump`, `settle`, `secondary`, `renewal`, `bear`) put a
  hand near the face or chest, or partly out of frame, where the pose wrist
  lags the hand. Visual overlays of those frames show the hand landmarks on
  the hand and the pose wrist trailing it; the hand data is the better of the
  two there, not the worse.
- **Jitter** is the second difference of every landmark over consecutive
  frames, normalised by shoulder width. Smooth signing still has curvature,
  so the p99 (0.33 sw) is motion, not noise. The median (0.023 sw) says a
  typical frame changes hand pose smoothly.
- **Gaps** are interior only. A hole that runs to the end of a clip is
  where the signer stopped, not missing footage, and is excluded. Every
  interior gap is below the 0.5 s hold threshold the cleaner enforces.
- **No accuracy number is claimed for ISL-CSLTR or CISLR.** There are no
  landmark annotations for those videos in this repo, so any "98% accurate
  on ISL" statement would be invented.

## 3. What this supports

- The hand model is accurate to a few percent of image width and about
  16 mm in aligned 3D shape on labelled close-up data; fingertips are the
  weakest joints, which matches the separate finding that finger MCP curls
  are the hardest channels to retarget.
- On the corpus, extraction found a hand in 95.8% of frames, produced no
  label flips or duplicate-label frames after cleaning, and its wrist sits
  within 0.2 shoulder widths of the independently estimated pose wrist in
  97.3% of instances.
- The avatar bake consumes joint angles from these landmarks; the measured
  avatar-vs-signer handshape MAE of 2.53 degrees in `EVALUATION.md` is the
  downstream consequence, not a separate accuracy claim.

## 4. Reproduce

```powershell
# Ground truth (758 MB archive):
# https://lmb.informatik.uni-freiburg.de/data/freihand/FreiHAND_pub_v2_eval.zip
cd ISL_MediaPipe
.venv312\Scripts\python.exe scripts\eval_freihand.py `
  --zip C:\path\FreiHAND_pub_v2_eval.zip --samples 300 `
  --json ..\backend\eval\results\freihand_eval.json

# Corpus audit
cd ..\backend
.venv\Scripts\python.exe eval\audit_landmark_accuracy.py `
  --dir ..\ISL_MediaPipe\output_landmarks_pose --pattern "gloss_*.json" `
  --json eval\results\landmark_audit_gloss.json
.venv\Scripts\python.exe eval\audit_landmark_accuracy.py `
  --dir ..\ISL_MediaPipe\output_landmarks --pattern "*_landmarks.json" `
  --json eval\results\landmark_audit_sentences.json

# Regression guard
.venv\Scripts\python.exe -m pytest tests\test_landmark_accuracy.py -q
```

Results written for this run: `backend/eval/results/freihand_eval.json`,
`landmark_audit_gloss.json`, `landmark_audit_sentences.json`.
