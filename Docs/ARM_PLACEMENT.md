# Chest-level placement correction (MY and NAME)

> **Status 2026-12-01:** the committed `anim_gloss_my.json` / `anim_gloss_name.json`
> predated the idle-arm fix, so `tests/test_body_placement.py` failed (left hand
> 0.427 m above the hips vs the 0.10 m limit). Re-running the offline solver
> (`eval/rebake_gloss_placement.py --gloss my --gloss name`) from the current
> source puts the idle hand at 0.006 m above the hips, and the placement plus
> baked-animation tests now pass (14 passed). No Unity run was needed for this.

The old gloss clips had hands only. Their signing wrist was centred around the
mean detected hand position, with no body anchor. This translated a one-handed
chest sign across the midline; the untracked arm could also retain an overlapping
pose. Source videos show both MY and NAME signed with the right hand.

Changes:

- `ISL_MediaPipe/scripts/add_gloss_pose.py` extracts body pose from the same source
  video, then joins it to the existing cleaned hand frames by original frame index.
  Dimensions, fps, video identity, frame availability and pose coverage are checked.
  Original hand landmarks and timing are preserved.
- Pose-enriched clips are stored separately in `output_landmarks_pose/gloss_my.json`
  and `gloss_name.json`. No other gloss sources were rewritten.
- The Unity baker now includes pose-enriched gloss files and supports an incremental
  `SignBake.BakeSelected` entry point via `ISL_BAKE_CLIPS=gloss_my,gloss_name`.
- Unity could not start successfully in this execution environment (licensing/WMI
  initialization), so those two bakes were rebuilt with the offline VRM arm solver
  `backend/eval/rebake_gloss_placement.py`. That utility keeps signing-hand world
  orientation, finger rotations, frame count and fps. It places wrists relative
  to the measured shoulder midpoint, not the average detected wrist position.
- Torso clearance changes depth rather than moving a chest sign sideways.
- A hand never tracked in the source uses an explicitly neutral arm-at-side pose,
  not a fabricated second signing hand. The shared rest animation at the time held
  its hands in front of the body, so it was unsuitable for the inactive arm; the
  rebake keeps its own neutral solve rather than depending on the idle stance.
- Short low-confidence pose-depth gaps are bounded to eight source frames. Longer
  gaps fail rather than extrapolating a sign. MY needed four such samples; NAME
  needed none. The measured hand pixels continue to determine x/y placement.

Reproduce from the project root:

```powershell
ISL_MediaPipe/.venv312/Scripts/python ISL_MediaPipe/scripts/add_gloss_pose.py --gloss my --gloss name
backend/.venv/Scripts/python backend/eval/rebake_gloss_placement.py --gloss my --gloss name
backend/.venv/Scripts/python -m pytest backend/tests/test_body_placement.py backend/tests/test_baked_animation.py -q
```

Restart/reload the browser after rebaking: the avatar player caches clips for the
page session. Initial animation fetches now bypass the HTTP cache, so a reload
cannot reuse an older bake at the same URL. The tests check real clip laterality, frame alignment, timing,
signing-hand orientation/finger preservation and rejection of unbridgeable gaps.
The numerical target error checks solver agreement, not signer comprehension.
Only MY and NAME were corrected and visually checked; other hand-only glosses
may have the same placement problem and need their own source-pose extraction.

The web model loader also guards late GLTF callbacks after React StrictMode
cleanup. Without that guard, a disposed viewport could overwrite the next
viewport's rig reference and leave the visible avatar in a T-pose. Lifecycle
regression tests exercise the old-model-arrives-last case.
