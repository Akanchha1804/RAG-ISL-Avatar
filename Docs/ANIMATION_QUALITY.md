# Animation quality: source recovery and human-hand retargeting

The Unity bake and Unity editor preview now use the same SignRig.ApplyFrame entry point.
The WebGL player replays the resulting rotations with frame interpolation. Original
MediaPipe landmark clips and source recordings are not replaced.

## Shared pipeline

1. Pose wrist and hand tracks are assigned to the anatomical side. Short gaps
   are interpolated by the existing tracker; isolated wrist-position outliers
   are corrected only when adjacent measured body-pose positions agree.
2. The palm uses two measured polar axes (finger direction and index/thumb side)
   rather than deriving its roll solely from a potentially inverted normal.
   Wrist flexion and torso/arm placement remain constrained.
3. The four fingers are fitted to measured curl and spread, with MCP flexion
   and limited abduction, then anatomical PIP/DIP hinges. The thumb retains
   its separately measured compound motion. Distal and intermediate fingers
   no longer aim independently in arbitrary directions.
4. Baked wrist tracks reject isolated flips and bound rapid changes outside
   reviewed contact anchors. Finger tracks use a centred filter and a
   frame-rate-aware 700 degrees/second limit. All original frame times remain
   intact. A fast sign still needs source review: excessive filtering or a
   false landmark can change its meaning.
5. A reviewed shared palm-supported thumbs-up constraint can be selected by
   source-specific phase metadata, not sentence names or copied animations.
   It creates anatomically curled four fingers, thumb-up right fist, open
   left supporting palm and a paired IK contact, with eased approach/release,
   chest gesture and optional open-palm keyframes. Any clip can supply the
   same metadata. Never infer a sign's meaning merely from hand proximity.

## Source recovery

Use the original video's exact filename from the pose JSON, not the legacy
sentence mapping's video_used field. They can differ. The recovery utility
accepts explicitly selected sentence clips:

    ISL_MediaPipe\.venv312\Scripts\python.exe -B ISL_MediaPipe\scripts\recover_occluded_hands.py --clip can_i_help_you_landmarks --clip how_can_i_help_you_landmarks --clip i_can_not_help_you_there_landmarks --out .bake-temp\review-pilot

The utility stages candidates and review sheets; it does not replace raw
files or auto-publish results. It adds only measurements that agree across
multiple wrist-focused crops and a nearby track observation, preserving
existing detections and source timing. If the hand is genuinely obscured,
it may remain unresolved. Review the source alongside the overlays (green:
recovered, blue: original) before promoting the staged data into
ISL_MediaPipe/output_landmarks_pose_reviewed.

A reviewed source may contain reviewed_support_gestures. The four-frame
arrays are [start, full strength, hold through, end] in clip-local indices.
contact, open and fist control the paired pose; chest_guide plus chest_mix
control the chest gesture; chest_before indicates its order in the source;
smooth_left/right are two-frame bounds; settle guides the return. right_open
and right_open_keys optionally specify the source-confirmed open right hand.
Keys contain frame, up, forward and across components. Do not hand-label a
gesture until its original footage has actually been checked.

The pilot includes Help Me, Can I Help You, How Can I Help You and I Cannot
Help You There. The three new recordings contributed two, zero and five
additional crop-recovered hand observations respectively. The contact gesture
was visually confirmed in each reference video. The remaining ambiguous
observations are NOT claimed to be recovered measurements.

## Validation and incremental bake

Use the storage guard and selected bake procedure in AGENTS.md. No full
library bake is necessary to evaluate the change. Use SignRender.RenderCli
with ISL_RENDER_CLIP=anim_name.json and a fresh ISL_RENDER_OUT to inspect
actual baked frames and hand close-ups. Then play the same clip in the browser
using Unity WebGL. Compare the hand shape, orientation, wrist path, contact
and transition timing to the original signer, not just the numerical tests.

Existing animations not selected for rebake retain their earlier rotations.
Neither this pipeline nor a smooth render certifies ISL semantic correctness:
unobservable or contradictory landmarks require original-footage review,
better source data, or a validated gesture template. Obtain a qualified
signer's feedback before releasing a sign as correct.

The standalone dictionary HELP clip uses the same reviewed contact constraint with support_thumb_tucked=true, because its source signer keeps the thumb tucked instead of extended. Its source clip is trimmed; reviewed phase keys use local array indices, while the original recorded frame_index and timestamp_ms are preserved.

Another reusable contact primitive, reviewed_palm_contacts, takes a phase array and aligns the open left/right palms with opposed physical normals and paired IK. Used only after confirming actual palm-to-palm contact in the source. The standalone Namaste source was reviewed before applying it.

## Signed joint and tip-contact pilot (Dec 25)

The 4,907-file rebake passed numerical unit-quaternion and speed checks, but visual review showed merged fingers and missing pinch contact. The later pilot measures signed palmar flexion, not the magnitude of arbitrary lateral/backward landmark bends, and fits each finger in a common plane with calibrated absolute spread. Thumb opposition is corrected only when the same tip contact is supported by several measured frames. Finger-tip lengths were measured on the actual distal-weighted mesh, rather than inferred from a fixed generic hand. The source frames OPEN 29, POINT 25 and GOOD MORNING 21 are narrow visual controls; run backend/eval/validate_handshape_pilot.py plus tests/test_handshape_fidelity.py. These checks complement, rather than replace, the original source and native-signer review. The sixteen word/sentence clips and three alphabet clips in the pilot are separate from the rest of the completed library; do not rebake the full corpus again without separate approval.


## Pointing direction and depth (Dec 25 evening)

Unsigned angle agreement does not establish which way a finger points. The exact local CISLR sources of YOU, ME and I were reviewed. A new reusable reviewed_directional_gestures phase array preserves an outward index ray for YOU, an index pointed back toward the chest for ME, and an upright thumb at the chest for I. Original frames and source names are unchanged; validated with backend/eval/validate_pointing_direction.py. The Unity player adds a 30-degree three-quarter view, adjustable +/-70-degree angle, pause, half-speed playback and runtime-only softer body-skin shading. These controls do not change the baked pose or original VRM. The staged depth, smoothed-mesh and PBR viewers were checked in a local headless Chrome WebGL smoke test (load, ready state, view controls, playback). The live player now uses the wrist-adaptive viewer with `?mesh=wrist-adaptive` (`wrist-adaptive-view-20261226/index.html`): it serves `/unity/mesh-variants/model_isl_wrist_adaptive.vrm`, leaving the original `/avatar/model.vrm` untouched. The variant combines PBR body-skin shading with softer arm lighting and wrist-orientation skin correctives; geometry, rig, textures and the VRM source asset remain separate from the original. Earlier staged variants (`smoothed`, `pbr`, `arm-soft`) and their viewers remain on disk, and the legacy `/unity/index.html` entry point redirects to the live wrist-adaptive viewer.

## Dictionary GOOD and FOOD (Dec 26)

The exact local sources of GOOD and FOOD were reviewed before adding opt-in metadata to `output_landmarks_pose_reviewed`. GOOD uses `reviewed_pinch_gestures` to preserve the source thumb-finger pinch contact instead of an open or merged handshape; `validate_reviewed_gestures.py` reports valid unit quaternions and a 15.02 degree maximum finger step. FOOD uses `reviewed_fingertip_targets` for the near-mouth hand placement and the source thumb-to-gathered-fingertips contact, with wrist-orientation-adaptive skin correctives applied at presentation time; its maximum finger step is 8.05 degrees. These are measured retargeting checks, not claims of native-signer validation.

## Dictionary CONGRATULATIONS handshape (Dec 26)

The exact CISLR `c9hrMSMJFgw.mp4` source frames show a right-hand thumbs-up: the thumb is upright and the index, middle, ring and little fingers are curled into the held fist. The signed-flexion retargeter preserves that shape directly from the reviewed landmarks, including the curled four fingers and the upright thumb. `reviewed_finger_extensions` remains an opt-in primitive for source-reviewed straight, close-together finger phases (for example open-palm poses), but it is not appropriate for a fist/thumbs-up phase and is not applied to this clip. The dictionary animation is the direct 41-frame bake of `output_landmarks_pose_reviewed/gloss_congratulations.json`; `validate_reviewed_gestures.py` reports valid unit quaternions and a 28.0 degree maximum finger step (the frame-rate-aware 700 degrees/second cap at 25 fps). As elsewhere, this is a measured retargeting check, not a claim of native-signer validation.
