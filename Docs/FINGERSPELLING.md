# Indian Sign Language fingerspelling fallback

## Status

The alphabet fallback is **enabled** for words that are absent from the word
registry. All 26 letters are real ISL handshapes extracted from the official
ISLRTC alphabet footage; no handshape is invented and no letter is derived from
a word sign. The fallback remains experimental assistive playback, not a claim
of fluent ISL or of Deaf comprehension.

Word-sign `anim_gloss_i.json` means the pronoun **I**, not the alphabet letter
**I**. The letter has its own clip, `fingerspell_i.json`; the backend requires
that exact name in the manifest and never accepts a word bake as a letter.

## Source and rights

| Field | Value |
|---|---|
| Title | Alphabets A Z in ISL |
| Publisher | Indian Sign Language Research and Training Centre (ISLRTC) |
| Video | https://www.youtube.com/watch?v=VdwKSyza5oI |
| Retrieved | 2026-12-10 |
| Rights basis | ISLRTC FAQ Q23, https://islrtc.nic.in/faq/ |
| Attribution | Indian Sign Language Research and Training Centre, Department of Empowerment of Persons with Disabilities, Ministry of Social Justice and Empowerment, Government of India. |

FAQ Q23 permits use of the ISL Dictionary for research, teaching, and the
development of ISL-related technology, provided the data are not resold or used
for profiteering and proper acknowledgement is given. This project uses the
footage for non-commercial research and assistive playback and keeps the
attribution above in `backend/fingerspelling/manifest.json`. The source video is
not committed to the repository; only the retargeted, derived animation clips
are shipped.

The official Drive dictionary has no individual A-Z files. `A/Alphabet.mp4` and
`F/Fingerspell.mp4` are word signs, not letters, so the alphabet video is the
only source used here. ASL and Irish Sign Language alphabets are not substitutes.

## Shipped clips

`backend/animations/fingerspell_a.json` ... `fingerspell_z.json` are baked from:

- `ISL_MediaPipe/output_landmarks_pose_fingerspell/fingerspell_<letter>.json`
- a 960x960 crop around the signer (`x=480, y=60` in the 1920x1080 source),
  because the hands are too small for reliable detection in the full frame;
- one reviewed hold window per letter, recorded in
  `ISL_MediaPipe/fingerspelling_source.json` as `hold_start` / `hold_end`
  seconds relative to the segment start.

The hold window keeps the formed handshape and stops before the signer lowers
the arms, so joins between letters do not dip to the waist. J and Z keep their
full movement because motion is part of the letter.

Accepted variants are recorded in the same file: C Sign 1, E Sign 1, I Sign 1,
J Sign 1, T Sign 1, U Sign 1, V Sign 1, and Z Sign 1. A, B, D, F, G, H, K, L, M,
N, O, P, Q, R, S, W, X, and Y use the only form taught in the source.

## Reproduce

The source video is not in the repository. Pass a local copy:

```powershell
cd "D:\FY PROJECT"
$env:PYTHONPATH="D:\FY PROJECT\ISL_MediaPipe\.venv\Lib\site-packages"
& "C:\Users\user\AppData\Local\Programs\Python\Python312\python.exe" `
  "ISL_MediaPipe\scripts\extract_fingerspelling.py" `
  --video "C:\path\to\islrtc_alphabet.mp4"
```

The extractor reuses `extract_pose_hands.py` and writes pose plus both hands to
`output_landmarks_pose_fingerspell/`. It applies the reviewed hold window
directly, so a fresh extraction needs no separate trimming step.

Bake in Unity, either from **Tools > ISL > Bake Fingerspelling Animations** or
headless:

```powershell
& "C:\Program Files\Unity\Hub\Editor\6000.5.8f1\Editor\Unity.exe" `
  -batchmode -quit -projectPath "D:\FY PROJECT\ISL-3D Avatar" `
  -executeMethod SignBake.BakeFingerspelling
```

The alphabet bake writes `fingerspell_<letter>.json` without the `anim_` prefix.
A full word bake only prunes `anim_*.json`, so it cannot delete the alphabet.
`backend/fingerspelling/manifest.json` lists all 26 files, their source segment,
variant, and review record. `reviewed_alphabet()` re-reads the manifest on each
request and only accepts a complete, valid letter set.

## Routing

1. Prefer a recorded sentence clip.
2. Otherwise play each available baked word sign in gloss order.
3. A word that exists in the word registry but has no bake stays unavailable;
   it is never replaced by fingerspelling (for example BRAVE).
4. A token absent from the registry is spelled only when every letter is
   reviewed. No partial word is ever played.
5. Otherwise the word remains in the gloss text and the missing letters are
   reported.

Only ASCII English letters up to 32 characters are supported. There is no
transliteration of Hindi, number conversion, or punctuation stripping, so names
with hyphens or apostrophes are not spelled. Repeated letters get separate
clips. The three.js and Unity players both blend clip joins (0.12 s).

## Validation

Measured on 2026-12-10 after the final bake:

- **26 / 26** letter clips exist; 20-41 frames each; 0.80-1.64 s at 25 fps;
  8.48 MB total.
- Schema and quaternion check: **0 problems**; every quaternion finite and
  unit-length; 0 duplicate consecutive frames.
- `SignValidate.ValidateFingerspelling`: **26 / 26** clips resolved and applied;
  0 failures; **0 of 1,311** sampled hand positions inside the torso capsule.
  Finger-joint mean error is at most 1.6 deg across the alphabet.
- Source-frame audit: each letter's hold window was checked against the official
  video for the title, handedness, handshape, and the absence of the lowering
  tail. The highest-wrist-angle letters (B, K, O, T, U) were also rendered on the
  avatar and inspected.
- End-to-end routing: RAHUL -> 5 letter clips, ISRO -> 4, Z -> 1; BRAVE remains
  `word_animation_missing`; I plays the pronoun word sign.
- Tests: `tests/test_fingerspelling.py` and `tests/test_baked_animation.py`
  pass (**27 passed**).

**No native ISL signer has reviewed these clips yet.** The manifest records this
honestly (`review.native_signer_validation: false`) and names the reviewer as an
automated source-frame audit. A Deaf/ISL signer review is still required before
calling the alphabet production-validated, and before making comprehension
claims.

## Verification commands

```powershell
cd "D:\FY PROJECT\backend"
$env:RATE_LIMIT_PER_MINUTE="0"
& .venv\Scripts\python.exe -m pytest tests\test_fingerspelling.py tests\test_baked_animation.py -q
```

```powershell
cd "D:\FY PROJECT\frontend"
node node_modules/vitest/vitest.mjs run
```
