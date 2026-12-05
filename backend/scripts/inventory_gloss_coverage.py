"""Report the gap between gloss landmark clips and baked avatar animations.

Run from the repo root. A gloss can have a CISLR source clip and still have no
avatar bake; the UI reports those as missing signs. This script makes the gap
visible before a demo.
"""

import json
import pathlib

root = pathlib.Path('.')
mp = root / 'ISL_MediaPipe'
lm = mp / 'output_landmarks'
gloss_files = sorted(p.name for p in lm.glob('gloss_*.json'))
print('gloss landmark files:', len(gloss_files))
m = json.loads((mp / 'gloss_landmarks.json').read_text(encoding='utf-8'))
print('mapping keys:', len(m), 'ready:', sum(1 for v in m.values() if isinstance(v, dict) and v.get('status') == 'ready'))
bakes = sorted(p.name for p in (root / 'backend' / 'animations').glob('anim_gloss_*.json'))
print('bakes:', len(bakes))
baked_gloss = {n[len('anim_gloss_'):-len('.json')] for n in bakes}
lm_gloss = {n[len('gloss_'):-len('.json')] for n in gloss_files}
print('landmark-but-not-baked:', len(lm_gloss - baked_gloss))
print(sorted(lm_gloss - baked_gloss)[:40])
targets = root / 'gloss_targets.txt'
if targets.exists():
    t = [x.strip() for x in targets.read_text(encoding='utf-8').splitlines() if x.strip()]
    print('gloss_targets:', len(t))
    missing = [x for x in t if x.lower().replace(' ', '_') not in baked_gloss]
    print('targets not baked:', len(missing))
    print(missing[:40])
