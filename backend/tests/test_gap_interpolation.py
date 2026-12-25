"""Gap interpolation keeps the metric hand world set alongside pixels."""
import importlib.util
import os
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# batch_process is an offline MediaPipe script. The backend test environment
# has no cv2/mediapipe, so stub the imports needed at module load for the pure
# frame helpers below.
had_csltr_dir = 'ISL_CSLTR_DIR' in os.environ
if not had_csltr_dir:
    os.environ['ISL_CSLTR_DIR'] = tempfile.mkdtemp(prefix='isl-csltr-')
stubbed = []
if importlib.util.find_spec('cv2') is None:
    sys.modules['cv2'] = types.ModuleType('cv2')
    stubbed.append('cv2')
if importlib.util.find_spec('mediapipe') is None:
    mp = types.ModuleType('mediapipe')
    mp.tasks = types.SimpleNamespace(
        BaseOptions=lambda **kwargs: None,
        vision=types.SimpleNamespace(
            HandLandmarker=object,
            HandLandmarkerOptions=lambda **kwargs: None,
            RunningMode=types.SimpleNamespace(VIDEO=1),
        ),
    )
    sys.modules['mediapipe'] = mp
    stubbed.append('mediapipe')
spec = importlib.util.spec_from_file_location(
    'batch_process', ROOT / 'ISL_MediaPipe/batch_process.py'
)
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)
if not had_csltr_dir:
    os.environ.pop('ISL_CSLTR_DIR', None)
for name in stubbed:
    sys.modules.pop(name, None)


def _hand(index, x=0.5, with_world=True):
    hand = {
        'hand_index': index,
        'landmarks': [{'x': x, 'y': 0.5, 'z': 0.0} for _ in range(21)],
        'handedness': 'Right',
        'handedness_score': 0.9,
    }
    if with_world:
        hand['world'] = [
            {'x': float(i), 'y': 0.0, 'z': 0.0} for i in range(21)
        ]
    return hand


def test_interpolated_frame_keeps_and_interpolates_world():
    first = _hand(0, x=0.4)
    last = _hand(0, x=0.6)
    for point in last['landmarks']:
        point['y'] = 0.7
    for i, point in enumerate(last['world']):
        point['x'] = float(i + 10)
    data = {
        'frames': [
            {'frame_index': 0, 'hands': [first]},
            {'frame_index': 1, 'hands': []},
            {'frame_index': 2, 'hands': [last]},
        ]
    }
    out = B.interpolate_gaps(data)
    gap = out['frames'][1]['hands'][0]
    assert gap['landmarks'][0] == {'x': 0.5, 'y': 0.6, 'z': 0.0}
    assert len(gap['world']) == 21
    assert gap['world'][0] == {'x': 5.0, 'y': 0.0, 'z': 0.0}
    assert gap['world'][20] == {'x': 25.0, 'y': 0.0, 'z': 0.0}


def test_interpolated_frame_omits_world_when_endpoints_lack_it():
    data = {
        'frames': [
            {'frame_index': 0, 'hands': [_hand(0, with_world=False)]},
            {'frame_index': 1, 'hands': []},
            {'frame_index': 2, 'hands': [_hand(0, with_world=False)]},
        ]
    }
    out = B.interpolate_gaps(data)
    assert 'world' not in out['frames'][1]['hands'][0]
