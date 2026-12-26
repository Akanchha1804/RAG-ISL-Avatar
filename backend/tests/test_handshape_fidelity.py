"""A backward or sideways bend is not a valid palmar curl."""
import importlib.util
import sys
from pathlib import Path
import numpy as np

EVAL = Path(__file__).resolve().parents[1] / "eval"
sys.path.insert(0, str(EVAL))
from validate_handshape_pilot import signed_flexion


def test_signed_flexion_distinguishes_backward_and_sideways():
    f = np.array([0., 1., 0.])
    palm = np.array([0., 0., 1.])
    across = np.array([1., 0., 0.])
    inward = signed_flexion(f + palm, f, palm, across)
    backward = signed_flexion(f - palm, f, palm, across)
    sideways = signed_flexion(f + across, f, palm, across)
    assert np.allclose(inward, (45, 0))
    assert np.allclose(backward, (-45, 0))
    assert np.allclose(sideways, (0, 45))
