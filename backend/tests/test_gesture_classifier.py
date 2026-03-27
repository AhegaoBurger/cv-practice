import numpy as np
from src.processors.gesture import classify_gesture, is_finger_extended


# Helper: create fake landmarks as list of (x, y, z) tuples
# MediaPipe hand landmark indices:
#   0=wrist, 4=thumb_tip, 8=index_tip, 12=middle_tip, 16=ring_tip, 20=pinky_tip
#   Knuckle MCP joints: 5=index_mcp, 9=middle_mcp, 13=ring_mcp, 17=pinky_mcp
#   PIP joints: 6=index_pip, 10=middle_pip, 14=ring_pip, 18=pinky_pip

def _make_landmarks(positions: dict[int, tuple[float, float, float]]) -> list[tuple[float, float, float]]:
    """Build 21-landmark list, filling unspecified with (0.5, 0.5, 0.0)."""
    landmarks = [(0.5, 0.5, 0.0)] * 21
    for idx, pos in positions.items():
        landmarks[idx] = pos
    return landmarks


def test_open_palm():
    """All fingers extended = open_palm."""
    lm = _make_landmarks({
        2: (0.4, 0.6, 0.0), 3: (0.3, 0.5, 0.0), 4: (0.2, 0.4, 0.0),
        6: (0.4, 0.5, 0.0), 8: (0.4, 0.2, 0.0),
        10: (0.5, 0.5, 0.0), 12: (0.5, 0.2, 0.0),
        14: (0.6, 0.5, 0.0), 16: (0.6, 0.2, 0.0),
        18: (0.7, 0.5, 0.0), 20: (0.7, 0.2, 0.0),
    })
    assert classify_gesture(lm) == "open_palm"


def test_fist():
    """All fingers curled = fist."""
    lm = _make_landmarks({
        2: (0.4, 0.4, 0.0), 3: (0.45, 0.45, 0.0), 4: (0.5, 0.5, 0.0),
        6: (0.4, 0.4, 0.0), 8: (0.4, 0.6, 0.0),
        10: (0.5, 0.4, 0.0), 12: (0.5, 0.6, 0.0),
        14: (0.6, 0.4, 0.0), 16: (0.6, 0.6, 0.0),
        18: (0.7, 0.4, 0.0), 20: (0.7, 0.6, 0.0),
    })
    assert classify_gesture(lm) == "fist"


def test_thumbs_up():
    """Only thumb extended upward, other fingers curled."""
    lm = _make_landmarks({
        2: (0.4, 0.5, 0.0), 3: (0.35, 0.4, 0.0), 4: (0.3, 0.2, 0.0),
        6: (0.4, 0.4, 0.0), 8: (0.4, 0.6, 0.0),
        10: (0.5, 0.4, 0.0), 12: (0.5, 0.6, 0.0),
        14: (0.6, 0.4, 0.0), 16: (0.6, 0.6, 0.0),
        18: (0.7, 0.4, 0.0), 20: (0.7, 0.6, 0.0),
    })
    assert classify_gesture(lm) == "thumbs_up"


def test_thumbs_down():
    """Only thumb extended downward, other fingers curled."""
    lm = _make_landmarks({
        2: (0.4, 0.5, 0.0), 3: (0.35, 0.6, 0.0), 4: (0.3, 0.8, 0.0),
        6: (0.4, 0.4, 0.0), 8: (0.4, 0.6, 0.0),
        10: (0.5, 0.4, 0.0), 12: (0.5, 0.6, 0.0),
        14: (0.6, 0.4, 0.0), 16: (0.6, 0.6, 0.0),
        18: (0.7, 0.4, 0.0), 20: (0.7, 0.6, 0.0),
    })
    assert classify_gesture(lm) == "thumbs_down"


def test_peace_sign():
    """Index and middle extended, others curled = peace."""
    lm = _make_landmarks({
        2: (0.4, 0.5, 0.0), 3: (0.45, 0.5, 0.0), 4: (0.5, 0.55, 0.0),
        6: (0.4, 0.5, 0.0), 8: (0.4, 0.2, 0.0),
        10: (0.5, 0.5, 0.0), 12: (0.5, 0.2, 0.0),
        14: (0.6, 0.4, 0.0), 16: (0.6, 0.6, 0.0),
        18: (0.7, 0.4, 0.0), 20: (0.7, 0.6, 0.0),
    })
    assert classify_gesture(lm) == "peace"


def test_point_up():
    """Only index extended = point_up."""
    lm = _make_landmarks({
        2: (0.4, 0.5, 0.0), 3: (0.45, 0.5, 0.0), 4: (0.5, 0.55, 0.0),
        6: (0.4, 0.5, 0.0), 8: (0.4, 0.2, 0.0),
        10: (0.5, 0.4, 0.0), 12: (0.5, 0.6, 0.0),
        14: (0.6, 0.4, 0.0), 16: (0.6, 0.6, 0.0),
        18: (0.7, 0.4, 0.0), 20: (0.7, 0.6, 0.0),
    })
    assert classify_gesture(lm) == "point_up"


def test_point_down():
    """Only index extended downward = point_down."""
    lm = _make_landmarks({
        0: (0.5, 0.3, 0.0),
        2: (0.4, 0.4, 0.0), 3: (0.45, 0.4, 0.0), 4: (0.5, 0.35, 0.0),
        6: (0.4, 0.4, 0.0), 8: (0.4, 0.8, 0.0),
        10: (0.5, 0.4, 0.0), 12: (0.5, 0.2, 0.0),
        14: (0.6, 0.4, 0.0), 16: (0.6, 0.2, 0.0),
        18: (0.7, 0.4, 0.0), 20: (0.7, 0.2, 0.0),
    })
    assert classify_gesture(lm) == "point_down"


def test_unknown_gesture():
    """Ambiguous landmarks return 'unknown'."""
    lm = _make_landmarks({
        2: (0.4, 0.5, 0.0), 3: (0.45, 0.5, 0.0), 4: (0.5, 0.55, 0.0),
        6: (0.4, 0.5, 0.0), 8: (0.4, 0.2, 0.0),
        10: (0.5, 0.5, 0.0), 12: (0.5, 0.2, 0.0),
        14: (0.6, 0.5, 0.0), 16: (0.6, 0.2, 0.0),
        18: (0.7, 0.4, 0.0), 20: (0.7, 0.6, 0.0),
    })
    assert classify_gesture(lm) == "unknown"
