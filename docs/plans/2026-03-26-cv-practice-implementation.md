# CV Practice System Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a modular CV practice system with swappable processors, real-time React dashboard, and gesture-controlled SO-ARM100 robot simulation.

**Architecture:** Monolithic Python backend (FastAPI) runs camera capture + CV processing in a background thread, pushes results via asyncio.Queue to WebSocket sender. React frontend (Vite + Tailwind v4 + Jotai) displays annotated feed, processor switcher, robot state, and gesture log.

**Tech Stack:** Python 3.11+ / FastAPI / OpenCV / MediaPipe / MuJoCo / ultralytics | Vite / React 19 / Tailwind v4 / Radix/shadcn / Jotai / pnpm

**Spec:** `docs/specs/2026-03-26-cv-practice-system-design.md`

---

## File Map

### Backend (`backend/`)

| File | Responsibility |
|------|---------------|
| `pyproject.toml` | Python project config, dependencies |
| `config.yaml` | Runtime config (controller type, camera, safety) |
| `src/main.py` | FastAPI app, WebSocket endpoint, pipeline thread, startup/shutdown |
| `src/camera.py` | OpenCV VideoCapture wrapper (read frames, release) |
| `src/processors/base.py` | `BaseProcessor` ABC, `ProcessorResult`, `Detection`, `RobotCommand` dataclasses |
| `src/processors/gesture.py` | MediaPipe Hands gesture recognition + classification |
| `src/processors/detection.py` | YOLOv8 object detection |
| `src/processors/segmentation.py` | MediaPipe segmentation |
| `src/processors/pose.py` | MediaPipe Pose body estimation |
| `src/robot/base.py` | `BaseRobotController` ABC, `RobotState` dataclass |
| `src/robot/mujoco_controller.py` | MuJoCo sim controller wrapping SO-ARM100 model |
| `src/gesture_mapping.py` | Gesture label → `RobotCommand` mapping + debounce logic |
| `tests/test_processors_base.py` | Tests for data models and ProcessorResult |
| `tests/test_gesture_classifier.py` | Tests for gesture classification logic |
| `tests/test_gesture_mapping.py` | Tests for gesture → command mapping + debounce |
| `tests/test_robot_base.py` | Tests for RobotCommand/RobotState |
| `tests/test_mujoco_controller.py` | Tests for MuJoCo controller |
| `tests/test_camera.py` | Tests for camera wrapper |
| `tests/test_main.py` | Integration tests for WebSocket endpoint |

### Frontend (`frontend/`)

| File | Responsibility |
|------|---------------|
| `package.json` | Dependencies and scripts |
| `vite.config.ts` | Vite config with WebSocket proxy |
| `tsconfig.json` | TypeScript config |
| `index.html` | HTML entry point |
| `src/main.tsx` | React entry point |
| `src/App.tsx` | Root layout with 4-area dashboard grid |
| `src/shared/config/websocket.ts` | WebSocket URL and reconnect config |
| `src/shared/hooks/use-websocket.ts` | WebSocket connection hook + Jotai atoms |
| `src/shared/types.ts` | TypeScript types matching WebSocket protocol |
| `src/features/video-feed/video-feed.tsx` | Camera feed display (base64 → img) |
| `src/features/processor-select/processor-select.tsx` | CV mode switcher buttons |
| `src/features/robot-state/robot-state.tsx` | Joint angle sliders visualization |
| `src/features/gesture-log/gesture-log.tsx` | Detection history list |
| `src/styles.css` | Tailwind v4 imports + dark mode |

---

## Task 1: Backend Project Scaffolding

**Files:**
- Create: `backend/pyproject.toml`
- Create: `backend/src/__init__.py`
- Create: `backend/src/processors/__init__.py`
- Create: `backend/src/robot/__init__.py`
- Create: `backend/tests/__init__.py`
- Create: `backend/config.yaml`

- [ ] **Step 1: Create pyproject.toml with all dependencies**

```toml
[project]
name = "cv-practice-backend"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    "fastapi>=0.115.0",
    "uvicorn[standard]>=0.34.0",
    "websockets>=14.0",
    "opencv-python>=4.10.0",
    "mediapipe>=0.10.18",
    "numpy>=1.26.0",
    "mujoco>=3.2.0",
    "pyyaml>=6.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0",
    "pytest-asyncio>=0.24.0",
    "httpx>=0.28.0",
]

[build-system]
requires = ["setuptools>=75.0"]
build-backend = "setuptools.backends._legacy:_Backend"

[tool.setuptools.packages.find]
where = ["."]
include = ["src*"]

[tool.pytest.ini_options]
pythonpath = ["."]
```

- [ ] **Step 2: Create config.yaml**

```yaml
camera:
  device: 0
  width: 640
  height: 480
  fps: 30

processor:
  default: gesture
  confidence_threshold: 0.7

robot:
  controller: mujoco
  model_path: ../robotics/so-arm101-training/SO-ARM100/Simulation/SO101/so101_new_calib.urdf
  assets_dir: ../robotics/so-arm101-training/SO-ARM100/Simulation/SO101/assets
  safety:
    max_velocity: 0.5
    joint_limits:
      - [-3.14159, 3.14159]   # base_rotation
      - [-1.5708, 1.5708]     # shoulder
      - [-1.5708, 1.5708]     # elbow
      - [-1.5708, 1.5708]     # wrist_pitch
      - [-3.14159, 3.14159]   # wrist_roll
      - [0.0, 1.0]            # gripper

websocket:
  frame_quality: 70

gesture_mapping:
  hold_duration_ms: 500
```

- [ ] **Step 3: Create empty `__init__.py` files for package structure**

Create empty files at:
- `backend/src/__init__.py`
- `backend/src/processors/__init__.py`
- `backend/src/robot/__init__.py`
- `backend/tests/__init__.py`

- [ ] **Step 4: Install dependencies and verify**

Run: `cd backend && pip install -e ".[dev]"`
Expected: All packages install successfully

- [ ] **Step 5: Commit**

```bash
git add backend/pyproject.toml backend/config.yaml backend/src/ backend/tests/
git commit -m "feat: scaffold backend project with dependencies and config"
```

---

## Task 2: Data Models (Processor + Robot base classes)

**Files:**
- Create: `backend/src/processors/base.py`
- Create: `backend/src/robot/base.py`
- Create: `backend/tests/test_processors_base.py`
- Create: `backend/tests/test_robot_base.py`

- [ ] **Step 1: Write tests for data models**

File: `backend/tests/test_processors_base.py`

```python
import numpy as np
from src.processors.base import Detection, RobotCommand, ProcessorResult


def test_detection_with_bbox():
    d = Detection(label="cup", confidence=0.95, bbox=(10, 20, 50, 60))
    assert d.label == "cup"
    assert d.confidence == 0.95
    assert d.bbox == (10, 20, 50, 60)
    assert d.landmarks is None
    assert d.mask is None


def test_detection_with_landmarks():
    landmarks = [(0.1, 0.2, 0.0), (0.3, 0.4, 0.0)]
    d = Detection(label="open_palm", confidence=0.9, landmarks=landmarks)
    assert d.landmarks == landmarks
    assert d.bbox is None


def test_robot_command_reset():
    cmd = RobotCommand(type="reset")
    assert cmd.type == "reset"
    assert cmd.joint_index is None
    assert cmd.value is None


def test_robot_command_move_joint():
    cmd = RobotCommand(type="move_joint", joint_index=1, value=0.1)
    assert cmd.joint_index == 1
    assert cmd.value == 0.1


def test_processor_result_to_message():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    result = ProcessorResult(
        annotated_frame=frame,
        detections=[Detection(label="fist", confidence=0.88)],
        commands=[RobotCommand(type="close_gripper")],
        metadata={"fps": 30.0},
    )
    msg = result.to_message(jpeg_quality=70)
    assert msg["type"] == "frame"
    assert isinstance(msg["frame"], str)  # base64 string
    assert len(msg["detections"]) == 1
    assert msg["detections"][0]["label"] == "fist"
    assert msg["metadata"]["fps"] == 30.0


def test_processor_result_empty_commands():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    result = ProcessorResult(
        annotated_frame=frame,
        detections=[],
        commands=[],
        metadata={},
    )
    msg = result.to_message()
    assert msg["commands"] == []
```

File: `backend/tests/test_robot_base.py`

```python
from src.robot.base import RobotState, JOINT_NAMES


def test_robot_state():
    state = RobotState(
        joints=[0.1, -0.3, 0.0, 0.2, -0.1, 0.0],
        gripper=0.8,
    )
    assert len(state.joints) == 6
    assert state.gripper == 0.8
    assert state.joint_names == JOINT_NAMES


def test_robot_state_to_dict():
    state = RobotState(joints=[0.0] * 6, gripper=0.5)
    d = state.to_dict()
    assert d["joints"] == [0.0] * 6
    assert d["gripper"] == 0.5
    assert d["joint_names"] == JOINT_NAMES
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd backend && python -m pytest tests/test_processors_base.py tests/test_robot_base.py -v`
Expected: FAIL — modules don't exist yet

- [ ] **Step 3: Implement data models**

File: `backend/src/processors/base.py`

```python
from __future__ import annotations

import base64
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Detection:
    label: str
    confidence: float
    bbox: tuple[int, int, int, int] | None = None
    landmarks: list[tuple[float, float, float]] | None = None
    mask: np.ndarray | None = None

    def to_dict(self) -> dict:
        d: dict = {"label": self.label, "confidence": round(self.confidence, 3)}
        if self.bbox is not None:
            d["bbox"] = list(self.bbox)
        if self.landmarks is not None:
            d["landmarks"] = self.landmarks
        # mask is not serialized (too large) — it's only used backend-side
        return d


@dataclass
class RobotCommand:
    type: str  # "reset" | "move_joint" | "close_gripper" | "open_gripper"
    joint_index: int | None = None
    value: float | None = None

    def to_dict(self) -> dict:
        d: dict = {"type": self.type}
        if self.joint_index is not None:
            d["joint_index"] = self.joint_index
        if self.value is not None:
            d["value"] = self.value
        return d


@dataclass
class ProcessorResult:
    annotated_frame: np.ndarray
    detections: list[Detection] = field(default_factory=list)
    commands: list[RobotCommand] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def to_message(self, jpeg_quality: int = 70) -> dict:
        _, buf = cv2.imencode(".jpg", self.annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        frame_b64 = base64.b64encode(buf).decode("ascii")
        return {
            "type": "frame",
            "frame": frame_b64,
            "detections": [d.to_dict() for d in self.detections],
            "commands": [c.to_dict() for c in self.commands],
            "metadata": self.metadata,
        }


class BaseProcessor(ABC):
    """All CV processors implement this interface."""

    name: str = "base"

    @abstractmethod
    def process(self, frame: np.ndarray) -> ProcessorResult:
        """Takes a raw BGR frame, returns annotated frame + detections."""
        ...

    def cleanup(self) -> None:
        """Release any resources. Called when switching processors."""
        pass
```

File: `backend/src/robot/base.py`

```python
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from src.processors.base import RobotCommand

JOINT_NAMES = [
    "base_rotation",
    "shoulder",
    "elbow",
    "wrist_pitch",
    "wrist_roll",
    "gripper",
]


@dataclass
class RobotState:
    joints: list[float]
    gripper: float
    joint_names: list[str] = field(default_factory=lambda: list(JOINT_NAMES))

    def to_dict(self) -> dict:
        return {
            "joints": self.joints,
            "gripper": self.gripper,
            "joint_names": self.joint_names,
        }


class BaseRobotController(ABC):
    @abstractmethod
    def execute(self, commands: list[RobotCommand]) -> RobotState:
        ...

    @abstractmethod
    def get_state(self) -> RobotState:
        ...

    def cleanup(self) -> None:
        """Release resources."""
        pass
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd backend && python -m pytest tests/test_processors_base.py tests/test_robot_base.py -v`
Expected: All PASS

- [ ] **Step 5: Commit**

```bash
git add backend/src/processors/base.py backend/src/robot/base.py backend/tests/test_processors_base.py backend/tests/test_robot_base.py
git commit -m "feat: add data models — Detection, RobotCommand, ProcessorResult, RobotState"
```

---

## Task 3: Camera Wrapper

**Files:**
- Create: `backend/src/camera.py`
- Create: `backend/tests/test_camera.py`

- [ ] **Step 1: Write tests for camera wrapper**

File: `backend/tests/test_camera.py`

```python
import numpy as np
from unittest.mock import patch, MagicMock
from src.camera import Camera


def test_camera_read_returns_frame():
    """Test that camera.read() returns a numpy frame when capture succeeds."""
    mock_cap = MagicMock()
    mock_cap.read.return_value = (True, np.zeros((480, 640, 3), dtype=np.uint8))
    mock_cap.isOpened.return_value = True

    with patch("src.camera.cv2.VideoCapture", return_value=mock_cap):
        cam = Camera(device=0, width=640, height=480)
        frame = cam.read()
        assert frame is not None
        assert frame.shape == (480, 640, 3)


def test_camera_read_returns_none_on_failure():
    """Test that camera.read() returns None when capture fails."""
    mock_cap = MagicMock()
    mock_cap.read.return_value = (False, None)
    mock_cap.isOpened.return_value = True

    with patch("src.camera.cv2.VideoCapture", return_value=mock_cap):
        cam = Camera(device=0, width=640, height=480)
        frame = cam.read()
        assert frame is None


def test_camera_release():
    """Test that release calls the underlying capture's release."""
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True

    with patch("src.camera.cv2.VideoCapture", return_value=mock_cap):
        cam = Camera(device=0, width=640, height=480)
        cam.release()
        mock_cap.release.assert_called_once()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd backend && python -m pytest tests/test_camera.py -v`
Expected: FAIL — `src.camera` doesn't exist

- [ ] **Step 3: Implement camera wrapper**

File: `backend/src/camera.py`

```python
from __future__ import annotations

import cv2
import numpy as np


class Camera:
    def __init__(self, device: int = 0, width: int = 640, height: int = 480, fps: int = 30):
        self._cap = cv2.VideoCapture(device)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_FPS, fps)

        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open camera device {device}")

    def read(self) -> np.ndarray | None:
        ret, frame = self._cap.read()
        if not ret:
            return None
        return frame

    def release(self) -> None:
        self._cap.release()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd backend && python -m pytest tests/test_camera.py -v`
Expected: All PASS

- [ ] **Step 5: Commit**

```bash
git add backend/src/camera.py backend/tests/test_camera.py
git commit -m "feat: add Camera wrapper around OpenCV VideoCapture"
```

---

## Task 4: Gesture Classifier (MediaPipe Hands)

**Files:**
- Create: `backend/src/processors/gesture.py`
- Create: `backend/tests/test_gesture_classifier.py`

- [ ] **Step 1: Write tests for gesture classification logic**

The gesture classifier takes 21 hand landmarks and returns a gesture label. We test the pure classification logic (no MediaPipe dependency in tests).

File: `backend/tests/test_gesture_classifier.py`

```python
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
    # All fingertips above their PIP joints (lower y = higher on screen)
    lm = _make_landmarks({
        # Thumb: tip.x further from wrist than ip.x (for right hand)
        2: (0.4, 0.6, 0.0),  # thumb_mcp
        3: (0.3, 0.5, 0.0),  # thumb_ip
        4: (0.2, 0.4, 0.0),  # thumb_tip (extended outward)
        # Index: tip above pip
        6: (0.4, 0.5, 0.0),  # index_pip
        8: (0.4, 0.2, 0.0),  # index_tip (above pip)
        # Middle
        10: (0.5, 0.5, 0.0),
        12: (0.5, 0.2, 0.0),
        # Ring
        14: (0.6, 0.5, 0.0),
        16: (0.6, 0.2, 0.0),
        # Pinky
        18: (0.7, 0.5, 0.0),
        20: (0.7, 0.2, 0.0),
    })
    assert classify_gesture(lm) == "open_palm"


def test_fist():
    """All fingers curled = fist."""
    lm = _make_landmarks({
        2: (0.4, 0.4, 0.0),
        3: (0.45, 0.45, 0.0),
        4: (0.5, 0.5, 0.0),  # thumb curled inward
        6: (0.4, 0.4, 0.0),
        8: (0.4, 0.6, 0.0),  # index tip below pip
        10: (0.5, 0.4, 0.0),
        12: (0.5, 0.6, 0.0),
        14: (0.6, 0.4, 0.0),
        16: (0.6, 0.6, 0.0),
        18: (0.7, 0.4, 0.0),
        20: (0.7, 0.6, 0.0),
    })
    assert classify_gesture(lm) == "fist"


def test_thumbs_up():
    """Only thumb extended, other fingers curled, thumb tip above thumb ip."""
    lm = _make_landmarks({
        2: (0.4, 0.5, 0.0),
        3: (0.35, 0.4, 0.0),
        4: (0.3, 0.2, 0.0),  # thumb extended UP (low y)
        6: (0.4, 0.4, 0.0),
        8: (0.4, 0.6, 0.0),  # fingers curled
        10: (0.5, 0.4, 0.0),
        12: (0.5, 0.6, 0.0),
        14: (0.6, 0.4, 0.0),
        16: (0.6, 0.6, 0.0),
        18: (0.7, 0.4, 0.0),
        20: (0.7, 0.6, 0.0),
    })
    assert classify_gesture(lm) == "thumbs_up"


def test_thumbs_down():
    """Only thumb extended downward, other fingers curled."""
    lm = _make_landmarks({
        2: (0.4, 0.5, 0.0),
        3: (0.35, 0.6, 0.0),
        4: (0.3, 0.8, 0.0),  # thumb extended DOWN (high y)
        6: (0.4, 0.4, 0.0),
        8: (0.4, 0.6, 0.0),
        10: (0.5, 0.4, 0.0),
        12: (0.5, 0.6, 0.0),
        14: (0.6, 0.4, 0.0),
        16: (0.6, 0.6, 0.0),
        18: (0.7, 0.4, 0.0),
        20: (0.7, 0.6, 0.0),
    })
    assert classify_gesture(lm) == "thumbs_down"


def test_peace_sign():
    """Index and middle extended, others curled = peace."""
    lm = _make_landmarks({
        2: (0.4, 0.5, 0.0),
        3: (0.45, 0.5, 0.0),
        4: (0.5, 0.55, 0.0),  # thumb curled
        6: (0.4, 0.5, 0.0),
        8: (0.4, 0.2, 0.0),  # index extended
        10: (0.5, 0.5, 0.0),
        12: (0.5, 0.2, 0.0),  # middle extended
        14: (0.6, 0.4, 0.0),
        16: (0.6, 0.6, 0.0),  # ring curled
        18: (0.7, 0.4, 0.0),
        20: (0.7, 0.6, 0.0),  # pinky curled
    })
    assert classify_gesture(lm) == "peace"


def test_point_up():
    """Only index extended = point_up."""
    lm = _make_landmarks({
        2: (0.4, 0.5, 0.0),
        3: (0.45, 0.5, 0.0),
        4: (0.5, 0.55, 0.0),  # thumb curled
        6: (0.4, 0.5, 0.0),
        8: (0.4, 0.2, 0.0),  # index extended UP
        10: (0.5, 0.4, 0.0),
        12: (0.5, 0.6, 0.0),  # middle curled
        14: (0.6, 0.4, 0.0),
        16: (0.6, 0.6, 0.0),
        18: (0.7, 0.4, 0.0),
        20: (0.7, 0.6, 0.0),
    })
    assert classify_gesture(lm) == "point_up"


def test_point_down():
    """Only index extended downward = point_down."""
    lm = _make_landmarks({
        0: (0.5, 0.3, 0.0),  # wrist high (hand flipped)
        2: (0.4, 0.4, 0.0),
        3: (0.45, 0.4, 0.0),
        4: (0.5, 0.35, 0.0),  # thumb curled
        6: (0.4, 0.4, 0.0),  # index_pip
        8: (0.4, 0.8, 0.0),  # index_tip below pip AND below wrist (pointing down)
        10: (0.5, 0.4, 0.0),
        12: (0.5, 0.2, 0.0),  # middle curled (above pip, but hand is flipped so this is curled)
        14: (0.6, 0.4, 0.0),
        16: (0.6, 0.2, 0.0),
        18: (0.7, 0.4, 0.0),
        20: (0.7, 0.2, 0.0),
    })
    assert classify_gesture(lm) == "point_down"


def test_unknown_gesture():
    """Ambiguous landmarks return 'unknown'."""
    # Three fingers extended (no defined gesture)
    lm = _make_landmarks({
        2: (0.4, 0.5, 0.0),
        3: (0.45, 0.5, 0.0),
        4: (0.5, 0.55, 0.0),
        6: (0.4, 0.5, 0.0),
        8: (0.4, 0.2, 0.0),  # index extended
        10: (0.5, 0.5, 0.0),
        12: (0.5, 0.2, 0.0),  # middle extended
        14: (0.6, 0.5, 0.0),
        16: (0.6, 0.2, 0.0),  # ring extended
        18: (0.7, 0.4, 0.0),
        20: (0.7, 0.6, 0.0),  # pinky curled
    })
    assert classify_gesture(lm) == "unknown"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd backend && python -m pytest tests/test_gesture_classifier.py -v`
Expected: FAIL — `src.processors.gesture` doesn't exist

- [ ] **Step 3: Implement gesture classifier + processor**

File: `backend/src/processors/gesture.py`

```python
from __future__ import annotations

import cv2
import mediapipe as mp
import numpy as np

from src.processors.base import BaseProcessor, Detection, ProcessorResult

# MediaPipe hand landmark indices
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

# Finger definitions: (tip_index, pip_index) — tip above pip means extended
FINGERS = [
    (INDEX_TIP, INDEX_PIP),
    (MIDDLE_TIP, MIDDLE_PIP),
    (RING_TIP, RING_PIP),
    (PINKY_TIP, PINKY_PIP),
]


def is_finger_extended(landmarks: list[tuple[float, float, float]], tip: int, pip: int) -> bool:
    """A finger is extended if its tip is above (lower y) its PIP joint."""
    return landmarks[tip][1] < landmarks[pip][1]


def is_thumb_extended(landmarks: list[tuple[float, float, float]]) -> bool:
    """Thumb is extended if tip is further from wrist (x-axis) than IP joint."""
    thumb_tip_x = landmarks[THUMB_TIP][0]
    thumb_ip_x = landmarks[THUMB_IP][0]
    wrist_x = landmarks[WRIST][0]
    # Works for both left and right hands by checking distance from wrist
    return abs(thumb_tip_x - wrist_x) > abs(thumb_ip_x - wrist_x)


def classify_gesture(landmarks: list[tuple[float, float, float]]) -> str:
    """Classify a hand gesture from 21 landmarks."""
    fingers_up = [is_finger_extended(landmarks, tip, pip) for tip, pip in FINGERS]
    thumb_up = is_thumb_extended(landmarks)
    num_fingers = sum(fingers_up)

    # All fingers + thumb extended
    if thumb_up and all(fingers_up):
        return "open_palm"

    # No fingers extended, thumb not extended
    if not thumb_up and num_fingers == 0:
        return "fist"

    # Only thumb extended
    if thumb_up and num_fingers == 0:
        thumb_tip_y = landmarks[THUMB_TIP][1]
        thumb_ip_y = landmarks[THUMB_IP][1]
        if thumb_tip_y < thumb_ip_y:
            return "thumbs_up"
        else:
            return "thumbs_down"

    # Only index extended — check direction
    if not thumb_up and fingers_up == [True, False, False, False]:
        index_tip_y = landmarks[INDEX_TIP][1]
        wrist_y = landmarks[WRIST][1]
        if index_tip_y > wrist_y:
            return "point_down"
        return "point_up"

    # Index + middle extended (peace/victory)
    if not thumb_up and fingers_up == [True, True, False, False]:
        return "peace"

    return "unknown"


class GestureProcessor(BaseProcessor):
    name = "gesture"

    def __init__(self):
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5,
        )
        self._mp_draw = mp.solutions.drawing_utils
        self._mp_hands = mp.solutions.hands

    def process(self, frame: np.ndarray) -> ProcessorResult:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._hands.process(rgb)

        annotated = frame.copy()
        detections: list[Detection] = []

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Draw landmarks on frame
                self._mp_draw.draw_landmarks(
                    annotated, hand_landmarks, self._mp_hands.HAND_CONNECTIONS
                )

                # Extract (x, y, z) tuples
                lm = [(l.x, l.y, l.z) for l in hand_landmarks.landmark]

                gesture = classify_gesture(lm)
                confidence = 0.9 if gesture != "unknown" else 0.0

                detections.append(
                    Detection(label=gesture, confidence=confidence, landmarks=lm)
                )

                # Draw gesture label
                h, w, _ = annotated.shape
                cx = int(hand_landmarks.landmark[WRIST].x * w)
                cy = int(hand_landmarks.landmark[WRIST].y * h) - 20
                cv2.putText(
                    annotated, gesture, (cx, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2
                )

        return ProcessorResult(
            annotated_frame=annotated,
            detections=detections,
            commands=[],  # Commands are added by gesture_mapping, not here
            metadata={},
        )

    def cleanup(self) -> None:
        self._hands.close()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd backend && python -m pytest tests/test_gesture_classifier.py -v`
Expected: All PASS

- [ ] **Step 5: Commit**

```bash
git add backend/src/processors/gesture.py backend/tests/test_gesture_classifier.py
git commit -m "feat: add gesture classifier with MediaPipe hand landmark classification"
```

---

## Task 5: Gesture-to-Robot Command Mapping

**Files:**
- Create: `backend/src/gesture_mapping.py`
- Create: `backend/tests/test_gesture_mapping.py`

- [ ] **Step 1: Write tests for gesture mapping + debounce**

File: `backend/tests/test_gesture_mapping.py`

```python
import time
from src.gesture_mapping import GestureMapper
from src.processors.base import RobotCommand


def test_fist_maps_to_close_gripper():
    mapper = GestureMapper(hold_duration_ms=0)  # No debounce for unit test
    cmds = mapper.map("fist")
    assert len(cmds) == 1
    assert cmds[0].type == "close_gripper"


def test_open_palm_maps_to_reset():
    mapper = GestureMapper(hold_duration_ms=0)
    cmds = mapper.map("open_palm")
    assert len(cmds) == 1
    assert cmds[0].type == "reset"


def test_peace_maps_to_open_gripper():
    mapper = GestureMapper(hold_duration_ms=0)
    cmds = mapper.map("peace")
    assert len(cmds) == 1
    assert cmds[0].type == "open_gripper"


def test_point_up_maps_to_shoulder_raise():
    mapper = GestureMapper(hold_duration_ms=0)
    cmds = mapper.map("point_up")
    assert len(cmds) == 1
    assert cmds[0].type == "move_joint"
    assert cmds[0].joint_index == 1
    assert cmds[0].value == 0.1


def test_thumbs_up_maps_to_elbow_raise():
    mapper = GestureMapper(hold_duration_ms=0)
    cmds = mapper.map("thumbs_up")
    assert cmds[0].joint_index == 2
    assert cmds[0].value == 0.1


def test_unknown_returns_no_commands():
    mapper = GestureMapper(hold_duration_ms=0)
    cmds = mapper.map("unknown")
    assert cmds == []


def test_debounce_blocks_immediate():
    mapper = GestureMapper(hold_duration_ms=200)
    # First call should return empty (hold hasn't elapsed)
    cmds = mapper.map("fist")
    assert cmds == []


def test_debounce_allows_after_hold():
    mapper = GestureMapper(hold_duration_ms=50)
    mapper.map("fist")  # Start hold
    time.sleep(0.06)
    cmds = mapper.map("fist")  # Still holding after 60ms > 50ms threshold
    assert len(cmds) == 1
    assert cmds[0].type == "close_gripper"


def test_debounce_resets_on_gesture_change():
    mapper = GestureMapper(hold_duration_ms=50)
    mapper.map("fist")
    time.sleep(0.06)
    # Switch to different gesture — should reset hold timer
    cmds = mapper.map("open_palm")
    assert cmds == []  # New gesture hasn't been held long enough
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd backend && python -m pytest tests/test_gesture_mapping.py -v`
Expected: FAIL

- [ ] **Step 3: Implement gesture mapping**

File: `backend/src/gesture_mapping.py`

```python
from __future__ import annotations

import time

from src.processors.base import RobotCommand

# Gesture label → RobotCommand factory
GESTURE_MAP: dict[str, callable] = {
    "open_palm": lambda: RobotCommand(type="reset"),
    "fist": lambda: RobotCommand(type="close_gripper"),
    "peace": lambda: RobotCommand(type="open_gripper"),
    "point_up": lambda: RobotCommand(type="move_joint", joint_index=1, value=0.1),
    "point_down": lambda: RobotCommand(type="move_joint", joint_index=1, value=-0.1),
    "thumbs_up": lambda: RobotCommand(type="move_joint", joint_index=2, value=0.1),
    "thumbs_down": lambda: RobotCommand(type="move_joint", joint_index=2, value=-0.1),
}


class GestureMapper:
    def __init__(self, hold_duration_ms: int = 500):
        self._hold_duration = hold_duration_ms / 1000.0
        self._current_gesture: str | None = None
        self._gesture_start: float = 0.0
        self._fired: bool = False

    def map(self, gesture: str) -> list[RobotCommand]:
        if gesture == "unknown" or gesture not in GESTURE_MAP:
            self._current_gesture = None
            self._fired = False
            return []

        now = time.monotonic()

        # Gesture changed — reset timer
        if gesture != self._current_gesture:
            self._current_gesture = gesture
            self._gesture_start = now
            self._fired = False

            # No debounce = fire immediately
            if self._hold_duration <= 0:
                return [GESTURE_MAP[gesture]()]
            return []

        # Same gesture held — check if hold duration elapsed
        if not self._fired and (now - self._gesture_start) >= self._hold_duration:
            self._fired = True
            return [GESTURE_MAP[gesture]()]

        # No debounce mode — fire every frame
        if self._hold_duration <= 0:
            return [GESTURE_MAP[gesture]()]

        return []
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd backend && python -m pytest tests/test_gesture_mapping.py -v`
Expected: All PASS

- [ ] **Step 5: Commit**

```bash
git add backend/src/gesture_mapping.py backend/tests/test_gesture_mapping.py
git commit -m "feat: add gesture-to-robot mapping with debounce logic"
```

---

## Task 6: MuJoCo Robot Controller

**Files:**
- Create: `backend/src/robot/mujoco_controller.py`
- Create: `backend/tests/test_mujoco_controller.py`

- [ ] **Step 1: Write tests for MuJoCo controller**

File: `backend/tests/test_mujoco_controller.py`

```python
import pytest
from pathlib import Path
from src.robot.mujoco_controller import MuJoCoController
from src.robot.base import RobotState
from src.processors.base import RobotCommand


# Check if model file exists to skip tests on machines without it
MODEL_PATH = Path(__file__).parent.parent.parent.parent / "robotics" / "so-arm101-training" / "SO-ARM100" / "Simulation" / "SO101" / "so101_new_calib.urdf"
ASSETS_DIR = MODEL_PATH.parent / "assets"
HAS_MODEL = MODEL_PATH.exists()


@pytest.mark.skipif(not HAS_MODEL, reason="SO-ARM100 MuJoCo model not found")
class TestMuJoCoController:
    def setup_method(self):
        self.robot = MuJoCoController(
            model_path=str(MODEL_PATH),
            assets_dir=str(ASSETS_DIR),
        )

    def teardown_method(self):
        self.robot.cleanup()

    def test_initial_state(self):
        state = self.robot.get_state()
        assert isinstance(state, RobotState)
        assert len(state.joints) == 6
        assert state.gripper == pytest.approx(0.0, abs=0.1)

    def test_reset_command(self):
        # Move a joint first
        self.robot.execute([RobotCommand(type="move_joint", joint_index=1, value=0.3)])
        # Then reset
        state = self.robot.execute([RobotCommand(type="reset")])
        for j in state.joints:
            assert j == pytest.approx(0.0, abs=0.1)

    def test_move_joint(self):
        state = self.robot.execute([
            RobotCommand(type="move_joint", joint_index=1, value=0.2)
        ])
        # Joint should have moved toward 0.2 (may not reach exactly due to physics)
        assert state.joints[1] != 0.0

    def test_close_gripper(self):
        state = self.robot.execute([RobotCommand(type="close_gripper")])
        # Gripper value should have changed
        assert isinstance(state.gripper, float)

    def test_joint_limits_enforced(self):
        """Commanding a joint beyond limits should clamp."""
        state = self.robot.execute([
            RobotCommand(type="move_joint", joint_index=1, value=100.0)
        ])
        # Should be clamped to max limit (~π/2)
        assert state.joints[1] <= 1.6  # ~π/2
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd backend && python -m pytest tests/test_mujoco_controller.py -v`
Expected: FAIL — module doesn't exist

- [ ] **Step 3: Implement MuJoCo controller**

File: `backend/src/robot/mujoco_controller.py`

```python
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from src.processors.base import RobotCommand
from src.robot.base import BaseRobotController, RobotState, JOINT_NAMES

# Default joint limits (radians) from spec
DEFAULT_LIMITS = [
    (-3.14159, 3.14159),   # base_rotation
    (-1.5708, 1.5708),     # shoulder
    (-1.5708, 1.5708),     # elbow
    (-1.5708, 1.5708),     # wrist_pitch
    (-3.14159, 3.14159),   # wrist_roll
    (0.0, 1.0),            # gripper
]


class MuJoCoController(BaseRobotController):
    def __init__(
        self,
        model_path: str,
        assets_dir: str | None = None,
        joint_limits: list[tuple[float, float]] | None = None,
        max_velocity: float = 0.5,
    ):
        path = Path(model_path)
        assets: dict[str, bytes] = {}

        if assets_dir:
            assets_path = Path(assets_dir)
            for stl in assets_path.glob("*.stl"):
                with open(stl, "rb") as f:
                    assets[stl.name] = f.read()

        self._model = mujoco.MjModel.from_xml_path(str(path), assets)
        self._data = mujoco.MjData(self._model)
        self._limits = joint_limits or DEFAULT_LIMITS
        self._max_velocity = max_velocity
        self._target_positions = np.zeros(6)

        # Step a few times to settle
        for _ in range(10):
            mujoco.mj_step(self._model, self._data)

    def execute(self, commands: list[RobotCommand]) -> RobotState:
        for cmd in commands:
            if cmd.type == "reset":
                self._target_positions[:] = 0.0
            elif cmd.type == "move_joint" and cmd.joint_index is not None:
                idx = cmd.joint_index
                delta = cmd.value or 0.0
                new_val = self._target_positions[idx] + delta
                lo, hi = self._limits[idx]
                self._target_positions[idx] = float(np.clip(new_val, lo, hi))
            elif cmd.type == "close_gripper":
                self._target_positions[5] = self._limits[5][0]
            elif cmd.type == "open_gripper":
                self._target_positions[5] = self._limits[5][1]

        # Apply targets as position control
        nctrl = min(self._model.nu, 6)
        self._data.ctrl[:nctrl] = self._target_positions[:nctrl]

        # Step simulation forward
        for _ in range(50):  # ~50ms of sim time at default timestep
            mujoco.mj_step(self._model, self._data)

        return self.get_state()

    def get_state(self) -> RobotState:
        nq = min(self._model.nq, 6)
        joints = self._data.qpos[:nq].tolist()
        # Pad if model has fewer than 6 joints
        while len(joints) < 6:
            joints.append(0.0)
        gripper = joints[5] if len(joints) > 5 else 0.0
        return RobotState(joints=joints, gripper=gripper)

    def cleanup(self) -> None:
        pass  # MuJoCo doesn't need explicit cleanup
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd backend && python -m pytest tests/test_mujoco_controller.py -v`
Expected: All PASS (or skipped if model file not present on this machine)

- [ ] **Step 5: Commit**

```bash
git add backend/src/robot/mujoco_controller.py backend/tests/test_mujoco_controller.py
git commit -m "feat: add MuJoCo robot controller for SO-ARM100 simulation"
```

---

## Task 7: FastAPI Backend with WebSocket Pipeline

**Files:**
- Create: `backend/src/main.py`
- Create: `backend/tests/test_main.py`

- [ ] **Step 1: Write integration test for WebSocket endpoint**

File: `backend/tests/test_main.py`

```python
import json
import pytest
from unittest.mock import patch, MagicMock
import numpy as np
from fastapi.testclient import TestClient


def _make_mock_camera():
    mock = MagicMock()
    mock.read.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
    return mock


@pytest.fixture
def client():
    """Create test client with mocked camera (no real webcam needed)."""
    with patch("src.main.Camera") as MockCamera:
        MockCamera.return_value = _make_mock_camera()
        # Also mock MuJoCo controller to avoid needing model file
        with patch("src.main.MuJoCoController") as MockRobot:
            from src.robot.base import RobotState
            mock_robot = MagicMock()
            mock_robot.get_state.return_value = RobotState(joints=[0.0]*6, gripper=0.0)
            mock_robot.execute.return_value = RobotState(joints=[0.0]*6, gripper=0.0)
            MockRobot.return_value = mock_robot
            from src.main import app
            yield TestClient(app)


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"


def test_processors_list(client):
    resp = client.get("/api/processors")
    assert resp.status_code == 200
    data = resp.json()
    assert "gesture" in data["available"]


def test_websocket_receives_frame(client):
    with client.websocket_connect("/ws") as ws:
        # Pipeline thread needs a moment to produce the first frame
        import time
        time.sleep(0.2)
        data = ws.receive_json(mode="text")
        assert data["type"] == "frame"
        assert "frame" in data
        assert "robot_state" in data


def test_websocket_switch_processor(client):
    with client.websocket_connect("/ws") as ws:
        # Consume initial frame first to drain any queued messages
        import time
        time.sleep(0.2)
        _ = ws.receive_json(mode="text")
        # Now send switch command
        ws.send_json({"type": "switch_processor", "processor": "gesture"})
        # Next frame should have the updated processor
        data = ws.receive_json(mode="text")
        assert data["processor"] == "gesture"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd backend && python -m pytest tests/test_main.py -v`
Expected: FAIL — `src.main` doesn't exist

- [ ] **Step 3: Implement FastAPI app with pipeline**

File: `backend/src/main.py`

```python
from __future__ import annotations

import asyncio
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import yaml
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from src.camera import Camera
from src.gesture_mapping import GestureMapper
from src.processors.base import BaseProcessor, ProcessorResult
from src.processors.gesture import GestureProcessor
from src.robot.base import RobotState
from src.robot.mujoco_controller import MuJoCoController

# --- Config ---

def load_config() -> dict:
    config_path = Path(__file__).parent.parent / "config.yaml"
    if config_path.exists():
        with open(config_path) as f:
            return yaml.safe_load(f)
    return {}

# --- Global State ---

config = load_config()
camera: Camera | None = None
robot: MuJoCoController | None = None
processors: dict[str, BaseProcessor] = {}
active_processor_name: str = "gesture"
gesture_mapper: GestureMapper | None = None
pipeline_running = False
connected_clients: list[WebSocket] = []
result_queue: asyncio.Queue | None = None


def get_active_processor() -> BaseProcessor:
    return processors[active_processor_name]


# --- Pipeline Thread ---

def pipeline_thread(loop: asyncio.AbstractEventLoop):
    global pipeline_running
    fps_counter_start = time.monotonic()
    frame_count = 0

    while pipeline_running:
        frame = camera.read()
        if frame is None:
            time.sleep(0.01)
            continue

        processor = get_active_processor()
        result = processor.process(frame)

        # Apply gesture mapping if gesture processor
        if processor.name == "gesture" and gesture_mapper and result.detections:
            for det in result.detections:
                if det.label != "unknown":
                    cmds = gesture_mapper.map(det.label)
                    result.commands.extend(cmds)

        # Execute robot commands
        robot_state = robot.get_state() if robot else RobotState(joints=[0.0]*6, gripper=0.0)
        if result.commands and robot:
            robot_state = robot.execute(result.commands)

        # Calculate FPS
        frame_count += 1
        elapsed = time.monotonic() - fps_counter_start
        current_fps = 0.0
        if elapsed >= 1.0:
            current_fps = round(frame_count / elapsed, 1)
            frame_count = 0
            fps_counter_start = time.monotonic()

        # Build message — fps at top level to match spec protocol
        msg = result.to_message(jpeg_quality=config.get("websocket", {}).get("frame_quality", 70))
        msg["robot_state"] = robot_state.to_dict()
        msg["processor"] = active_processor_name
        msg["fps"] = current_fps

        # Push to queue (non-blocking, drop if full)
        # Must use call_soon_threadsafe + put_nowait to avoid blocking
        try:
            loop.call_soon_threadsafe(result_queue.put_nowait, msg)
        except asyncio.QueueFull:
            pass

        # Throttle to ~30fps
        time.sleep(1 / 30)


# --- WebSocket Broadcaster ---

async def broadcast_loop():
    while pipeline_running:
        try:
            msg = await asyncio.wait_for(result_queue.get(), timeout=1.0)
        except asyncio.TimeoutError:
            continue

        disconnected = []
        for ws in connected_clients:
            try:
                await ws.send_json(msg)
            except Exception:
                disconnected.append(ws)
        for ws in disconnected:
            connected_clients.remove(ws)


# --- App Lifecycle ---

@asynccontextmanager
async def lifespan(app: FastAPI):
    global camera, robot, processors, gesture_mapper, pipeline_running, result_queue

    cam_cfg = config.get("camera", {})
    camera = Camera(
        device=cam_cfg.get("device", 0),
        width=cam_cfg.get("width", 640),
        height=cam_cfg.get("height", 480),
        fps=cam_cfg.get("fps", 30),
    )

    robot_cfg = config.get("robot", {})
    if robot_cfg.get("controller") == "mujoco" and robot_cfg.get("model_path"):
        model_path = Path(__file__).parent.parent / robot_cfg["model_path"]
        assets_dir = Path(__file__).parent.parent / robot_cfg.get("assets_dir", "")
        robot = MuJoCoController(
            model_path=str(model_path),
            assets_dir=str(assets_dir) if assets_dir.exists() else None,
            max_velocity=robot_cfg.get("safety", {}).get("max_velocity", 0.5),
        )

    processors["gesture"] = GestureProcessor()
    # Future processors registered here:
    # processors["detection"] = DetectionProcessor()
    # processors["segmentation"] = SegmentationProcessor()
    # processors["pose"] = PoseProcessor()

    gm_cfg = config.get("gesture_mapping", {})
    gesture_mapper = GestureMapper(hold_duration_ms=gm_cfg.get("hold_duration_ms", 500))

    result_queue = asyncio.Queue(maxsize=2)
    pipeline_running = True

    loop = asyncio.get_event_loop()
    thread = threading.Thread(target=pipeline_thread, args=(loop,), daemon=True)
    thread.start()

    broadcast_task = asyncio.create_task(broadcast_loop())

    yield

    pipeline_running = False
    thread.join(timeout=2)
    broadcast_task.cancel()
    camera.release()
    for p in processors.values():
        p.cleanup()
    if robot:
        robot.cleanup()


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Routes ---

@app.get("/health")
async def health():
    return {"status": "ok", "processor": active_processor_name}


@app.get("/api/processors")
async def list_processors():
    return {
        "available": list(processors.keys()),
        "active": active_processor_name,
    }


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    global active_processor_name
    await ws.accept()
    connected_clients.append(ws)

    try:
        while True:
            data = await ws.receive_json()

            if data.get("type") == "switch_processor":
                name = data.get("processor", "")
                if name in processors:
                    active_processor_name = name

            elif data.get("type") == "robot_command":
                # Direct robot commands from frontend (e.g., reset button)
                from src.processors.base import RobotCommand
                cmd = data.get("command", "")
                if cmd and robot:
                    robot.execute([RobotCommand(type=cmd)])

            elif data.get("type") == "update_config":
                # Update runtime config (e.g., confidence threshold)
                new_config = data.get("config", {})
                if "confidence_threshold" in new_config:
                    config.setdefault("processor", {})["confidence_threshold"] = new_config["confidence_threshold"]
                if "hold_duration_ms" in new_config and gesture_mapper:
                    gesture_mapper._hold_duration = new_config["hold_duration_ms"] / 1000.0

    except WebSocketDisconnect:
        pass
    finally:
        if ws in connected_clients:
            connected_clients.remove(ws)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd backend && python -m pytest tests/test_main.py -v`
Expected: All PASS

- [ ] **Step 5: Verify the server starts manually**

Run: `cd backend && python -m uvicorn src.main:app --reload --port 8000`
Expected: Server starts, `/health` returns `{"status": "ok"}`

- [ ] **Step 6: Commit**

```bash
git add backend/src/main.py backend/tests/test_main.py
git commit -m "feat: add FastAPI app with WebSocket pipeline, broadcasting, and processor switching"
```

---

## Task 8: Frontend Scaffolding

**Files:**
- Create: `frontend/package.json`
- Create: `frontend/vite.config.ts`
- Create: `frontend/tsconfig.json`
- Create: `frontend/index.html`
- Create: `frontend/src/main.tsx`
- Create: `frontend/src/App.tsx`
- Create: `frontend/src/styles.css`
- Create: `frontend/src/shared/types.ts`

- [ ] **Step 1: Scaffold Vite project**

Run: `cd cv-practice && pnpm create vite frontend --template react-ts`

Then replace the generated files with our customized versions.

- [ ] **Step 2: Install dependencies**

Run: `cd frontend && pnpm add jotai && pnpm add -D tailwindcss @tailwindcss/vite`

- [ ] **Step 3: Configure vite.config.ts with WebSocket proxy**

File: `frontend/vite.config.ts`

```ts
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    proxy: {
      "/ws": {
        target: "ws://localhost:8000",
        ws: true,
      },
      "/api": {
        target: "http://localhost:8000",
      },
      "/health": {
        target: "http://localhost:8000",
      },
    },
  },
});
```

- [ ] **Step 4: Create TypeScript types matching WebSocket protocol**

File: `frontend/src/shared/types.ts`

```ts
export type Detection = {
  label: string;
  confidence: number;
  bbox?: [number, number, number, number];
  landmarks?: [number, number, number][];
};

export type RobotState = {
  joints: number[];
  gripper: number;
  joint_names: string[];
};

export type FrameMessage = {
  type: "frame";
  frame: string; // base64 JPEG
  detections: Detection[];
  commands: { type: string; joint_index?: number; value?: number }[];
  robot_state: RobotState;
  processor: string;
  fps?: number;
  metadata: Record<string, unknown>;
};

export type ClientMessage =
  | { type: "switch_processor"; processor: string }
  | { type: "robot_command"; command: string }
  | { type: "update_config"; config: Record<string, unknown> };

export type GestureLogEntry = {
  timestamp: Date;
  gesture: string;
  confidence: number;
  command?: string;
};

export type ConnectionStatus = "connecting" | "connected" | "disconnected";
```

- [ ] **Step 5: Create styles.css with Tailwind v4**

File: `frontend/src/styles.css`

```css
@import "tailwindcss";
```

- [ ] **Step 6: Create minimal App.tsx with layout skeleton**

File: `frontend/src/App.tsx`

```tsx
export default function App() {
  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100">
      <header className="flex items-center justify-between border-b border-zinc-800 px-6 py-3">
        <h1 className="text-lg font-semibold tracking-tight">CV Practice System</h1>
        <span className="text-sm text-zinc-500">Loading...</span>
      </header>

      <main className="grid grid-cols-[1fr_320px] grid-rows-[1fr_200px] gap-4 p-4 h-[calc(100vh-57px)]">
        {/* Camera Feed */}
        <div className="rounded-lg border border-zinc-800 bg-zinc-900 flex items-center justify-center text-zinc-600">
          Camera Feed
        </div>

        {/* Right Panel */}
        <div className="flex flex-col gap-4">
          {/* Processor Select */}
          <div className="rounded-lg border border-zinc-800 bg-zinc-900 p-4">
            <h2 className="text-sm font-medium text-zinc-400 mb-3">Processor</h2>
            <p className="text-zinc-600 text-sm">Coming soon</p>
          </div>

          {/* Robot State */}
          <div className="rounded-lg border border-zinc-800 bg-zinc-900 p-4 flex-1">
            <h2 className="text-sm font-medium text-zinc-400 mb-3">Robot State</h2>
            <p className="text-zinc-600 text-sm">Coming soon</p>
          </div>
        </div>

        {/* Gesture Log */}
        <div className="col-span-2 rounded-lg border border-zinc-800 bg-zinc-900 p-4">
          <h2 className="text-sm font-medium text-zinc-400 mb-3">Gesture Log</h2>
          <p className="text-zinc-600 text-sm">Coming soon</p>
        </div>
      </main>
    </div>
  );
}
```

- [ ] **Step 7: Update main.tsx**

File: `frontend/src/main.tsx`

```tsx
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import "./styles.css";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>
);
```

- [ ] **Step 8: Verify dev server starts**

Run: `cd frontend && pnpm dev`
Expected: Opens at `http://localhost:5173`, shows dark layout skeleton with 4 areas

- [ ] **Step 9: Commit**

```bash
git add frontend/
git commit -m "feat: scaffold frontend with Vite + React + Tailwind v4 + layout skeleton"
```

---

## Task 9: WebSocket Hook + Jotai State

**Files:**
- Create: `frontend/src/shared/config/websocket.ts`
- Create: `frontend/src/shared/hooks/use-websocket.ts`

- [ ] **Step 1: Create WebSocket config**

File: `frontend/src/shared/config/websocket.ts`

```ts
export const WS_URL =
  import.meta.env.VITE_WS_URL ?? `ws://${window.location.host}/ws`;

export const RECONNECT_DELAY_MS = 2000;
export const MAX_GESTURE_LOG = 100;
```

- [ ] **Step 2: Create Jotai atoms + WebSocket hook**

File: `frontend/src/shared/hooks/use-websocket.ts`

```ts
import { useEffect, useRef, useCallback } from "react";
import { atom, useAtom, useSetAtom } from "jotai";
import type {
  FrameMessage,
  ClientMessage,
  ConnectionStatus,
  GestureLogEntry,
  RobotState,
} from "../types";
import { WS_URL, RECONNECT_DELAY_MS, MAX_GESTURE_LOG } from "../config/websocket";

// --- Atoms ---

export const connectionStatusAtom = atom<ConnectionStatus>("disconnected");
export const frameAtom = atom<string>(""); // base64 JPEG
export const detectionsAtom = atom<FrameMessage["detections"]>([]);
export const robotStateAtom = atom<RobotState>({
  joints: [0, 0, 0, 0, 0, 0],
  gripper: 0,
  joint_names: ["base_rotation", "shoulder", "elbow", "wrist_pitch", "wrist_roll", "gripper"],
});
export const activeProcessorAtom = atom<string>("gesture");
export const fpsAtom = atom<number>(0);
export const gestureLogAtom = atom<GestureLogEntry[]>([]);

// --- Hook ---

export function useWebSocket() {
  const wsRef = useRef<WebSocket | null>(null);
  const [status, setStatus] = useAtom(connectionStatusAtom);
  const setFrame = useSetAtom(frameAtom);
  const setDetections = useSetAtom(detectionsAtom);
  const setRobotState = useSetAtom(robotStateAtom);
  const setActiveProcessor = useSetAtom(activeProcessorAtom);
  const setFps = useSetAtom(fpsAtom);
  const setGestureLog = useSetAtom(gestureLogAtom);

  useEffect(() => {
    let reconnectTimeout: ReturnType<typeof setTimeout>;

    function connect() {
      setStatus("connecting");
      const ws = new WebSocket(WS_URL);
      wsRef.current = ws;

      ws.onopen = () => setStatus("connected");

      ws.onmessage = (event) => {
        const msg: FrameMessage = JSON.parse(event.data);
        if (msg.type !== "frame") return;

        setFrame(msg.frame);
        setDetections(msg.detections);
        setRobotState(msg.robot_state);
        setActiveProcessor(msg.processor);
        if (msg.fps != null) setFps(msg.fps);

        // Append to gesture log if there are detections with commands
        if (msg.detections.length > 0 && msg.commands.length > 0) {
          const entry: GestureLogEntry = {
            timestamp: new Date(),
            gesture: msg.detections[0].label,
            confidence: msg.detections[0].confidence,
            command: msg.commands[0]?.type,
          };
          setGestureLog((prev) => [entry, ...prev].slice(0, MAX_GESTURE_LOG));
        }
      };

      ws.onclose = () => {
        setStatus("disconnected");
        reconnectTimeout = setTimeout(connect, RECONNECT_DELAY_MS);
      };

      ws.onerror = () => ws.close();
    }

    connect();

    return () => {
      clearTimeout(reconnectTimeout);
      wsRef.current?.close();
    };
  }, [setStatus, setFrame, setDetections, setRobotState, setActiveProcessor, setFps, setGestureLog]);

  const send = useCallback((msg: ClientMessage) => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify(msg));
    }
  }, []);

  return { status, send };
}
```

- [ ] **Step 3: Verify it compiles**

Run: `cd frontend && pnpm build`
Expected: Build succeeds with no type errors

- [ ] **Step 4: Commit**

```bash
git add frontend/src/shared/
git commit -m "feat: add WebSocket hook with Jotai atoms for real-time state"
```

---

## Task 10: Video Feed Component

**Files:**
- Create: `frontend/src/features/video-feed/video-feed.tsx`

- [ ] **Step 1: Implement video feed component**

File: `frontend/src/features/video-feed/video-feed.tsx`

```tsx
import { useAtomValue } from "jotai";
import { frameAtom, detectionsAtom } from "../../shared/hooks/use-websocket";

export function VideoFeed() {
  const frame = useAtomValue(frameAtom);
  const detections = useAtomValue(detectionsAtom);

  if (!frame) {
    return (
      <div className="flex h-full items-center justify-center rounded-lg border border-zinc-800 bg-zinc-900">
        <p className="text-zinc-600 text-sm">Waiting for camera feed...</p>
      </div>
    );
  }

  return (
    <div className="relative flex h-full items-center justify-center rounded-lg border border-zinc-800 bg-zinc-900 overflow-hidden">
      <img
        src={`data:image/jpeg;base64,${frame}`}
        alt="Camera feed"
        className="max-h-full max-w-full object-contain"
      />

      {/* Detection overlay info */}
      {detections.length > 0 && (
        <div className="absolute top-3 left-3 flex flex-col gap-1">
          {detections.map((d, i) => (
            <span
              key={i}
              className="rounded bg-zinc-900/80 px-2 py-0.5 text-xs font-mono text-emerald-400"
            >
              {d.label} ({(d.confidence * 100).toFixed(0)}%)
            </span>
          ))}
        </div>
      )}
    </div>
  );
}
```

- [ ] **Step 2: Wire into App.tsx**

Replace the camera feed placeholder in `App.tsx`:

```tsx
import { VideoFeed } from "./features/video-feed/video-feed";
// ... in the grid:
<VideoFeed />
```

- [ ] **Step 3: Commit**

```bash
git add frontend/src/features/video-feed/
git commit -m "feat: add VideoFeed component displaying base64 WebSocket frames"
```

---

## Task 11: Processor Select, Robot State, Gesture Log Components

**Files:**
- Create: `frontend/src/features/processor-select/processor-select.tsx`
- Create: `frontend/src/features/robot-state/robot-state.tsx`
- Create: `frontend/src/features/gesture-log/gesture-log.tsx`
- Modify: `frontend/src/App.tsx`

- [ ] **Step 1: Implement Processor Select**

File: `frontend/src/features/processor-select/processor-select.tsx`

```tsx
import { useAtomValue } from "jotai";
import { activeProcessorAtom } from "../../shared/hooks/use-websocket";

const PROCESSORS = [
  { id: "gesture", label: "Gesture", description: "Hand gesture recognition" },
  { id: "detection", label: "Detect", description: "Object detection (YOLO)" },
  { id: "segmentation", label: "Segment", description: "Image segmentation" },
  { id: "pose", label: "Pose", description: "Body pose estimation" },
];

type Props = {
  onSwitch: (processor: string) => void;
};

export function ProcessorSelect({ onSwitch }: Props) {
  const active = useAtomValue(activeProcessorAtom);

  return (
    <div className="rounded-lg border border-zinc-800 bg-zinc-900 p-4">
      <h2 className="text-sm font-medium text-zinc-400 mb-3">Processor</h2>
      <div className="grid grid-cols-2 gap-2">
        {PROCESSORS.map((p) => (
          <button
            key={p.id}
            onClick={() => onSwitch(p.id)}
            className={`rounded-md px-3 py-2 text-sm font-medium transition-colors ${
              active === p.id
                ? "bg-emerald-600 text-white"
                : "bg-zinc-800 text-zinc-400 hover:bg-zinc-700 hover:text-zinc-200"
            }`}
            title={p.description}
          >
            {p.label}
          </button>
        ))}
      </div>
    </div>
  );
}
```

- [ ] **Step 2: Implement Robot State**

File: `frontend/src/features/robot-state/robot-state.tsx`

```tsx
import { useAtomValue } from "jotai";
import { robotStateAtom } from "../../shared/hooks/use-websocket";

const JOINT_LABELS = ["Base", "Shoulder", "Elbow", "W.Pitch", "W.Roll", "Grip"];

export function RobotStatePanel() {
  const state = useAtomValue(robotStateAtom);

  return (
    <div className="rounded-lg border border-zinc-800 bg-zinc-900 p-4 flex-1">
      <h2 className="text-sm font-medium text-zinc-400 mb-3">Robot State</h2>
      <div className="flex flex-col gap-2">
        {state.joints.map((val, i) => (
          <div key={i} className="flex items-center gap-2">
            <span className="w-16 text-xs font-mono text-zinc-500">{JOINT_LABELS[i]}</span>
            <div className="flex-1 h-1.5 bg-zinc-800 rounded-full overflow-hidden">
              <div
                className="h-full bg-emerald-500 rounded-full transition-all duration-100"
                style={{
                  width: `${((val + Math.PI) / (2 * Math.PI)) * 100}%`,
                }}
              />
            </div>
            <span className="w-12 text-right text-xs font-mono text-zinc-500">
              {val.toFixed(2)}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}
```

- [ ] **Step 3: Implement Gesture Log**

File: `frontend/src/features/gesture-log/gesture-log.tsx`

```tsx
import { useAtomValue } from "jotai";
import { gestureLogAtom, fpsAtom } from "../../shared/hooks/use-websocket";

export function GestureLog() {
  const log = useAtomValue(gestureLogAtom);
  const fps = useAtomValue(fpsAtom);

  return (
    <div className="col-span-2 rounded-lg border border-zinc-800 bg-zinc-900 p-4 flex flex-col">
      <div className="flex items-center justify-between mb-3">
        <h2 className="text-sm font-medium text-zinc-400">Gesture Log</h2>
        <span className="text-xs font-mono text-zinc-600">FPS: {fps || "—"}</span>
      </div>
      <div className="flex-1 overflow-y-auto space-y-1 font-mono text-xs">
        {log.length === 0 ? (
          <p className="text-zinc-600">No gestures detected yet...</p>
        ) : (
          log.map((entry, i) => (
            <div key={i} className="flex items-center gap-3 text-zinc-400">
              <span className="text-zinc-600">
                {entry.timestamp.toLocaleTimeString()}
              </span>
              <span className="text-emerald-400">{entry.gesture}</span>
              {entry.command && (
                <>
                  <span className="text-zinc-600">→</span>
                  <span className="text-amber-400">{entry.command}</span>
                </>
              )}
            </div>
          ))
        )}
      </div>
    </div>
  );
}
```

- [ ] **Step 4: Wire all components into App.tsx**

File: `frontend/src/App.tsx`

```tsx
import { useWebSocket } from "./shared/hooks/use-websocket";
import { connectionStatusAtom } from "./shared/hooks/use-websocket";
import { useAtomValue } from "jotai";
import { VideoFeed } from "./features/video-feed/video-feed";
import { ProcessorSelect } from "./features/processor-select/processor-select";
import { RobotStatePanel } from "./features/robot-state/robot-state";
import { GestureLog } from "./features/gesture-log/gesture-log";

export default function App() {
  const { send } = useWebSocket();
  const status = useAtomValue(connectionStatusAtom);

  const statusColor = {
    connected: "text-emerald-400",
    connecting: "text-amber-400",
    disconnected: "text-red-400",
  }[status];

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100">
      <header className="flex items-center justify-between border-b border-zinc-800 px-6 py-3">
        <h1 className="text-lg font-semibold tracking-tight">CV Practice System</h1>
        <span className={`text-sm font-mono ${statusColor}`}>
          {status === "connected" ? "● Connected" : status === "connecting" ? "◌ Connecting..." : "○ Disconnected"}
        </span>
      </header>

      <main className="grid grid-cols-[1fr_320px] grid-rows-[1fr_200px] gap-4 p-4 h-[calc(100vh-57px)]">
        <VideoFeed />

        <div className="flex flex-col gap-4">
          <ProcessorSelect
            onSwitch={(p) => send({ type: "switch_processor", processor: p })}
          />
          <RobotStatePanel />
        </div>

        <GestureLog />
      </main>
    </div>
  );
}
```

- [ ] **Step 5: Verify build succeeds**

Run: `cd frontend && pnpm build`
Expected: Build succeeds with no errors

- [ ] **Step 6: Commit**

```bash
git add frontend/src/
git commit -m "feat: add dashboard components — processor select, robot state, gesture log"
```

---

## Task 12: End-to-End Integration Test

**Files:** No new files — this is a manual verification step.

- [ ] **Step 1: Start the backend**

Run: `cd backend && python -m uvicorn src.main:app --reload --port 8000`

- [ ] **Step 2: Start the frontend**

Run: `cd frontend && pnpm dev`

- [ ] **Step 3: Verify the full pipeline**

Open `http://localhost:5173` in a browser. Verify:
1. Status shows "Connected" (green)
2. Camera feed appears with MediaPipe hand landmark overlays
3. Showing your hand triggers gesture detection labels on the feed
4. Making a fist shows "fist" in the gesture log with "close_gripper" command
5. Robot state sliders respond to gesture commands
6. Switching processor buttons sends the correct WebSocket message

- [ ] **Step 4: Commit any fixes**

```bash
git add -A
git commit -m "fix: integration adjustments from end-to-end testing"
```

---

## Future Tasks (not in this plan — separate specs when ready)

These are listed for context but will each need their own design + plan cycle:

- **Task F1: Object Detection Processor** — Add `processors/detection.py` with YOLOv8
- **Task F2: Segmentation Processor** — Add `processors/segmentation.py` with MediaPipe
- **Task F3: Body Pose Processor** — Add `processors/pose.py` with skeleton overlay
- **Task F4: Arm Mirroring** — Pose → joint angle mapping → robot commands (needs IK design)
- **Task F5: ROS2 Controller** — Implement `robot/ros2.py` for real hardware
- **Task F6: Emergency Stop Gesture** — Requires `max_num_hands=2` in MediaPipe config; detect both palms open simultaneously → freeze all joints. Currently deferred because single-hand detection is simpler for learning. The frontend already supports `robot_command: "reset"` as an immediate stop alternative.
