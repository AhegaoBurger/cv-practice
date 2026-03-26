# CV Practice System - Design Spec

> A computer vision practice platform with a swappable processor pipeline, real-time React dashboard, and SO-ARM100 robot arm control via gesture recognition — progressing toward full arm mirroring.

## Overview

**Goal:** Build a modular CV practice system that:
1. Captures webcam frames and runs interchangeable CV processors on them
2. Displays annotated video, detections, and robot state in a real-time web dashboard
3. Maps detected gestures to robot arm commands in MuJoCo simulation
4. Provides a progressive learning path from simple gesture recognition to full body-pose arm mirroring
5. Architects for future migration to real hardware and ROS2

**Target machine:** Ubuntu laptop with built-in webcam, ROS2 installed, SO-ARM100 physical arm available.

## Architecture

Monolithic Python backend — single process runs the full pipeline:

```
[Laptop Camera] → [Python Backend (FastAPI + WebSocket)]
                      ├── Camera capture (OpenCV)
                      ├── Active CV Processor (swappable)
                      │     ├── Gesture Recognition (MediaPipe Hands)
                      │     ├── Object Detection (YOLO)
                      │     ├── Segmentation (MediaPipe/SAM)
                      │     └── Body Pose Estimation (MediaPipe Pose)
                      ├── Gesture → Robot Command Mapping
                      ├── Robot Controller (MuJoCo sim)
                      └── WebSocket → [React Dashboard]
```

### Why monolithic

- Simplest to build, debug, and learn from — one process, traceable data flow
- CV processors are swappable plugins (strategy pattern), so each one is a self-contained learning exercise
- Clean abstractions (BaseProcessor, BaseRobotController) make future extraction into ROS2 nodes straightforward
- Threading handles the case where CV processing is slower than the capture rate

## Project Structure

```
cv-practice/
├── backend/
│   ├── pyproject.toml
│   ├── config.yaml
│   ├── src/
│   │   ├── main.py                 # FastAPI app, WebSocket server, pipeline loop
│   │   ├── camera.py               # OpenCV VideoCapture wrapper
│   │   ├── processors/
│   │   │   ├── base.py             # BaseProcessor ABC + ProcessorResult
│   │   │   ├── gesture.py          # MediaPipe hand gesture recognition
│   │   │   ├── pose.py             # MediaPipe body pose estimation
│   │   │   ├── segmentation.py     # Image segmentation
│   │   │   └── detection.py        # Object detection (YOLO)
│   │   ├── robot/
│   │   │   ├── base.py             # BaseRobotController ABC + RobotState/RobotCommand
│   │   │   ├── mujoco.py           # MuJoCo sim controller
│   │   │   └── ros2.py             # Future: ROS2 controller (same interface)
│   │   └── gesture_mapping.py      # Gesture → RobotCommand mapping table
│   └── tests/
│
├── frontend/
│   ├── package.json
│   ├── vite.config.ts
│   ├── tsconfig.json
│   ├── src/
│   │   ├── main.tsx
│   │   ├── App.tsx
│   │   ├── components/
│   │   │   └── ui/                 # shadcn/radix primitives
│   │   ├── features/
│   │   │   ├── video-feed/         # Camera stream display + annotation overlay
│   │   │   ├── processor-select/   # Switch between CV modes
│   │   │   ├── robot-state/        # Joint angle sliders visualization
│   │   │   └── gesture-log/        # Detection history + commands sent
│   │   ├── shared/
│   │   │   ├── hooks/              # useWebSocket, useRobotState
│   │   │   ├── utils/
│   │   │   └── config/
│   │   └── styles.css
│   └── index.html
│
└── docs/
    └── specs/
        └── 2026-03-26-cv-practice-system-design.md
```

### Backend stack

- Python 3.11+
- FastAPI + uvicorn (HTTP + WebSocket server)
- OpenCV (camera capture, frame manipulation)
- MediaPipe (hand landmarks, body pose, segmentation)
- ultralytics (YOLO object detection)
- MuJoCo + mujoco-python (robot simulation)
- PyYAML (config)

### Frontend stack

- Vite
- React 19
- Tailwind CSS v4
- Radix UI / shadcn primitives
- Jotai (state management)
- pnpm

## Backend Design

### Concurrency Model

Camera capture and CV processing are blocking CPU-bound operations. Running them directly in an async loop would freeze the FastAPI event loop and block WebSocket communication.

**Solution:** The pipeline runs in a dedicated background thread. It pushes results into an `asyncio.Queue`, which the WebSocket handler consumes asynchronously.

```python
import asyncio
from concurrent.futures import ThreadPoolExecutor

result_queue: asyncio.Queue[ProcessorResult] = asyncio.Queue(maxsize=2)

def pipeline_thread(loop: asyncio.AbstractEventLoop):
    """Runs in a background thread — all blocking calls happen here."""
    while running:
        frame = camera.read()
        result = active_processor.process(frame)
        if result.commands:
            robot.execute(result.commands)
        asyncio.run_coroutine_threadsafe(result_queue.put(result), loop)

async def websocket_sender(websocket: WebSocket):
    """Async — consumes results and sends to frontend."""
    while True:
        result = await result_queue.get()
        await websocket.send_json(result.to_message())
```

The `maxsize=2` on the queue means if the frontend can't keep up, old frames are dropped rather than buffering unboundedly.

### BaseProcessor Interface

Every CV module implements this:

```python
class BaseProcessor(ABC):
    @abstractmethod
    def process(self, frame: np.ndarray) -> ProcessorResult:
        """Takes a raw frame, returns annotated frame + detections."""
        ...

@dataclass
class Detection:
    label: str                       # e.g. "open_palm", "person", "cup"
    confidence: float                # 0.0 - 1.0
    bbox: tuple[int,int,int,int] | None  # (x, y, w, h) — None for pose landmarks
    landmarks: list[tuple[float,float,float]] | None  # (x, y, z) per point — None for bbox-only
    mask: np.ndarray | None          # Segmentation mask — None for non-segmentation

@dataclass
class RobotCommand:
    type: str                        # "reset" | "move_joint" | "close_gripper" | "open_gripper"
    joint_index: int | None = None   # Which joint (0-5), only for move_joint
    value: float | None = None       # Delta or target, only for move_joint

@dataclass
class ProcessorResult:
    annotated_frame: np.ndarray     # Frame with visual overlays
    detections: list[Detection]      # What was found
    commands: list[RobotCommand]    # Robot commands (empty list for non-robot processors)
    metadata: dict                   # FPS, confidence scores, etc.
```

Note: Processors that don't drive the robot (object detection, segmentation) return `commands=[]`.

### BaseRobotController Interface

```python
@dataclass
class RobotState:
    joints: list[float]              # 6 joint angles in radians
    gripper: float                   # 0.0 (closed) to 1.0 (open)
    joint_names: list[str]           # ["base_rotation", "shoulder", "elbow", "wrist_pitch", "wrist_roll", "gripper"]

class BaseRobotController(ABC):
    @abstractmethod
    def execute(self, commands: list[RobotCommand]) -> RobotState:
        """Execute commands, return current joint state."""
        ...

    @abstractmethod
    def get_state(self) -> RobotState:
        """Current joint angles + gripper state."""
        ...
```

The MuJoCo controller wraps the existing SO-ARM100 simulation. Later, `Ros2Controller` and `SerialController` implement the same interface.

### WebSocket Protocol

Single bidirectional connection:

**Frame encoding:** JPEG at quality 70 (balances size vs. clarity). At 640x480 this produces ~20-30KB per frame. Base64 adds ~33% overhead. If performance becomes an issue, switch to binary WebSocket frames to eliminate the base64 cost.

**Backend → Frontend:**
```json
{
    "type": "frame",
    "frame": "<base64 JPEG>",
    "detections": [
        { "label": "open_palm", "confidence": 0.94, "bbox": [x, y, w, h] }
    ],
    "robot_state": {
        "joints": [0.1, -0.3, 0.0, 0.2, -0.1, 0.0],
        "gripper": 0.8
    },
    "processor": "gesture",
    "fps": 28.5,
    "metadata": {}
}
```

**Frontend → Backend:**
```json
{ "type": "switch_processor", "processor": "segmentation" }
{ "type": "robot_command", "command": "reset" }
{ "type": "update_config", "config": { "confidence_threshold": 0.7 } }
```

## CV Processors

Ordered from simplest to most complex — a progressive learning path:

### 1. Gesture Recognition (first milestone)

- MediaPipe Hands detects 21 hand landmarks per hand
- Classification via landmark geometry (no additional ML needed):
  - `is_finger_extended(landmarks, finger_index) -> bool`
  - Compose checks: fist = no fingers extended, open palm = all extended, etc.
- Maps gestures to robot commands (see Gesture Mapping section)

### 2. Object Detection

- Pretrained YOLOv8 model via ultralytics package
- Draws bounding boxes with labels and confidence scores
- No robot interaction — pure CV practice
- Stretch: combine with gestures ("pick up the [detected object]")

### 3. Segmentation

- MediaPipe Selfie Segmentation or SAM (Segment Anything)
- Visualize segmentation masks overlaid on camera feed
- Learn how models separate foreground from background

### 4. Body Pose Estimation (path to arm mirroring)

- MediaPipe Pose: 33 body landmarks including shoulders, elbows, wrists
- Milestone 1: skeleton overlay visualization
- Milestone 2: extract arm joint angles from landmarks
- Milestone 3: map angles to SO-ARM100 joints and drive the sim
- Note: This involves non-trivial joint mapping — the human arm has different degrees of freedom than the SO-ARM100's 6 joints. A simple angle-based mapping gets us 80% there; full inverse kinematics would be a separate design if needed.

## SO-ARM100 Joint Map

The SO-ARM100 has 6 actuated joints (Feetech STS3215 servos):

```
Index  Name             Description                  Range (approx)
─────────────────────────────────────────────────────────────────
  0    base_rotation    Rotates the entire arm       -π to π
  1    shoulder         Raises/lowers upper arm      -π/2 to π/2
  2    elbow            Raises/lowers forearm        -π/2 to π/2
  3    wrist_pitch      Tilts the wrist up/down      -π/2 to π/2
  4    wrist_roll       Rotates the wrist            -π to π
  5    gripper          Opens/closes the gripper     0.0 to 1.0
```

### MuJoCo Model Source

The MJCF model (`so_arm100.xml`) is sourced from the SO-ARM100 repo's `Simulation/` directory, already present at `robotics/so-arm101-training/SO-ARM100/Simulation/`. We copy it into the project or reference it via config path. If missing, it can be generated from the STEP/STL files using MuJoCo's mesh import.

## Gesture-to-Robot Mapping

```
Gesture              → Command               → Effect
──────────────────────────────────────────────────────
Open Palm (✋)       → reset                 → Home position
Fist (✊)            → close_gripper         → Gripper closes (joint 5)
Peace Sign (✌️)      → open_gripper          → Gripper opens (joint 5)
Point Up (☝️)        → move_joint(1, +0.1)   → Shoulder raises
Point Down           → move_joint(1, -0.1)   → Shoulder lowers
Thumbs Up (👍)       → move_joint(2, +0.1)   → Elbow raises
Thumbs Down (👎)     → move_joint(2, -0.1)   → Elbow lowers
```

**Debouncing:** Gesture must be held for ~500ms before triggering. Prevents false triggers during hand transitions.

**Configurable:** Mapping table, hold duration, and confidence threshold are adjustable (hardcoded initially, frontend-configurable later).

## Frontend Design

Single-page dashboard, dark mode, four main areas:

```
┌─────────────────────────────────────────────────────┐
│  CV Practice System                    [Connected●] │
├────────────────────────────┬────────────────────────┤
│                            │  Processor Select      │
│                            │  ┌──────┐ ┌──────┐    │
│   Camera Feed              │  │Gesture│ │Detect│    │
│   (annotated frames)       │  └──────┘ └──────┘    │
│                            │  ┌──────┐ ┌──────┐    │
│   640x480                  │  │Segment│ │ Pose │    │
│                            │  └──────┘ └──────┘    │
│                            ├────────────────────────┤
│                            │  Robot State           │
│                            │                        │
│                            │  J1 ━━━━━━━●━━ 0.32   │
│                            │  J2 ━━━●━━━━━━ -0.15  │
│                            │  J3 ━━━━━━━━●━ 0.41   │
│                            │  J4 ━━━━●━━━━━ 0.08   │
│                            │  J5 ━━━━━━●━━━ 0.22   │
│                            │  Grip ━━━━━━━● Open   │
├────────────────────────────┴────────────────────────┤
│  Gesture Log                              FPS: 28  │
│  14:23:01  ✋ Open Palm  → Reset Arm               │
│  14:23:03  👆 Point Up   → Raise J2                │
│  14:23:05  ✊ Fist       → Close Gripper            │
│  14:23:08  ✋ Open Palm  → Reset Arm               │
└─────────────────────────────────────────────────────┘
```

### Features

- **Camera Feed**: Renders base64 JPEG frames from WebSocket. Annotations are pre-drawn by the backend.
- **Processor Select**: Buttons to switch CV mode via WebSocket. Active processor highlighted.
- **Robot State**: Live read-only sliders showing 6 joint angles + gripper state.
- **Gesture Log**: Scrolling history of detections and triggered commands.
- **Status bar**: Connection state, FPS, active processor.

### State management (Jotai)

- `websocketAtom` — connection status + send function
- `robotStateAtom` — latest joint angles + gripper
- `gestureLogAtom` — detection history (capped at ~100 entries)
- `activeProcessorAtom` — which CV mode is running
- `fpsAtom` — current pipeline FPS

## Hardware Migration Path

The only change when moving to real hardware is which controller class is instantiated:

```python
# MuJoCo sim (now)
robot = MuJoCoController(model_path="so_arm100.xml")

# Direct serial (future)
robot = SerialController(port="/dev/ttyUSB0", baud=1000000)

# ROS2 (future)
robot = Ros2Controller(topic="/so_arm100/joint_commands")
```

All implement `BaseRobotController`. Selection is config-driven:

```yaml
# config.yaml
robot:
  controller: mujoco
  model_path: so_arm100.xml
  port: /dev/ttyUSB0
  topic: /so_arm100/commands
  safety:
    max_velocity: 0.5
    emergency_gesture: both_palms_open
```

### Safety layer (active in sim, critical for hardware)

- Joint angle limits enforced before any command
- Maximum velocity cap
- Emergency stop: both palms open = freeze all joints

## Build Order

1. Backend skeleton: FastAPI + WebSocket + camera capture (no CV yet, just streams raw frames)
2. Frontend skeleton: Vite project, WebSocket hook, display raw camera feed
3. Gesture processor: MediaPipe hands + gesture classification
4. MuJoCo setup: install mujoco, locate/copy SO-ARM100 model from `robotics/so-arm101-training/SO-ARM100/Simulation/`, verify it loads
5. Gesture-to-robot mapping + MuJoCo controller
6. Dashboard features: processor switcher, robot state viz, gesture log
7. Object detection processor
8. Segmentation processor
9. Body pose processor (skeleton overlay)
10. Arm mirroring (pose → joint angle mapping → robot commands)
