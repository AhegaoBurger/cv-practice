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
                from src.processors.base import RobotCommand
                cmd = data.get("command", "")
                if cmd and robot:
                    robot.execute([RobotCommand(type=cmd)])

            elif data.get("type") == "update_config":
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
