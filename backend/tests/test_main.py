import json
import pytest
from unittest.mock import patch, MagicMock
import numpy as np
from fastapi.testclient import TestClient


def _make_mock_camera():
    mock = MagicMock()
    mock.read.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
    return mock


def _make_mock_gesture_processor():
    from src.processors.base import ProcessorResult
    mock = MagicMock()
    mock.name = "gesture"
    mock.process.return_value = ProcessorResult(
        annotated_frame=np.zeros((480, 640, 3), dtype=np.uint8),
        detections=[],
        commands=[],
        metadata={},
    )
    return mock


@pytest.fixture
def client():
    """Create test client with mocked camera (no real webcam needed)."""
    with patch("src.main.Camera") as MockCamera:
        MockCamera.return_value = _make_mock_camera()
        with patch("src.main.MuJoCoController") as MockRobot:
            from src.robot.base import RobotState
            mock_robot = MagicMock()
            mock_robot.get_state.return_value = RobotState(joints=[0.0]*6, gripper=0.0)
            mock_robot.execute.return_value = RobotState(joints=[0.0]*6, gripper=0.0)
            MockRobot.return_value = mock_robot
            with patch("src.main.GestureProcessor") as MockGestureProcessor:
                MockGestureProcessor.return_value = _make_mock_gesture_processor()
                from src.main import app
                with TestClient(app) as test_client:
                    yield test_client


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
        import time
        time.sleep(0.2)
        data = ws.receive_json(mode="text")
        assert data["type"] == "frame"
        assert "frame" in data
        assert "robot_state" in data


def test_websocket_switch_processor(client):
    with client.websocket_connect("/ws") as ws:
        import time
        time.sleep(0.2)
        _ = ws.receive_json(mode="text")
        ws.send_json({"type": "switch_processor", "processor": "gesture"})
        data = ws.receive_json(mode="text")
        assert data["processor"] == "gesture"
