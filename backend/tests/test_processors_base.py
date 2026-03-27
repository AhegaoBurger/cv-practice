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
