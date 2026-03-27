import time
from src.gesture_mapping import GestureMapper
from src.processors.base import RobotCommand


def test_fist_maps_to_close_gripper():
    mapper = GestureMapper(hold_duration_ms=0)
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
    cmds = mapper.map("fist")
    assert cmds == []


def test_debounce_allows_after_hold():
    mapper = GestureMapper(hold_duration_ms=50)
    mapper.map("fist")
    time.sleep(0.06)
    cmds = mapper.map("fist")
    assert len(cmds) == 1
    assert cmds[0].type == "close_gripper"


def test_debounce_resets_on_gesture_change():
    mapper = GestureMapper(hold_duration_ms=50)
    mapper.map("fist")
    time.sleep(0.06)
    cmds = mapper.map("open_palm")
    assert cmds == []
