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
