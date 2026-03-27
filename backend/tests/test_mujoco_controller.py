import pytest
from pathlib import Path
from src.robot.mujoco_controller import MuJoCoController
from src.robot.base import RobotState
from src.processors.base import RobotCommand


# Prefer the native MJCF (.xml) file; fall back to URDF for machines that
# happen to have only that version.
_SO101_DIR = (
    Path(__file__).parent.parent.parent.parent
    / "robotics"
    / "so-arm101-training"
    / "SO-ARM100"
    / "Simulation"
    / "SO101"
)
MODEL_PATH = _SO101_DIR / "so101_new_calib.xml"
# Fall back to URDF if the MJCF file is absent
if not MODEL_PATH.exists():
    MODEL_PATH = _SO101_DIR / "so101_new_calib.urdf"
ASSETS_DIR = _SO101_DIR / "assets"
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
        self.robot.execute([RobotCommand(type="move_joint", joint_index=1, value=0.3)])
        state = self.robot.execute([RobotCommand(type="reset")])
        for j in state.joints:
            assert j == pytest.approx(0.0, abs=0.1)

    def test_move_joint(self):
        state = self.robot.execute([
            RobotCommand(type="move_joint", joint_index=1, value=0.2)
        ])
        assert state.joints[1] != 0.0

    def test_close_gripper(self):
        state = self.robot.execute([RobotCommand(type="close_gripper")])
        assert isinstance(state.gripper, float)

    def test_joint_limits_enforced(self):
        """Commanding a joint beyond limits should clamp."""
        state = self.robot.execute([
            RobotCommand(type="move_joint", joint_index=1, value=100.0)
        ])
        assert state.joints[1] <= 1.6
