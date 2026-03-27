from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from src.processors.base import RobotCommand
from src.robot.base import BaseRobotController, RobotState, JOINT_NAMES

DEFAULT_LIMITS = [
    (-3.14159, 3.14159),   # base_rotation / shoulder_pan
    (-1.5708, 1.5708),     # shoulder / shoulder_lift
    (-1.5708, 1.5708),     # elbow / elbow_flex
    (-1.5708, 1.5708),     # wrist_pitch / wrist_flex
    (-3.14159, 3.14159),   # wrist_roll
    (0.0, 1.0),            # gripper
]


class MuJoCoController(BaseRobotController):
    """MuJoCo-based robot controller for the SO-ARM100/SO-101 robot.

    Supports both native MJCF (.xml) files and URDF files.  When a URDF is
    supplied together with an *assets_dir*, the STL mesh bytes are injected so
    that MuJoCo can resolve the relative ``assets/`` paths inside the URDF.
    When a native MJCF file is given, the *assets_dir* argument is ignored
    because the compiler ``meshdir`` attribute already points at the right
    location.
    """

    def __init__(
        self,
        model_path: str,
        assets_dir: str | None = None,
        joint_limits: list[tuple[float, float]] | None = None,
        max_velocity: float = 0.5,
    ):
        path = Path(model_path)

        if path.suffix.lower() in (".xml",):
            # Native MJCF: from_xml_path resolves meshdir relative to the
            # file's own directory, so no extra asset injection is needed.
            self._model = mujoco.MjModel.from_xml_path(str(path))
        else:
            # URDF: mesh paths inside are relative (e.g. "assets/foo.stl").
            # We must either change cwd or inject the bytes manually.
            assets: dict[str, bytes] = {}
            if assets_dir:
                assets_path = Path(assets_dir)
                for stl in assets_path.glob("*.stl"):
                    with open(stl, "rb") as f:
                        assets[stl.name] = f.read()
            self._model = mujoco.MjModel.from_xml_path(str(path), assets)

        self._data = mujoco.MjData(self._model)

        # Use model's own joint limits when available, otherwise fall back to
        # the hard-coded defaults.
        if joint_limits is not None:
            self._limits = joint_limits
        else:
            self._limits = self._extract_model_limits()

        self._max_velocity = max_velocity
        self._target_positions = np.zeros(6)

        # Settle the simulation from the zero-position initial state.
        for _ in range(10):
            mujoco.mj_step(self._model, self._data)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def execute(self, commands: list[RobotCommand]) -> RobotState:
        needs_physics_reset = False
        for cmd in commands:
            if cmd.type == "reset":
                self._target_positions[:] = 0.0
                needs_physics_reset = True
            elif cmd.type == "move_joint" and cmd.joint_index is not None:
                idx = cmd.joint_index
                delta = cmd.value or 0.0
                new_val = self._target_positions[idx] + delta
                lo, hi = self._limits[idx]
                self._target_positions[idx] = float(np.clip(new_val, lo, hi))
            elif cmd.type == "close_gripper":
                # Close = minimum gripper value
                self._target_positions[5] = self._limits[5][0]
            elif cmd.type == "open_gripper":
                # Open = maximum gripper value
                self._target_positions[5] = self._limits[5][1]

        nctrl = min(self._model.nu, 6)
        self._data.ctrl[:nctrl] = self._target_positions[:nctrl]

        if needs_physics_reset:
            # Hard-reset joint positions and velocities so the robot
            # returns to zero immediately rather than having to settle
            # over many simulation steps.
            self._data.qpos[:] = 0.0
            self._data.qvel[:] = 0.0
            mujoco.mj_forward(self._model, self._data)

        for _ in range(50):
            mujoco.mj_step(self._model, self._data)

        return self.get_state()

    def get_state(self) -> RobotState:
        nq = min(self._model.nq, 6)
        joints = self._data.qpos[:nq].tolist()
        while len(joints) < 6:
            joints.append(0.0)
        gripper = joints[5] if len(joints) > 5 else 0.0
        return RobotState(joints=joints, gripper=gripper)

    def cleanup(self) -> None:
        """Release MuJoCo resources (model/data are GC-managed, so a no-op)."""
        pass

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _extract_model_limits(self) -> list[tuple[float, float]]:
        """Return per-joint (lo, hi) limits from the MuJoCo model.

        Falls back to DEFAULT_LIMITS for any joint that has no limit range.
        """
        limits: list[tuple[float, float]] = []
        n = min(self._model.njnt, 6)
        for i in range(n):
            if self._model.jnt_limited[i]:
                lo = float(self._model.jnt_range[i][0])
                hi = float(self._model.jnt_range[i][1])
                limits.append((lo, hi))
            else:
                limits.append(DEFAULT_LIMITS[i])
        # Pad to 6 entries if the model has fewer than 6 joints.
        while len(limits) < 6:
            limits.append(DEFAULT_LIMITS[len(limits)])
        return limits
