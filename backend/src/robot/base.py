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
