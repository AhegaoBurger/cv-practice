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
