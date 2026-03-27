from __future__ import annotations

import cv2
import numpy as np


class Camera:
    def __init__(self, device: int = 0, width: int = 640, height: int = 480, fps: int = 30):
        self._cap = cv2.VideoCapture(device)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_FPS, fps)

        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open camera device {device}")

    def read(self) -> np.ndarray | None:
        ret, frame = self._cap.read()
        if not ret:
            return None
        return frame

    def release(self) -> None:
        self._cap.release()
