from __future__ import annotations

import time

from src.processors.base import RobotCommand

GESTURE_MAP: dict[str, callable] = {
    "open_palm": lambda: RobotCommand(type="reset"),
    "fist": lambda: RobotCommand(type="close_gripper"),
    "peace": lambda: RobotCommand(type="open_gripper"),
    "point_up": lambda: RobotCommand(type="move_joint", joint_index=1, value=0.1),
    "point_down": lambda: RobotCommand(type="move_joint", joint_index=1, value=-0.1),
    "thumbs_up": lambda: RobotCommand(type="move_joint", joint_index=2, value=0.1),
    "thumbs_down": lambda: RobotCommand(type="move_joint", joint_index=2, value=-0.1),
}


class GestureMapper:
    def __init__(self, hold_duration_ms: int = 500):
        self._hold_duration = hold_duration_ms / 1000.0
        self._current_gesture: str | None = None
        self._gesture_start: float = 0.0
        self._fired: bool = False

    def map(self, gesture: str) -> list[RobotCommand]:
        if gesture == "unknown" or gesture not in GESTURE_MAP:
            self._current_gesture = None
            self._fired = False
            return []

        now = time.monotonic()

        # Gesture changed — reset timer
        if gesture != self._current_gesture:
            self._current_gesture = gesture
            self._gesture_start = now
            self._fired = False

            # No debounce = fire immediately
            if self._hold_duration <= 0:
                return [GESTURE_MAP[gesture]()]
            return []

        # Same gesture held — check if hold duration elapsed
        if not self._fired and (now - self._gesture_start) >= self._hold_duration:
            self._fired = True
            return [GESTURE_MAP[gesture]()]

        # No debounce mode — fire every frame
        if self._hold_duration <= 0:
            return [GESTURE_MAP[gesture]()]

        return []
