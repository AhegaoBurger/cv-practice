from __future__ import annotations

import cv2
import mediapipe as mp
import numpy as np

from src.processors.base import BaseProcessor, Detection, ProcessorResult

# MediaPipe hand landmark indices
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

# Finger definitions: (tip_index, pip_index) — tip above pip means extended
FINGERS = [
    (INDEX_TIP, INDEX_PIP),
    (MIDDLE_TIP, MIDDLE_PIP),
    (RING_TIP, RING_PIP),
    (PINKY_TIP, PINKY_PIP),
]


def is_finger_extended(landmarks: list[tuple[float, float, float]], tip: int, pip: int) -> bool:
    """A finger is extended if its tip is above (lower y) its PIP joint."""
    return landmarks[tip][1] < landmarks[pip][1]


def is_thumb_extended(landmarks: list[tuple[float, float, float]]) -> bool:
    """Thumb is extended if tip is further from wrist (x-axis) than IP joint."""
    thumb_tip_x = landmarks[THUMB_TIP][0]
    thumb_ip_x = landmarks[THUMB_IP][0]
    wrist_x = landmarks[WRIST][0]
    return abs(thumb_tip_x - wrist_x) > abs(thumb_ip_x - wrist_x)


def classify_gesture(landmarks: list[tuple[float, float, float]]) -> str:
    """Classify a hand gesture from 21 landmarks."""
    fingers_up = [is_finger_extended(landmarks, tip, pip) for tip, pip in FINGERS]
    thumb_up = is_thumb_extended(landmarks)
    num_fingers = sum(fingers_up)

    # All fingers + thumb extended
    if thumb_up and all(fingers_up):
        return "open_palm"

    # No fingers extended, thumb not extended
    if not thumb_up and num_fingers == 0:
        return "fist"

    # Only thumb extended
    if thumb_up and num_fingers == 0:
        thumb_tip_y = landmarks[THUMB_TIP][1]
        thumb_ip_y = landmarks[THUMB_IP][1]
        if thumb_tip_y < thumb_ip_y:
            return "thumbs_up"
        else:
            return "thumbs_down"

    # Only index extended upward — check direction relative to wrist
    if not thumb_up and fingers_up == [True, False, False, False]:
        index_tip_y = landmarks[INDEX_TIP][1]
        wrist_y = landmarks[WRIST][1]
        if index_tip_y > wrist_y:
            return "point_down"
        return "point_up"

    # Index pointing downward: index tip below wrist, other three fingers extended upward
    # fingers_up == [False, True, True, True] with index tip below wrist
    if not thumb_up and fingers_up == [False, True, True, True]:
        index_tip_y = landmarks[INDEX_TIP][1]
        wrist_y = landmarks[WRIST][1]
        if index_tip_y > wrist_y:
            return "point_down"

    # Index + middle extended (peace/victory)
    if not thumb_up and fingers_up == [True, True, False, False]:
        return "peace"

    return "unknown"


class GestureProcessor(BaseProcessor):
    name = "gesture"

    def __init__(self):
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5,
        )
        self._mp_draw = mp.solutions.drawing_utils
        self._mp_hands = mp.solutions.hands

    def process(self, frame: np.ndarray) -> ProcessorResult:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._hands.process(rgb)

        annotated = frame.copy()
        detections: list[Detection] = []

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                self._mp_draw.draw_landmarks(
                    annotated, hand_landmarks, self._mp_hands.HAND_CONNECTIONS
                )

                lm = [(l.x, l.y, l.z) for l in hand_landmarks.landmark]
                gesture = classify_gesture(lm)
                confidence = 0.9 if gesture != "unknown" else 0.0

                detections.append(
                    Detection(label=gesture, confidence=confidence, landmarks=lm)
                )

                h, w, _ = annotated.shape
                cx = int(hand_landmarks.landmark[WRIST].x * w)
                cy = int(hand_landmarks.landmark[WRIST].y * h) - 20
                cv2.putText(
                    annotated, gesture, (cx, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2
                )

        return ProcessorResult(
            annotated_frame=annotated,
            detections=detections,
            commands=[],
            metadata={},
        )

    def cleanup(self) -> None:
        self._hands.close()
