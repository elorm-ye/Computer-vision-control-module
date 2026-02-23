"""
hand_tracker.py
---------------
Hand landmark detection using the MediaPipe Tasks API (mediapipe >= 0.10).

Provides:
  - HandTracker class wrapping HandLandmarker (VIDEO mode for real-time)
  - Finger-state detection
  - Gesture classification
  - Drawing utilities (pure OpenCV, no mp.solutions dependency)
"""

import os
import math
import time
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mptasks
from mediapipe.tasks.python import vision as mpvision


# ── Landmark indices (MediaPipe 21-point hand model) ─────────────────────────
WRIST        = 0
THUMB_CMC    = 1;  THUMB_MCP  = 2;  THUMB_IP   = 3;  THUMB_TIP  = 4
INDEX_MCP    = 5;  INDEX_PIP  = 6;  INDEX_DIP  = 7;  INDEX_TIP  = 8
MIDDLE_MCP   = 9;  MIDDLE_PIP = 10; MIDDLE_DIP = 11; MIDDLE_TIP = 12
RING_MCP     = 13; RING_PIP   = 14; RING_DIP   = 15; RING_TIP   = 16
PINKY_MCP    = 17; PINKY_PIP  = 18; PINKY_DIP  = 19; PINKY_TIP  = 20

FINGER_TIPS  = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]
FINGER_PIPS  = [THUMB_IP,  INDEX_PIP, MIDDLE_PIP, RING_PIP, PINKY_PIP]

# Hand connection pairs for drawing the skeleton
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),       # thumb
    (0,5),(5,6),(6,7),(7,8),       # index
    (0,9),(9,10),(10,11),(11,12),  # middle
    (0,13),(13,14),(14,15),(15,16),# ring
    (0,17),(17,18),(18,19),(19,20),# pinky
    (5,9),(9,13),(13,17),          # palm
]

# BGR colours for the skeleton overlay
C_JOINT = (0, 200, 255)
C_BONE  = (80, 200, 80)


class HandTracker:
    """
    Thin wrapper around MediaPipe HandLandmarker (Tasks API, VIDEO mode).

    Parameters
    ----------
    model_path : str
        Path to hand_landmarker.task file.
    max_hands : int
        Maximum number of hands to detect (1 is enough for mouse control).
    detection_confidence : float
    tracking_confidence  : float
    """

    def __init__(
        self,
        model_path:            str   = "hand_landmarker.task",
        max_hands:             int   = 1,
        detection_confidence:  float = 0.70,
        tracking_confidence:   float = 0.70,
    ):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found: {model_path}\n"
                "Run  python download_model.py  first."
            )

        base_opts = mptasks.BaseOptions(model_asset_path=model_path)
        opts = mpvision.HandLandmarkerOptions(
            base_options=base_opts,
            running_mode=mpvision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_confidence,
            min_hand_presence_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )
        self._landmarker = mpvision.HandLandmarker.create_from_options(opts)

        # Public state (populated by find_hands)
        self.landmarks: list[tuple[float, float, float]] = []  # (x_px, y_px, z)
        self.handedness: str = ""   # "Left" or "Right"

        self._frame_ts_ms: int = 0  # monotonically increasing timestamp (ms)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def find_hands(self, frame: np.ndarray, draw: bool = True) -> np.ndarray:
        """
        Detect hand landmarks in *frame* (BGR, HWC).
        Updates self.landmarks in place.
        Returns the (possibly annotated) frame.
        """
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # VIDEO mode requires strictly increasing timestamps (milliseconds)
        self._frame_ts_ms += 33          # ~30 fps default; updated in main
        result = self._landmarker.detect_for_video(mp_image, self._frame_ts_ms)

        self.landmarks = []
        self.handedness = ""

        if result.hand_landmarks:
            lm_list = result.hand_landmarks[0]   # first hand only
            for lm in lm_list:
                # Convert normalised [0,1] coords → pixel space
                self.landmarks.append((lm.x * w, lm.y * h, lm.z))

            if result.handedness:
                self.handedness = result.handedness[0][0].category_name

            if draw:
                self._draw_hand(frame)

        return frame

    def update_timestamp(self, ts_ms: int):
        """Set the current frame timestamp (call before find_hands for accurate timing)."""
        self._frame_ts_ms = ts_ms

    def get_landmark(self, idx: int) -> tuple[float, float, float] | None:
        """Return (x_px, y_px, z) for landmark *idx*, or None."""
        if 0 <= idx < len(self.landmarks):
            return self.landmarks[idx]
        return None

    def fingers_up(self) -> list[int]:
        """
        Returns [Thumb, Index, Middle, Ring, Pinky] → 1 if extended, 0 if curled.
        """
        if len(self.landmarks) < 21:
            return [0, 0, 0, 0, 0]

        fingers = []

        # Thumb: compare x-coords (account for left/right handedness)
        tx_tip = self.landmarks[THUMB_TIP][0]
        tx_ip  = self.landmarks[THUMB_IP][0]
        # After horizontal flip in main.py the detected hand is "Left"
        if self.handedness == "Right":
            fingers.append(1 if tx_tip < tx_ip else 0)
        else:
            fingers.append(1 if tx_tip > tx_ip else 0)

        # Four fingers: tip y < pip y  (y increases downward)
        for tip_id, pip_id in zip(FINGER_TIPS[1:], FINGER_PIPS[1:]):
            ty = self.landmarks[tip_id][1]
            py = self.landmarks[pip_id][1]
            fingers.append(1 if ty < py else 0)

        return fingers

    def distance(self, idx1: int, idx2: int) -> float:
        """Euclidean pixel distance between two landmarks."""
        if idx1 >= len(self.landmarks) or idx2 >= len(self.landmarks):
            return float("inf")
        p1 = np.array(self.landmarks[idx1][:2])
        p2 = np.array(self.landmarks[idx2][:2])
        return float(np.linalg.norm(p1 - p2))

    def hand_size(self) -> float:
        """
        Approx hand scale = distance from WRIST to MIDDLE_MCP.
        Used to normalise pinch thresholds regardless of hand distance from camera.
        """
        d = self.distance(WRIST, MIDDLE_MCP)
        return max(d, 1.0)

    # ------------------------------------------------------------------
    # Gesture detection
    # ------------------------------------------------------------------

    def detect_gesture(self) -> str:
        """
        Classify current hand pose into one of:
          'none' | 'move' | 'left_click' | 'right_click' |
          'double_click' | 'scroll_up' | 'scroll_down'
        """
        if len(self.landmarks) < 21:
            return "none"

        fingers   = self.fingers_up()
        scale     = self.hand_size()
        pinch_idx = self.distance(INDEX_TIP, THUMB_TIP) / scale   # index–thumb

        # ── MOVE ─────────────────────────────────────────────────────────
        # Only index finger raised, no pinch
        if fingers[1] == 1 and fingers[2] == 0 and pinch_idx > 0.25:
            return "move"

        # ── LEFT CLICK / DRAG ─────────────────────────────────────────────
        # Index up + thumb pinch
        if fingers[1] == 1 and pinch_idx < 0.22:
            return "left_click"

        # ── DOUBLE CLICK ─────────────────────────────────────────────────
        # Index + middle up, middle pinched to thumb
        if fingers[1] == 1 and fingers[2] == 1 and fingers[3] == 0:
            pinch_mid = self.distance(MIDDLE_TIP, THUMB_TIP) / scale
            if pinch_mid < 0.22:
                return "double_click"

        # ── RIGHT CLICK ──────────────────────────────────────────────────
        # Only middle finger raised
        if fingers == [0, 0, 1, 0, 0]:
            return "right_click"

        # ── SCROLL ───────────────────────────────────────────────────────
        # Three fingers (index + middle + ring) up = scroll
        if fingers[1] == 1 and fingers[2] == 1 and fingers[3] == 1 and fingers[4] == 0:
            # Compare index tip y vs middle-finger MCP y for direction
            if self.landmarks[INDEX_TIP][1] < self.landmarks[MIDDLE_MCP][1]:
                return "scroll_up"
            else:
                return "scroll_down"

        return "none"

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------

    def _draw_hand(self, frame: np.ndarray):
        """Draw skeleton + joint dots without using mp.solutions.drawing_utils."""
        if not self.landmarks:
            return

        pts = [(int(x), int(y)) for x, y, _ in self.landmarks]

        # Bones
        for a, b in HAND_CONNECTIONS:
            if a < len(pts) and b < len(pts):
                cv2.line(frame, pts[a], pts[b], C_BONE, 2, cv2.LINE_AA)

        # Joint dots
        for i, pt in enumerate(pts):
            r = 5 if i in FINGER_TIPS else 3
            cv2.circle(frame, pt, r + 2, (30, 30, 30), -1, cv2.LINE_AA)
            cv2.circle(frame, pt, r,     C_JOINT,      -1, cv2.LINE_AA)

    def close(self):
        self._landmarker.close()
