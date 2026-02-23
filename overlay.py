"""
overlay.py
----------
Real-time HUD renderer drawn entirely with OpenCV.

Renders:
  ┌──────────────────────────────────────────────────────────┐
  │ [gesture label]           [FPS badge]                    │
  │ [T] [I] [M] [R] [P]  finger indicator dots              │
  │ dotted control-region box                                │
  │ cursor dot (mirrored position on camera)                 │
  │ small legend at bottom-right                             │
  └──────────────────────────────────────────────────────────┘
"""

import time
import cv2
import numpy as np


# ── Colour palette (BGR) ──────────────────────────────────────────────────────
C_AMBER  = (0,   200, 255)
C_GREEN  = (50,  220, 100)
C_RED    = (50,   60, 240)
C_BLUE   = (220, 120,  30)
C_WHITE  = (255, 255, 255)
C_PANEL  = (30,   30,  30)   # glass panel base colour


# ── Gesture display strings ───────────────────────────────────────────────────
GESTURE_INFO: dict[str, tuple[str, tuple]] = {
    "none":         ("  IDLE",          C_PANEL),
    "move":         ("  MOVE",          C_AMBER),
    "left_click":   ("  CLICK / DRAG",  C_GREEN),
    "right_click":  ("  RIGHT-CLICK",   C_BLUE),
    "double_click": ("  DBL-CLICK",     C_AMBER),
    "scroll_up":    ("  SCROLL UP",     C_GREEN),
    "scroll_down":  ("  SCROLL DOWN",   C_RED),
}

LEGEND_LINES = [
    "  Index up      = Move",
    "  Pinch index   = Click / Drag",
    "  Middle only   = Right-click",
    "  3 fingers up  = Scroll",
    "  [S] pause  [Q] quit",
]


class Overlay:

    def __init__(self, cam_w: int = 640, cam_h: int = 480):
        self.cam_w = cam_w
        self.cam_h = cam_h
        self._fps_buf: list[float] = []
        self._prev_t = time.perf_counter()

    # ── Public API ────────────────────────────────────────────────────────────

    def draw(
        self,
        frame:      np.ndarray,
        gesture:    str,
        fingers:    list[int],
        region:     tuple[int, int, int, int],   # x1,y1,x2,y2
        cursor_cam: tuple[int, int] | None,
        active:     bool = True,
    ) -> np.ndarray:
        """Annotate *frame* in-place. Returns the same frame."""

        # FPS
        now = time.perf_counter()
        dt  = now - self._prev_t
        self._prev_t = now
        fps = 1.0 / dt if dt > 0 else 0.0
        self._fps_buf.append(fps)
        if len(self._fps_buf) > 30:
            self._fps_buf.pop(0)
        avg_fps = float(np.mean(self._fps_buf))

        # ── Control region outline ────────────────────────────────────────────
        x1, y1, x2, y2 = region
        # Dashed rectangle via alternating segments
        self._dashed_rect(frame, x1, y1, x2, y2, C_AMBER, dash=12)

        # ── Top-left glass panel ──────────────────────────────────────────────
        self._glass(frame, 8, 8, 310, 135)

        label, col = GESTURE_INFO.get(gesture, GESTURE_INFO["none"])
        if not active:
            label = "  PAUSED"
            col   = C_RED

        cv2.putText(frame, label, (16, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.05, col, 2, cv2.LINE_AA)

        # Finger indicator circles
        names = ["T", "I", "M", "R", "P"]
        for i, (name, state) in enumerate(zip(names, fingers)):
            cx_ = 22 + i * 56
            cy_ = 95
            c   = C_GREEN if state else (60, 60, 60)
            cv2.circle(frame, (cx_, cy_), 16, c, -1, cv2.LINE_AA)
            cv2.putText(frame, name, (cx_ - 7, cy_ + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, C_WHITE, 1, cv2.LINE_AA)

        # ── FPS badge (top-right) ─────────────────────────────────────────────
        fps_str = f"FPS {avg_fps:4.0f}"
        self._glass(frame, self.cam_w - 115, 8, self.cam_w - 6, 44)
        cv2.putText(frame, fps_str, (self.cam_w - 108, 33),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, C_WHITE, 2, cv2.LINE_AA)

        # ── Legend (bottom-right) ─────────────────────────────────────────────
        lh   = 20
        lpad = 12
        lw   = 235
        ly0  = self.cam_h - len(LEGEND_LINES) * lh - lpad - 4
        self._glass(frame,
                    self.cam_w - lw - lpad, ly0 - 4,
                    self.cam_w - lpad,      self.cam_h - lpad,
                    alpha=0.45)
        for j, line in enumerate(LEGEND_LINES):
            cv2.putText(frame, line,
                        (self.cam_w - lw - lpad + 6, ly0 + j * lh + lh - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180),
                        1, cv2.LINE_AA)

        # ── Cursor dot on camera frame ────────────────────────────────────────
        if cursor_cam:
            cv2.circle(frame, cursor_cam, 12, C_AMBER, -1, cv2.LINE_AA)
            cv2.circle(frame, cursor_cam, 16, C_WHITE,  1, cv2.LINE_AA)
            cv2.circle(frame, cursor_cam,  4, C_WHITE, -1, cv2.LINE_AA)

        # ── Brand watermark ───────────────────────────────────────────────────
        cv2.putText(frame, "HandMouse v2.0", (8, self.cam_h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 80, 80), 1, cv2.LINE_AA)

        return frame

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _glass(frame: np.ndarray,
               x1: int, y1: int, x2: int, y2: int,
               alpha: float = 0.58):
        """Semi-transparent dark panel (glassmorphism effect)."""
        x1, y1 = max(x1, 0), max(y1, 0)
        x2 = min(x2, frame.shape[1])
        y2 = min(y2, frame.shape[0])
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return
        dark = np.full_like(roi, C_PANEL)
        frame[y1:y2, x1:x2] = cv2.addWeighted(roi, 1 - alpha, dark, alpha, 0)

    @staticmethod
    def _dashed_rect(frame, x1, y1, x2, y2, color, dash=10, thickness=1):
        """Draw a dashed rectangle."""
        def dash_line(p1, p2):
            pts = np.linspace(p1, p2, num=int(np.linalg.norm(
                np.array(p2) - np.array(p1)) / dash) * 2 + 2, dtype=int)
            for i in range(0, len(pts) - 1, 2):
                cv2.line(frame,
                         tuple(pts[i]),
                         tuple(pts[i + 1]),
                         color, thickness, cv2.LINE_AA)

        dash_line((x1, y1), (x2, y1))
        dash_line((x2, y1), (x2, y2))
        dash_line((x2, y2), (x1, y2))
        dash_line((x1, y2), (x1, y1))
