"""
gesture_controller.py
---------------------
Translates detected gestures → OS mouse events via PyAutoGUI.

Features
--------
* Exponential Moving Average (EMA) smoothing — kills jitter
* Dead-zone suppression — ignores sub-pixel micro-tremors
* Hold-frame debounce — prevents accidental single-frame triggers
* Drag state machine — hold left_click gesture to drag
* Adaptive scroll speed
"""

import time
import pyautogui
import numpy as np

# Never move mouse to corner on accidental edge (disable FailSafe if needed)
pyautogui.FAILSAFE = True
pyautogui.PAUSE    = 0          # all timing is ours


# ─────────────────────────────────────────────────────────────────────────────
class SmoothFilter:
    """
    Two-stage EMA + dead-zone filter for stable cursor movement.

    alpha   : blending factor (0 = fully smooth/lagged, 1 = raw/instant)
    dead_zone: sub-pixel movement smaller than this is suppressed
    """

    def __init__(self, alpha: float = 0.22, dead_zone: float = 3.5):
        self.alpha     = alpha
        self.dead_zone = dead_zone
        self._prev: np.ndarray | None = None

    def update(self, new: np.ndarray) -> np.ndarray:
        if self._prev is None:
            self._prev = new.copy().astype(float)
            return self._prev

        smoothed = self.alpha * new + (1.0 - self.alpha) * self._prev

        # Dead-zone: snap to previous if movement is tiny
        if (abs(smoothed[0] - self._prev[0]) < self.dead_zone and
                abs(smoothed[1] - self._prev[1]) < self.dead_zone):
            return self._prev

        self._prev = smoothed
        return smoothed

    def reset(self):
        self._prev = None


# ─────────────────────────────────────────────────────────────────────────────
class GestureController:
    """
    Maps hand gestures to mouse actions.

    Parameters
    ----------
    screen_w / screen_h  : monitor resolution
    cam_w / cam_h        : camera frame size
    smooth_alpha         : EMA alpha for cursor smoothing
    click_hold_frames    : consecutive frames gesture must persist before firing
    scroll_speed         : pixels scrolled per gesture frame
    margin               : fractional inset to shrink the active tracking region
    """

    def __init__(
        self,
        screen_w:          int   = 1920,
        screen_h:          int   = 1080,
        cam_w:             int   = 640,
        cam_h:             int   = 480,
        smooth_alpha:      float = 0.22,
        click_hold_frames: int   = 4,
        scroll_speed:      int   = 80,
        margin:            float = 0.15,
    ):
        self.screen_w  = screen_w
        self.screen_h  = screen_h

        # Control region — a smaller rectangle inset from the camera edges
        mx = int(cam_w * margin)
        my = int(cam_h * margin)
        self.region_x1 = mx
        self.region_y1 = my
        self.region_x2 = cam_w - mx
        self.region_y2 = cam_h - my
        self.region_w  = self.region_x2 - self.region_x1
        self.region_h  = self.region_y2 - self.region_y1

        self.click_hold_frames = click_hold_frames
        self.scroll_speed      = scroll_speed
        self.smoother          = SmoothFilter(alpha=smooth_alpha)

        # Internal state machine
        self._prev_gesture   = "none"
        self._hold_count     = 0
        self._dragging       = False
        self._cursor_screen  = np.array([screen_w / 2.0, screen_h / 2.0])

    # ── coordinate transforms ─────────────────────────────────────────────────

    def cam_to_screen(self, cam_x: float, cam_y: float) -> tuple[int, int]:
        """Map a camera-space pixel to screen space, clamped to control region."""
        rx = float(np.clip(cam_x - self.region_x1, 0, self.region_w))
        ry = float(np.clip(cam_y - self.region_y1, 0, self.region_h))
        sx = (rx / self.region_w)  * self.screen_w
        sy = (ry / self.region_h)  * self.screen_h
        return int(sx), int(sy)

    def screen_to_cam(self, sx: int, sy: int) -> tuple[int, int]:
        """Inverse — used to draw the cursor dot back onto the camera feed."""
        rx = (sx / self.screen_w) * self.region_w + self.region_x1
        ry = (sy / self.screen_h) * self.region_h + self.region_y1
        return int(rx), int(ry)

    # ── main per-frame entry ──────────────────────────────────────────────────

    def process(self, gesture: str, index_tip: tuple | None):
        """
        Call once per frame with the current gesture name and INDEX_TIP
        camera-pixel position (x, y, z) or None if no hand detected.
        """

        # ── Cursor movement ───────────────────────────────────────────────────
        if index_tip is not None and gesture in (
            "move", "left_click", "double_click", "drag"
        ):
            raw_sx, raw_sy = self.cam_to_screen(index_tip[0], index_tip[1])
            smooth = self.smoother.update(np.array([raw_sx, raw_sy], dtype=float))
            self._cursor_screen = smooth
            pyautogui.moveTo(int(smooth[0]), int(smooth[1]))

        # ── Gesture state machine ─────────────────────────────────────────────
        if gesture == self._prev_gesture:
            self._hold_count += 1
        else:
            # Gesture changed — release drag if active and reset counter
            if self._dragging and gesture != "left_click":
                pyautogui.mouseUp(button="left")
                self._dragging = False
            self._hold_count   = 1
            self._prev_gesture = gesture

        # Only act once the gesture has been held for N frames
        if self._hold_count < self.click_hold_frames:
            return

        if gesture == "left_click":
            self._handle_left_click()

        elif gesture == "double_click":
            if self._hold_count == self.click_hold_frames:  # fire once per gesture
                pyautogui.doubleClick()

        elif gesture == "right_click":
            if self._hold_count == self.click_hold_frames:
                pyautogui.rightClick()

        elif gesture == "scroll_up":
            pyautogui.scroll(self.scroll_speed)

        elif gesture == "scroll_down":
            pyautogui.scroll(-self.scroll_speed)

        elif gesture == "none":
            if self._dragging:
                pyautogui.mouseUp(button="left")
                self._dragging = False
            self.smoother.reset()

    # ── helpers ───────────────────────────────────────────────────────────────

    def _handle_left_click(self):
        """
        First frame of confirmed hold → press mouse down (start of click/drag).
        While dragging: the cursor move above already repositioned the mouse,
        so the drag just needs the button held — nothing extra required.
        """
        if not self._dragging:
            pyautogui.mouseDown(button="left")
            self._dragging = True

    def cursor_cam_pos(self) -> tuple[int, int]:
        """Return current smoothed cursor position in camera pixel space."""
        return self.screen_to_cam(
            int(self._cursor_screen[0]), int(self._cursor_screen[1])
        )

    def release_all(self):
        """Ensure no mouse button remains pressed after the app exits."""
        if self._dragging:
            pyautogui.mouseUp(button="left")
            self._dragging = False
