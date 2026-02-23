"""
main.py
-------
HandMouse – Real-time hand gesture mouse controller
===================================================

Gestures
--------
  ☝  Index finger only          →  Move cursor
  ✊  Index + thumb pinch        →  Left-click  (hold = drag)
  ✌  Middle finger only         →  Right-click
  ✌+pinch  Index+middle+thumb  →  Double-click
  🤟  Index + middle + ring up  →  Scroll  (hand high = up, low = down)

Keyboard shortcuts (while preview window is focused)
-----------------------------------------------------
  Q / ESC  →  Quit
  S        →  Pause / Resume gesture control
  C        →  Toggle camera preview window
  +/-      →  Increase / decrease cursor smoothing

Requirements
------------
  pip install mediapipe opencv-python pyautogui numpy
  python download_model.py   ← run once to fetch the .task model file
"""

import os
import sys
import time
import cv2
import numpy as np
import pyautogui

# ── Local modules ─────────────────────────────────────────────────────────────
from download_model      import download as ensure_model
from hand_tracker        import HandTracker
from gesture_controller  import GestureController
from overlay             import Overlay


# ═══════════════════════════  CONFIGURATION  ═════════════════════════════════

CAM_ID          = 0          # webcam index  (try 1 or 2 if nothing opens)
CAM_W           = 640        # requested capture width
CAM_H           = 480        # requested capture height
CAM_FPS         = 30         # requested capture frame-rate

FLIP_H          = True       # mirror feed — feels more natural

DETECTION_CONF  = 0.72       # MediaPipe hand detection confidence
TRACKING_CONF   = 0.72       # MediaPipe hand tracking confidence

SMOOTH_ALPHA    = 0.22       # EMA alpha  (lower ⟹ smoother but laggier)
MARGIN          = 0.15       # active-region margin  (fraction of frame)
CLICK_FRAMES    = 4          # gesture must be held N frames before firing
SCROLL_SPEED    = 80         # pixels scrolled per gesture frame

DRAW_SKELETON   = True       # draw hand skeleton on the preview
MODEL_PATH      = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
WINDOW_TITLE    = "HandMouse v2.0  |  Q=quit  S=pause  C=toggle cam"

# ═════════════════════════════════════════════════════════════════════════════


def open_camera(cam_id: int, w: int, h: int, fps: int) -> cv2.VideoCapture:
    """Open a webcam with sensible defaults, try DirectShow first on Windows."""
    for backend in (cv2.CAP_DSHOW, cv2.CAP_ANY):
        cap = cv2.VideoCapture(cam_id, backend)
        if cap.isOpened():
            break
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_FPS,          fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)   # minimal buffer → lower latency
    return cap


def apply_clahe(frame: np.ndarray) -> np.ndarray:
    """
    Contrast Limited Adaptive Histogram Equalisation on the L channel.
    Dramatically improves hand visibility in poor / variable lighting.
    """
    lab        = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b    = cv2.split(lab)
    clahe      = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    lab_merged = cv2.merge([clahe.apply(l), a, b])
    return cv2.cvtColor(lab_merged, cv2.COLOR_LAB2BGR)


def main():
    # ── 1. Ensure model file is present ──────────────────────────────────────
    print("[HandMouse]  Checking model file …")
    ensure_model()

    # ── 2. Get screen size ────────────────────────────────────────────────────
    screen_w, screen_h = pyautogui.size()
    print(f"[HandMouse]  Screen  : {screen_w} × {screen_h}")

    # ── 3. Open webcam ────────────────────────────────────────────────────────
    cap = open_camera(CAM_ID, CAM_W, CAM_H, CAM_FPS)
    if not cap.isOpened():
        sys.exit(
            "[HandMouse]  ERROR: Cannot open webcam.\n"
            "  • Try changing CAM_ID (0 → 1 or 2) at the top of main.py"
        )

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[HandMouse]  Camera  : {actual_w} × {actual_h}")

    # ── 4. Initialise modules ─────────────────────────────────────────────────
    tracker    = HandTracker(
        model_path           = MODEL_PATH,
        max_hands            = 1,
        detection_confidence = DETECTION_CONF,
        tracking_confidence  = TRACKING_CONF,
    )
    controller = GestureController(
        screen_w          = screen_w,
        screen_h          = screen_h,
        cam_w             = actual_w,
        cam_h             = actual_h,
        smooth_alpha      = SMOOTH_ALPHA,
        click_hold_frames = CLICK_FRAMES,
        scroll_speed      = SCROLL_SPEED,
        margin            = MARGIN,
    )
    hud = Overlay(cam_w=actual_w, cam_h=actual_h)

    control_region = (
        controller.region_x1, controller.region_y1,
        controller.region_x2, controller.region_y2,
    )

    # ── 5. Runtime state ──────────────────────────────────────────────────────
    control_active = True
    show_preview   = True
    alpha          = SMOOTH_ALPHA   # adjustable at runtime

    print("[HandMouse]  Running  — press Q or ESC in the window to quit")
    print("             S = pause/resume | C = toggle preview | +/- = smoothing")

    # Monotonic timestamp used by MediaPipe VIDEO mode
    start_ns = time.perf_counter_ns()

    try:
        while True:
            # ── Grab frame ────────────────────────────────────────────────────
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.005)
                continue

            if FLIP_H:
                frame = cv2.flip(frame, 1)

            # ── Lighting normalisation ────────────────────────────────────────
            frame = apply_clahe(frame)

            # ── Compute timestamp for MediaPipe VIDEO mode ────────────────────
            ts_ms = (time.perf_counter_ns() - start_ns) // 1_000_000
            tracker.update_timestamp(int(ts_ms))

            # ── Hand detection ────────────────────────────────────────────────
            frame = tracker.find_hands(frame, draw=DRAW_SKELETON)

            gesture   = tracker.detect_gesture()
            fingers   = tracker.fingers_up()
            index_tip = tracker.get_landmark(8)   # INDEX_TIP

            # ── Mouse control ─────────────────────────────────────────────────
            if control_active:
                controller.process(gesture, index_tip)

            # ── Cursor dot — project screen cursor back to camera space ───────
            try:
                cx, cy     = pyautogui.position()
                cursor_cam = controller.screen_to_cam(cx, cy)
            except Exception:
                cursor_cam = None

            # ── HUD ───────────────────────────────────────────────────────────
            frame = hud.draw(
                frame      = frame,
                gesture    = gesture,
                fingers    = fingers,
                region     = control_region,
                cursor_cam = cursor_cam,
                active     = control_active,
            )

            # ── Preview window ────────────────────────────────────────────────
            if show_preview:
                cv2.imshow(WINDOW_TITLE, frame)

            # ── Keyboard handling ─────────────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):                # Q / ESC → quit
                break

            elif key == ord("s"):                    # S → toggle control
                control_active = not control_active
                state = "ACTIVE" if control_active else "PAUSED"
                print(f"[HandMouse]  Control {state}")

            elif key == ord("c"):                    # C → toggle preview
                show_preview = not show_preview
                if not show_preview:
                    cv2.destroyAllWindows()
                else:
                    print("[HandMouse]  Preview re-enabled")

            elif key == ord("+") or key == ord("="):  # + → less smoothing
                alpha = min(alpha + 0.05, 1.0)
                controller.smoother.alpha = alpha
                print(f"[HandMouse]  Smooth alpha → {alpha:.2f}")

            elif key == ord("-"):                     # - → more smoothing
                alpha = max(alpha - 0.05, 0.05)
                controller.smoother.alpha = alpha
                print(f"[HandMouse]  Smooth alpha → {alpha:.2f}")

    finally:
        # ── Clean shutdown ────────────────────────────────────────────────────
        controller.release_all()
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()
        print("[HandMouse]  Shutdown complete.")


if __name__ == "__main__":
    main()
