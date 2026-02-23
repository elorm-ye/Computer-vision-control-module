# HandMouse — Real-Time Hand Gesture Mouse Controller

Control your mouse entirely through hand gestures captured by a standard webcam.
Built with MediaPipe Hand Landmarker, OpenCV, and PyAutoGUI.

---

## Gesture Reference

| Gesture | Mouse Action |
|---|---|
| Index finger only | Move cursor |
| Index + thumb pinch | Left-click (hold to drag) |
| Middle finger only | Right-click |
| Index + middle fingers + thumb pinch | Double-click |
| Index + middle + ring fingers raised | Scroll up or down |

Scroll direction is determined by wrist height — hand raised high scrolls up, hand lowered scrolls down.

---

## Requirements

- Python 3.10 or later
- A working webcam
- Internet connection (first run only, to download the MediaPipe model)

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/elorm-ye/Computer-vision-control-module.git
cd Computer-vision-control-module
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the MediaPipe hand landmark model (one-time step)

```bash
python download_model.py
```

This downloads `hand_landmarker.task` (~7.8 MB) into the project directory.

### 4. Run the application

```bash
python main.py
```

A camera preview window will open. Hold your hand in front of the webcam within the dashed control region shown on screen.

---

## Keyboard Shortcuts

These shortcuts work while the preview window is focused.

| Key | Action |
|---|---|
| Q or ESC | Quit the application |
| S | Pause or resume gesture control |
| C | Toggle the camera preview window |
| + | Decrease cursor smoothing (snappier) |
| - | Increase cursor smoothing (more stable) |

---

## Configuration

Open `main.py` and adjust the constants near the top of the file.

| Variable | Default | Description |
|---|---|---|
| `CAM_ID` | `0` | Webcam index. Change to `1` or `2` if the wrong camera opens. |
| `SMOOTH_ALPHA` | `0.22` | EMA smoothing factor. Lower values are smoother but add slight lag. |
| `MARGIN` | `0.15` | Inset of the active control region as a fraction of the frame size. |
| `CLICK_FRAMES` | `4` | Number of consecutive frames a gesture must be held before it fires. |
| `SCROLL_SPEED` | `80` | Amount scrolled per gesture frame. |
| `DETECTION_CONF` | `0.72` | MediaPipe hand detection confidence threshold. |
| `TRACKING_CONF` | `0.72` | MediaPipe hand tracking confidence threshold. |
| `DRAW_SKELETON` | `True` | Whether to draw the hand skeleton on the preview. |

---

## Project Structure

```
Computer-vision-control-module/
|-- main.py                  Entry point and main capture loop
|-- hand_tracker.py          MediaPipe Tasks API wrapper and gesture classifier
|-- gesture_controller.py    Mouse action controller with smoothing
|-- overlay.py               HUD renderer (panels, FPS counter, finger indicators)
|-- download_model.py        Downloads the MediaPipe .task model file
|-- requirements.txt         Python package dependencies
|-- README.md
```

The `hand_landmarker.task` model file is excluded from the repository via `.gitignore` because of its size. Run `python download_model.py` after cloning to fetch it.

---

## How It Works

**Hand Detection**
MediaPipe Hand Landmarker runs in VIDEO mode, detecting 21 landmarks on the hand every frame using a lightweight neural network. The model is resolution-adaptive and handles a wide range of hand sizes and distances from the camera.

**Lighting Adaptation**
Each frame is processed with CLAHE (Contrast Limited Adaptive Histogram Equalisation) before detection. This normalises the luminance channel and significantly improves landmark accuracy in dim or uneven lighting.

**Gesture Classification**
Finger extension states are computed by comparing tip and pip landmark positions along the y-axis. The thumb uses the x-axis comparison, adjusted for detected handedness. Pinch distance between the thumb tip and finger tips is normalised by the wrist-to-middle-MCP span to remain consistent at different hand distances from the camera.

**Cursor Smoothing**
Raw index-finger landmark coordinates are mapped to screen space and passed through an Exponential Moving Average (EMA) filter combined with a dead-zone suppressor that ignores sub-pixel tremors. This produces stable cursor movement without noticeable lag.

**Click and Drag Debounce**
A gesture must be held for a configurable number of consecutive frames (`CLICK_FRAMES`) before any mouse action fires. This prevents single-frame misdetections from producing unintended clicks. The drag state machine holds the mouse button down for as long as the pinch gesture is maintained.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| Camera does not open | Set `CAM_ID = 1` or `2` in `main.py` |
| Cursor moves erratically | Lower `SMOOTH_ALPHA` (e.g. `0.12`) or press `-` at runtime |
| Gestures trigger too easily | Increase `CLICK_FRAMES` (e.g. `6`) |
| Poor detection in low light | CLAHE runs automatically; adding more room lighting always helps |
| PyAutoGUI FailSafe activates | Avoid moving the cursor to the top-left screen corner, or set `pyautogui.FAILSAFE = False` in `gesture_controller.py` |
| model file not found error | Run `python download_model.py` |

---

## Dependencies

| Package | Minimum Version | Purpose |
|---|---|---|
| mediapipe | 0.10.30 | Hand landmark detection (Tasks API) |
| opencv-python | 4.8.0 | Camera capture and image processing |
| pyautogui | 0.9.54 | Cross-platform mouse and keyboard control |
| numpy | 1.24.0 | Numerical smoothing and coordinate transforms |

---

## License

MIT License. Free to use, modify, and distribute.
