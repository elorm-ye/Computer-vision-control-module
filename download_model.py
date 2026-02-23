"""
download_model.py
-----------------
Downloads the MediaPipe Hand Landmarker model file if it is not
already present in the project directory.
Run this once before running main.py.
"""

import os
import urllib.request

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")


def download():
    if os.path.exists(MODEL_PATH):
        print(f"[Model]  Already present: {MODEL_PATH}  ({os.path.getsize(MODEL_PATH):,} bytes)")
        return MODEL_PATH

    print("[Model]  Downloading hand_landmarker.task …")

    def _progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        pct = min(downloaded / total_size * 100, 100) if total_size > 0 else 0
        bar = "█" * int(pct // 2) + "░" * (50 - int(pct // 2))
        print(f"\r  [{bar}] {pct:5.1f}%", end="", flush=True)

    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH, reporthook=_progress)
    print(f"\n[Model]  Saved to: {MODEL_PATH}  ({os.path.getsize(MODEL_PATH):,} bytes)")
    return MODEL_PATH


if __name__ == "__main__":
    download()
