from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MODEL_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
    "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)

def _looks_like_lfs_pointer(path: Path) -> bool:
    try:
        head = path.read_bytes()[:200]
        return head.startswith(b"version https://git-lfs")
    except Exception:
        return False

def main():
    from app.inference.face_detection import YUNET_MODEL_PATH

    YUNET_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    if YUNET_MODEL_PATH.exists() and YUNET_MODEL_PATH.stat().st_size > 100_000:
        print(f"Model already present at {YUNET_MODEL_PATH} ({YUNET_MODEL_PATH.stat().st_size} bytes). Nothing to do.")
        return

    print(f"Downloading YuNet face detection model to {YUNET_MODEL_PATH} ...")
    urllib.request.urlretrieve(MODEL_URL, YUNET_MODEL_PATH)

    size = YUNET_MODEL_PATH.stat().st_size

    if _looks_like_lfs_pointer(YUNET_MODEL_PATH):
        YUNET_MODEL_PATH.unlink()
        raise RuntimeError(
            "Got a Git LFS pointer file instead of the actual model binary. "
            "This can happen if GitHub's LFS media serving is temporarily "
            "rate-limited or unavailable. Try again in a few minutes, or "
            "download it manually from "
            "https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx "
            "(click 'Download raw file' on that page) and save it to:\n"
            f"    {YUNET_MODEL_PATH}"
        )

    if size < 100_000:
        raise RuntimeError(
            f"Downloaded file is only {size} bytes - expected ~230KB. "
            f"The download likely failed (e.g. got redirected to an HTML error "
            f"page instead of the file). Check your internet connection and "
            f"re-run this script; delete the partial file first if needed:\n"
            f"    rm \"{YUNET_MODEL_PATH}\""
        )

    print(f"Done. Downloaded {size} bytes. Face-crop preprocessing will now use YuNet automatically.")

if __name__ == "__main__":
    main()
