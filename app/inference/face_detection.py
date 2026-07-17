from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from app.core.logging_config import setup_logging

logger = setup_logging("face_detection")

YUNET_MODEL_PATH = Path(__file__).parent / "models" / "face_detection_yunet_2023mar.onnx"

_YUNET_CACHE: dict = {}
_HAAR_CACHE: dict = {}
_warned_fallback = False

def _get_yunet():
    if not YUNET_MODEL_PATH.exists():
        return None

    pid = os.getpid()
    if pid not in _YUNET_CACHE:
        create_fn = getattr(cv2, "FaceDetectorYN_create", None) or getattr(cv2.FaceDetectorYN, "create", None)
        _YUNET_CACHE[pid] = create_fn(
            str(YUNET_MODEL_PATH), "", (320, 320),
            score_threshold=0.6, nms_threshold=0.3, top_k=50,
        )
    return _YUNET_CACHE[pid]

def _get_haar() -> cv2.CascadeClassifier:
    pid = os.getpid()
    if pid not in _HAAR_CACHE:
        if not hasattr(cv2, "CascadeClassifier"):
            raise RuntimeError(
                "cv2.CascadeClassifier is not available in this OpenCV build. "
                "As of OpenCV 5.0 (June 2026), Haar-cascade detectors were moved "
                "out of the base package into opencv_contrib. This project needs "
                "the OpenCV 4.x line — fix with:\n"
                "    pip uninstall opencv-python opencv-python-headless -y\n"
                "    pip install \"opencv-python-headless<5.0.0\""
            )
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        _HAAR_CACHE[pid] = cv2.CascadeClassifier(cascade_path)
    return _HAAR_CACHE[pid]

def _detect_yunet(image: Image.Image, min_face_size: int) -> Optional[tuple]:
    detector = _get_yunet()
    if detector is None:
        return None

    bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(bgr)
    if faces is None:
        return None

    candidates = [f for f in faces if f[2] >= min_face_size and f[3] >= min_face_size]
    if not candidates:
        return None

    best = max(candidates, key=lambda f: f[2] * f[3])
    x, y, fw, fh = best[0], best[1], best[2], best[3]
    return (max(int(x), 0), max(int(y), 0), int(fw), int(fh))

def _detect_haar(image: Image.Image, min_face_size: int) -> Optional[tuple]:
    global _warned_fallback
    if not _warned_fallback:
        logger.warning(
            "YuNet face model not found - falling back to Haar Cascade (weaker on "
            "off-angle/action photos). Run `python scripts/download_face_model.py` "
            "to fetch it (one-time, ~230KB)."
        )
        _warned_fallback = True

    cascade = _get_haar()
    gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
    faces = cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_face_size, min_face_size),
    )
    if len(faces) == 0:
        return None
    return tuple(max(faces, key=lambda f: f[2] * f[3]))

def detect_largest_face(image: Image.Image, min_face_size: int = 40) -> Optional[tuple]:
    result = _detect_yunet(image, min_face_size)
    if result is not None:
        return result
    if YUNET_MODEL_PATH.exists():
        return None
    return _detect_haar(image, min_face_size)

def crop_to_face(image: Image.Image, margin: float = 0.35, min_face_size: int = 40) -> Image.Image:
    box = detect_largest_face(image, min_face_size=min_face_size)
    if box is None:
        return image

    x, y, w, h = box
    mx, my = int(w * margin), int(h * margin)

    left = max(x - mx, 0)
    top = max(y - my, 0)
    right = min(x + w + mx, image.width)
    bottom = min(y + h + my, image.height)

    return image.crop((left, top, right, bottom))
