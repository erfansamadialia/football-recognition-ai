from __future__ import annotations

import io

import torch
from PIL import Image

from training.dataset import build_transforms

def load_image_tensor(
    image_bytes: bytes,
    image_size: int,
    face_crop: bool = True,
    face_crop_margin: float = 0.35,
    min_face_size: int = 40,
) -> torch.Tensor:
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as e:
        raise ValueError("invalid_image") from e

    transform = build_transforms(
        image_size, train=False,
        face_crop=face_crop, face_crop_margin=face_crop_margin, min_face_size=min_face_size,
    )
    tensor = transform(image)
    return tensor.unsqueeze(0)
