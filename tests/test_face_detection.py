import numpy as np
from PIL import Image

from app.inference.face_detection import crop_to_face, detect_largest_face

def _blank_image(size=(300, 300), color=(128, 128, 128)) -> Image.Image:
    return Image.new("RGB", size, color)

def test_no_face_falls_back_to_original_image():
    image = _blank_image()
    result = crop_to_face(image)

    assert result.size == image.size
    assert np.array(result).shape == np.array(image).shape

def test_detect_largest_face_returns_none_on_blank_image():
    image = _blank_image()
    assert detect_largest_face(image) is None

def test_crop_to_face_returns_pil_image():
    image = _blank_image()
    result = crop_to_face(image, margin=0.35)
    assert isinstance(result, Image.Image)
