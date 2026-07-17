from __future__ import annotations

from pathlib import Path

import torch
from torchvision import datasets, transforms

from app.inference.face_detection import crop_to_face

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

class FaceCropTransform:

    def __init__(self, margin: float = 0.35, min_face_size: int = 40):
        self.margin = margin
        self.min_face_size = min_face_size

    def __call__(self, image):
        return crop_to_face(image, margin=self.margin, min_face_size=self.min_face_size)

def build_transforms(
    image_size: int,
    train: bool,
    face_crop: bool = True,
    face_crop_margin: float = 0.35,
    min_face_size: int = 40,
) -> transforms.Compose:
    steps = []
    if face_crop:
        steps.append(FaceCropTransform(margin=face_crop_margin, min_face_size=min_face_size))

    if train:
        steps += [
            transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.02),
            transforms.RandomRotation(degrees=12),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.15),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            transforms.RandomErasing(p=0.15),
        ]
    else:
        steps += [
            transforms.Resize(int(image_size * 1.14)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    return transforms.Compose(steps)

def _face_crop_settings(config: dict) -> dict:
    p_cfg = config.get("preprocessing", {})
    return {
        "face_crop": p_cfg.get("face_crop", True),
        "face_crop_margin": p_cfg.get("face_crop_margin", 0.35),
        "min_face_size": p_cfg.get("min_face_size", 40),
    }

def build_dataloaders(config: dict):
    from app.core.config import resolve_path

    d_cfg = config["data"]
    fc_cfg = _face_crop_settings(config)
    train_dir = resolve_path(d_cfg["train_dir"])
    val_dir = resolve_path(d_cfg["val_dir"])

    for d in (train_dir, val_dir):
        if not Path(d).exists() or not any(Path(d).iterdir()):
            raise FileNotFoundError(
                f"Expected a populated dataset directory at {d} "
                f"(one subfolder per player, containing that player's images). "
                f"See README.md > 'Preparing your dataset'."
            )

    train_ds = datasets.ImageFolder(
        str(train_dir), transform=build_transforms(d_cfg["image_size"], train=True, **fc_cfg)
    )
    val_ds = datasets.ImageFolder(
        str(val_dir), transform=build_transforms(d_cfg["image_size"], train=False, **fc_cfg)
    )

    use_cuda = torch.cuda.is_available()
    num_workers = d_cfg["num_workers"]

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=d_cfg["batch_size"], shuffle=True,
        num_workers=num_workers, pin_memory=use_cuda, drop_last=True,
        persistent_workers=num_workers > 0,
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=d_cfg["batch_size"], shuffle=False,
        num_workers=num_workers, pin_memory=use_cuda,
        persistent_workers=num_workers > 0,
    )

    class_names = train_ds.classes
    return train_loader, val_loader, class_names
