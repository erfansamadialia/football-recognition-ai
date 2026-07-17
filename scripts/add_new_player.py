from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from app.core.config import get_config, resolve_path
from app.inference.preprocessing import load_image_tensor
from app.models.checkpoint import load_checkpoint
from app.models.recognition_model import build_model

def parse_args():
    parser = argparse.ArgumentParser(description="Enroll a new player via embeddings (no retraining).")
    parser.add_argument("--name", required=True, help="Player display name, e.g. 'Player Name'.")
    parser.add_argument("--images_dir", required=True, help="Folder containing sample photos of the player.")
    return parser.parse_args()

def main():
    args = parse_args()
    config = get_config()

    checkpoint_path = resolve_path(config["inference"]["checkpoint_to_load"])

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    class_names = payload["class_names"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config, num_classes=len(class_names)).to(device)
    load_checkpoint(checkpoint_path, model, map_location=str(device))
    model.eval()

    image_dir = Path(args.images_dir)
    image_paths = [p for p in image_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    if not image_paths:
        raise FileNotFoundError(f"No images found in {image_dir}")

    p_cfg = config.get("preprocessing", {})
    face_crop_settings = {
        "face_crop": p_cfg.get("face_crop", True),
        "face_crop_margin": p_cfg.get("face_crop_margin", 0.35),
        "min_face_size": p_cfg.get("min_face_size", 40),
    }

    embeddings = []
    for path in image_paths:
        tensor = load_image_tensor(
            path.read_bytes(), config["data"]["image_size"], **face_crop_settings
        ).to(device)
        with torch.no_grad():
            emb = model.embed(tensor)[0].cpu().numpy()
        embeddings.append(emb)

    centroid = np.mean(embeddings, axis=0)
    centroid = centroid / (np.linalg.norm(centroid) + 1e-8)

    registry_path = resolve_path(config["inference"]["embeddings_registry"])
    registry_path.parent.mkdir(parents=True, exist_ok=True)

    registry = {}
    if registry_path.exists():
        registry = json.loads(registry_path.read_text(encoding="utf-8"))

    registry[args.name] = centroid.tolist()
    registry_path.write_text(json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Enrolled '{args.name}' from {len(image_paths)} photos. Registry saved to {registry_path}.")
    print("No retraining needed — the API will recognize this player on the next request.")

if __name__ == "__main__":
    main()
