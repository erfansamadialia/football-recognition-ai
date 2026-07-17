import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import torch

from app.core.config import get_config, resolve_path
from app.inference.preprocessing import load_image_tensor
from app.models.checkpoint import load_checkpoint
from app.models.recognition_model import build_model

def main():
    config = get_config()

    checkpoint_path = resolve_path(config["inference"]["checkpoint_to_load"])
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    class_names = payload["class_names"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config, num_classes=len(class_names)).to(device)
    load_checkpoint(checkpoint_path, model, map_location=str(device))
    model.eval()

    p_cfg = config.get("preprocessing", {})
    face_crop_settings = {
        "face_crop": p_cfg.get("face_crop", True),
        "face_crop_margin": p_cfg.get("face_crop_margin", 0.35),
        "min_face_size": p_cfg.get("min_face_size", 40),
    }

    train_dir = resolve_path(config["data"]["train_dir"])
    registry_path = resolve_path(config["inference"]["embeddings_registry"])
    registry_path.parent.mkdir(parents=True, exist_ok=True)

    registry = {}
    if registry_path.exists():
        registry = json.loads(registry_path.read_text(encoding="utf-8"))

    for class_name in class_names:
        class_dir = train_dir / class_name
        if not class_dir.exists():
            continue

        image_paths = [p for p in class_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        if not image_paths:
            continue

        embeddings = []
        for path in image_paths:
            tensor = load_image_tensor(
                path.read_bytes(), config["data"]["image_size"], **face_crop_settings
            ).to(device)
            with torch.no_grad():
                emb = model.embed(tensor)[0].cpu().numpy()
            embeddings.append(emb)

        import numpy as np
        centroid = np.mean(embeddings, axis=0)
        centroid = centroid / (np.linalg.norm(centroid) + 1e-8)
        registry[class_name] = centroid.tolist()
        print(f"{class_name}: centroid built from {len(image_paths)} images")

    registry_path.write_text(json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved to {registry_path}")

if __name__ == "__main__":
    main()
