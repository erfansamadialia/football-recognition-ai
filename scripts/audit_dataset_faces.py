from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image

from app.core.config import get_config, resolve_path
from app.inference.face_detection import detect_largest_face

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}

def parse_args():
    parser = argparse.ArgumentParser(description="Report face-detection rate per player folder.")
    parser.add_argument("--dirs", nargs="+", default=None, help="Dataset dirs to scan (default: train + val from config.yaml).")
    return parser.parse_args()

def main():
    args = parse_args()
    config = get_config()
    p_cfg = config.get("preprocessing", {})
    min_face_size = p_cfg.get("min_face_size", 40)

    dirs = args.dirs or [config["data"]["train_dir"], config["data"]["val_dir"]]

    grand_total, grand_detected = 0, 0

    for d in dirs:
        base = resolve_path(d)
        if not base.exists():
            print(f"Skipping {base} (not found).")
            continue

        print(f"\n=== {base} ===")
        for player_dir in sorted(p for p in base.iterdir() if p.is_dir()):
            images = [p for p in player_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS]
            if not images:
                continue

            detected = 0
            for img_path in images:
                try:
                    image = Image.open(img_path).convert("RGB")
                except Exception:
                    continue
                if detect_largest_face(image, min_face_size=min_face_size) is not None:
                    detected += 1

            rate = 100 * detected / len(images)
            flag = "  <-- LOW, check these photos" if rate < 70 else ""
            print(f"  {player_dir.name:30s} {detected:4d}/{len(images):<4d} ({rate:5.1f}%){flag}")

            grand_total += len(images)
            grand_detected += detected

    if grand_total:
        overall = 100 * grand_detected / grand_total
        print(f"\nOverall: {grand_detected}/{grand_total} images with a detected face ({overall:.1f}%)")
        print("Images with no detected face fall back to the uncropped original at train/inference time.")

if __name__ == "__main__":
    main()
