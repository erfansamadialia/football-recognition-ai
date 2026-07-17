from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from app.core.config import resolve_path
from app.models.checkpoint import load_checkpoint
from app.models.recognition_model import build_model

class PlayerPredictor:
    def __init__(self, config: dict):
        self.config = config
        i_cfg = config["inference"]
        self.confidence_threshold = i_cfg["confidence_threshold"]
        self.similarity_threshold = i_cfg["open_set_similarity_threshold"]
        self.image_size = config["data"]["image_size"]

        p_cfg = config.get("preprocessing", {})
        self.face_crop_settings = {
            "face_crop": p_cfg.get("face_crop", True),
            "face_crop_margin": p_cfg.get("face_crop_margin", 0.35),
            "min_face_size": p_cfg.get("min_face_size", 40),
        }

        checkpoint_path = resolve_path(i_cfg["checkpoint_to_load"])
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"No trained checkpoint found at {checkpoint_path}. Train the model first "
                f"with `python training/train.py`, or point config.yaml's "
                f"inference.checkpoint_to_load at an existing checkpoint."
            )

        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.class_names = payload["class_names"]

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = build_model(config, num_classes=len(self.class_names)).to(self.device)
        load_checkpoint(checkpoint_path, self.model, map_location=str(self.device))
        self.model.eval()

        self.registry_path = resolve_path(i_cfg["embeddings_registry"])
        self.registry: Dict[str, list] = self._load_registry()

    def _load_registry(self) -> Dict[str, list]:
        if Path(self.registry_path).exists():
            with open(self.registry_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    @torch.no_grad()
    def predict(self, image_tensor: torch.Tensor) -> Dict:
        image_tensor = image_tensor.to(self.device)
        logits, embedding = self.model(image_tensor)
        probs = F.softmax(logits, dim=1)[0]
        embedding_np = embedding[0].cpu().numpy()

        top_prob, top_idx = probs.max(dim=0)
        classifier_pred = self.class_names[top_idx.item()]
        classifier_conf = top_prob.item() * 100

        registry_match, registry_score = self._match_registry(embedding_np)

        if registry_match and registry_score >= self.similarity_threshold:
            if registry_score * 100 >= classifier_conf or classifier_conf < self.confidence_threshold:
                return {
                    "player": registry_match,
                    "confidence": round(registry_score * 100, 2),
                    "source": "embedding_registry",
                }

        centroid = self.registry.get(classifier_pred)
        if centroid is not None:
            centroid_score = self._cosine(embedding_np, np.asarray(centroid, dtype="float32"))
            if centroid_score < self.similarity_threshold:
                return {"player": None, "confidence": round(classifier_conf, 2), "source": "classifier"}

        if classifier_conf < self.confidence_threshold:
            return {"player": None, "confidence": round(classifier_conf, 2), "source": "classifier"}

        return {"player": classifier_pred, "confidence": round(classifier_conf, 2), "source": "classifier"}

    def _match_registry(self, embedding: np.ndarray) -> tuple[Optional[str], float]:
        if not self.registry:
            return None, 0.0

        best_name, best_score = None, -1.0
        for name, centroid in self.registry.items():
            score = self._cosine(embedding, np.asarray(centroid, dtype="float32"))
            if score > best_score:
                best_name, best_score = name, score
        return best_name, best_score

    @staticmethod
    def _cosine(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
