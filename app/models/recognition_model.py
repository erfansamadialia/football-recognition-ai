from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import timm
except ImportError as e:
    raise ImportError(
        "This project depends on `timm` for modern backbones. Install with "
        "`pip install timm` (already listed in requirements.txt)."
    ) from e

class PlayerRecognitionModel(nn.Module):
    def __init__(
        self,
        backbone_name: str = "efficientnetv2_rw_s",
        num_classes: int = 10,
        embedding_dim: int = 512,
        dropout: float = 0.3,
        pretrained: bool = True,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim

        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
        feat_dim = self.backbone.num_features

        self.embedding_head = nn.Sequential(
            nn.Linear(feat_dim, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
        )

        self.classifier_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, num_classes),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        embedding = self.embedding_head(feats)
        embedding = F.normalize(embedding, p=2, dim=1)
        return embedding

    def forward(self, x: torch.Tensor):
        embedding = self.forward_features(x)
        logits = self.classifier_head(embedding)
        return logits, embedding

    @torch.no_grad()
    def embed(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        return self.forward_features(x)

def build_model(config: dict, num_classes: int) -> PlayerRecognitionModel:
    m_cfg = config["model"]
    return PlayerRecognitionModel(
        backbone_name=m_cfg["backbone"],
        num_classes=num_classes,
        embedding_dim=m_cfg["embedding_dim"],
        dropout=m_cfg["dropout"],
        pretrained=m_cfg["pretrained"],
    )
