import torch

from app.models.recognition_model import PlayerRecognitionModel

def test_model_forward_shapes():
    model = PlayerRecognitionModel(
        backbone_name="efficientnetv2_rw_s",
        num_classes=5,
        embedding_dim=64,
        pretrained=False,
    )
    model.eval()
    x = torch.randn(2, 3, 224, 224)

    logits, embedding = model(x)

    assert logits.shape == (2, 5)
    assert embedding.shape == (2, 64)

    norms = embedding.norm(p=2, dim=1)
    assert torch.allclose(norms, torch.ones(2), atol=1e-4)

def test_embed_helper_matches_forward():
    model = PlayerRecognitionModel(num_classes=3, embedding_dim=32, pretrained=False)
    model.eval()
    x = torch.randn(1, 3, 224, 224)

    _, embedding_from_forward = model(x)
    embedding_from_helper = model.embed(x)

    assert torch.allclose(embedding_from_forward, embedding_from_helper, atol=1e-5)
