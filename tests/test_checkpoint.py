import torch

from app.models.checkpoint import load_checkpoint, save_checkpoint
from app.models.recognition_model import PlayerRecognitionModel

def _make_model():
    return PlayerRecognitionModel(num_classes=3, embedding_dim=16, pretrained=False)

def test_checkpoint_round_trip(tmp_path):
    model = _make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
    scaler = torch.cuda.amp.GradScaler(enabled=False)

    ckpt_path = tmp_path / "latest.pt"
    save_checkpoint(
        ckpt_path, model, optimizer, scheduler, scaler,
        epoch=3, global_step=150, best_metric=87.5,
        class_names=["A", "B", "C"], config_snapshot={"dummy": True},
    )
    assert ckpt_path.exists()

    new_model = _make_model()
    new_optimizer = torch.optim.AdamW(new_model.parameters(), lr=1e-3)
    new_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(new_optimizer, T_max=10)
    new_scaler = torch.cuda.amp.GradScaler(enabled=False)

    payload = load_checkpoint(ckpt_path, new_model, new_optimizer, new_scheduler, new_scaler)

    assert payload["epoch"] == 3
    assert payload["global_step"] == 150
    assert payload["best_metric"] == 87.5
    assert payload["class_names"] == ["A", "B", "C"]

    for p1, p2 in zip(model.parameters(), new_model.parameters()):
        assert torch.allclose(p1, p2)

def test_checkpoint_write_is_atomic_no_partial_file(tmp_path):
    model = _make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    ckpt_path = tmp_path / "latest.pt"
    save_checkpoint(
        ckpt_path, model, optimizer, None, None,
        epoch=0, global_step=0, best_metric=0.0,
        class_names=["A"], config_snapshot={},
    )

    leftover_tmp_files = list(tmp_path.glob("*.tmp"))
    assert leftover_tmp_files == []
