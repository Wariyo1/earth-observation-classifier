import numpy as np
import torch
from src.preprocess import normalize_tile, batch_preprocess
from src.model import LandCoverCNN


def test_normalize_tile_shape_and_bounds():
    raw = np.random.randint(0, 255, size=(128, 128, 4), dtype=np.uint8)
    norm = normalize_tile(raw, target_size=(64, 64))
    assert norm.shape == (4, 64, 64)
    assert norm.dtype == np.float32
    assert 0.0 <= norm.min() <= norm.max() <= 1.0


def test_batch_preprocess_output():
    batch = np.random.rand(10, 80, 80, 4).astype(np.float32)
    out = batch_preprocess(batch, target_size=(64, 64))
    assert out.shape == (10, 4, 64, 64)


def test_cnn_forward_pass():
    model = LandCoverCNN(in_channels=4, num_classes=6)
    dummy_input = torch.randn(4, 4, 64, 64)
    logits = model(dummy_input)
    assert logits.shape == (4, 6)
