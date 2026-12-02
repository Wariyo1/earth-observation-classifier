import cv2
import numpy as np
from typing import Tuple


def normalize_tile(tile: np.ndarray, target_size: Tuple[int, int] = (64, 64)) -> np.ndarray:
    """
    Resizes and min-max normalizes a multi-channel satellite image tile (H, W, C)
    into a PyTorch-ready float32 tensor array (C, H, W).
    """
    if tile.ndim != 3:
        raise ValueError(f"Expected 3D tile (H, W, C), got shape {tile.shape}")

    resized = cv2.resize(tile, target_size, interpolation=cv2.INTER_LINEAR)
    resized = resized.astype(np.float32)

    min_val = resized.min(axis=(0, 1), keepdims=True)
    max_val = resized.max(axis=(0, 1), keepdims=True)
    denom = np.where((max_val - min_val) == 0, 1.0, max_val - min_val)

    normalized = (resized - min_val) / denom
    return np.transpose(normalized, (2, 0, 1))


def batch_preprocess(tiles: np.ndarray, target_size: Tuple[int, int] = (64, 64)) -> np.ndarray:
    """Normalizes a batch of N satellite tiles (N, H, W, C) -> (N, C, H, W)."""
    processed = [normalize_tile(tile, target_size) for tile in tiles]
    return np.stack(processed, axis=0)
