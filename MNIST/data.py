"""MNIST loading, the hardware pixel transform (pixel >> 1) and augmentation.

The network is trained on exactly what the hardware sees:
    x_int   = pixel >> 1            (0..127, int8)
    x_float = x_int / 2**FX         (FX = 7)
No mean/std normalization anywhere.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from . import config as C


def load_mnist(train: bool) -> tuple[np.ndarray, np.ndarray]:
    """Return (pixels uint8 [N, 28, 28], labels int64 [N]); downloads on first use."""
    from torchvision.datasets import MNIST  # local import: only needed here

    ds = MNIST(root=str(C.DATA_DIR), train=train, download=True)
    return ds.data.numpy().astype(np.uint8), ds.targets.numpy().astype(np.int64)


def to_hw(pixels: np.ndarray) -> np.ndarray:
    """uint8 pixels [..., 28, 28] -> hardware int8 inputs [..., 784] = pixel >> 1."""
    p = np.asarray(pixels, dtype=np.uint8)
    x = (p >> C.PIXEL_SHIFT).astype(np.int8)
    return x.reshape(*p.shape[:-2], C.N_IN)


def hw_to_float(x_int: np.ndarray | torch.Tensor) -> torch.Tensor:
    """Hardware int inputs -> float32 tensor x_int / 2**FX (exact)."""
    t = torch.as_tensor(np.asarray(x_int), dtype=torch.float32)
    return t / float(1 << C.FX)


def augment(pixels: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Random affine (rotation, shift, scale) on a uint8 batch [N, 28, 28].

    Returns uint8 pixels so the hardware transform (>> 1) can be applied after,
    keeping training inputs on the exact hardware value grid.
    """
    n = pixels.shape[0]
    deg = (torch.rand(n, generator=gen) * 2 - 1) * C.AUG_DEGREES
    lo, hi = C.AUG_SCALE
    scale = lo + torch.rand(n, generator=gen) * (hi - lo)
    shift = (torch.rand(n, 2, generator=gen) * 2 - 1) * C.AUG_SHIFT_PX

    th = deg * math.pi / 180.0
    cos, sin = torch.cos(th) / scale, torch.sin(th) / scale
    # affine_grid maps output coords -> input coords in [-1, 1] units;
    # a shift of s pixels is 2*s/28 in those units (inverse map => minus).
    tx = -2.0 * shift[:, 0] / C.IMG_W
    ty = -2.0 * shift[:, 1] / C.IMG_H
    theta = torch.stack([
        torch.stack([cos, -sin, tx], dim=1),
        torch.stack([sin, cos, ty], dim=1),
    ], dim=1)
    img = pixels.unsqueeze(1).float()
    grid = F.affine_grid(theta, list(img.shape), align_corners=False)
    out = F.grid_sample(img, grid, mode="bilinear", padding_mode="zeros",
                        align_corners=False)
    return out.squeeze(1).round().clamp(0, 255).to(torch.uint8)


def pixels_to_float_input(pixels: torch.Tensor) -> torch.Tensor:
    """uint8 pixels [N, 28, 28] -> float inputs [N, 784] on the hardware grid."""
    x_int = torch.bitwise_right_shift(pixels.to(torch.int16), C.PIXEL_SHIFT)
    return x_int.reshape(pixels.shape[0], C.N_IN).float() / float(1 << C.FX)
