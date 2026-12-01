"""MNIST loading, the hardware pixel transform (pixel >> 1) and augmentation.

The network is trained on exactly what the hardware sees:
    x_int   = pixel >> 1            (0..127, int8)
    x_float = x_int / 2**FX         (FX = 7)
No mean/std normalization anywhere.

Only training needs torch and torchvision. The test set is read with numpy, so
the golden model and the RTL simulation run without them.
`python -m MNIST.data` downloads the test set (1.7 MB).
"""
from __future__ import annotations

import gzip
import hashlib
import math
import urllib.request
from typing import TYPE_CHECKING

import numpy as np

from . import config as C

if TYPE_CHECKING:
    import torch

MNIST_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"  # the mirror torchvision uses
RAW_DIR = C.DATA_DIR / "MNIST" / "raw"                        # where torchvision puts the files
TEST_IMAGES = "t10k-images-idx3-ubyte.gz"
TEST_LABELS = "t10k-labels-idx1-ubyte.gz"
SHA256 = {
    TEST_IMAGES: "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    TEST_LABELS: "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}


def _test_file(name: str) -> bytes:
    """Unzipped contents of a test-set file; downloads it if missing, always checks its SHA-256."""
    path = RAW_DIR / name
    have = path.exists()
    if have:
        blob = path.read_bytes()
    else:
        with urllib.request.urlopen(MNIST_URL + name, timeout=60) as r:
            blob = r.read()
    if hashlib.sha256(blob).hexdigest() != SHA256[name]:
        raise RuntimeError(f"{path if have else MNIST_URL + name}: wrong SHA-256"
                           + ("; delete the file and try again" if have else ""))
    if not have:
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        path.write_bytes(blob)
    return gzip.decompress(blob)


def load_mnist(train: bool) -> tuple[np.ndarray, np.ndarray]:
    """Return (pixels uint8 [N, 28, 28], labels int64 [N]); downloads on first use."""
    if not train:
        px = np.frombuffer(_test_file(TEST_IMAGES), np.uint8, offset=16)
        y = np.frombuffer(_test_file(TEST_LABELS), np.uint8, offset=8)
        return px.reshape(-1, C.IMG_H, C.IMG_W).copy(), y.astype(np.int64)

    from torchvision.datasets import MNIST  # local import: only needed for training

    ds = MNIST(root=str(C.DATA_DIR), train=True, download=True)
    return ds.data.numpy().astype(np.uint8), ds.targets.numpy().astype(np.int64)


def to_hw(pixels: np.ndarray) -> np.ndarray:
    """uint8 pixels [..., 28, 28] -> hardware int8 inputs [..., 784] = pixel >> 1."""
    p = np.asarray(pixels, dtype=np.uint8)
    x = (p >> C.PIXEL_SHIFT).astype(np.int8)
    return x.reshape(*p.shape[:-2], C.N_IN)


def hw_to_float(x_int: np.ndarray | torch.Tensor) -> torch.Tensor:
    """Hardware int inputs -> float32 tensor x_int / 2**FX (exact)."""
    import torch

    t = torch.as_tensor(np.asarray(x_int), dtype=torch.float32)
    return t / float(1 << C.FX)


def augment(pixels: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Random affine (rotation, shift, scale) on a uint8 batch [N, 28, 28].

    Returns uint8 pixels so the hardware transform (>> 1) can be applied after,
    keeping training inputs on the exact hardware value grid.
    """
    import torch
    import torch.nn.functional as F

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
    import torch

    x_int = torch.bitwise_right_shift(pixels.to(torch.int16), C.PIXEL_SHIFT)
    return x_int.reshape(pixels.shape[0], C.N_IN).float() / float(1 << C.FX)


if __name__ == "__main__":
    print(f"[data] MNIST test set: {len(load_mnist(train=False)[0])} images in {RAW_DIR}")
