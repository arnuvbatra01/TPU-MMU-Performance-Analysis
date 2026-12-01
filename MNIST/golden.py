"""Bit-exact integer reference model of the accelerator.

Integer only (numpy int64 internally). This module owns the ONE rounding
helper, `round_shift`, which isasim.py's ACTIVATE calls instead of
re-implementing it.

Hardware output rule for one layer, per output n (s = shift):
    acc_n = sum_k x_k * W[k, n]                  (int32 accumulator, no bias)
    y_n   = clip((acc_n + b_n + 2^(s-1)) >> s, -128, 127)    (no 2^(s-1) if s = 0)
    y_n   = max(0, y_n)                          (layer 1 only, after the clip)
The >> is an arithmetic shift (floor).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import config as C


class OverflowError32(ArithmeticError):
    """An accumulator or pre-shift sum left the int32 range."""


def _check_int32(v: np.ndarray, what: str) -> None:
    if v.size and (v.min() < C.INT32_MIN or v.max() > C.INT32_MAX):
        raise OverflowError32(f"{what} outside int32: [{v.min()}, {v.max()}]")


def round_shift(v: np.ndarray, shift: int) -> np.ndarray:
    """clip((v + 2^(s-1)) >> s, -128, 127) with v = acc + bias, as the hardware does.

    `v` is any integer array; returns int8. Raises if v (or v + rounding term)
    leaves int32, since the hardware adder is 32 bits wide.
    """
    if not (C.SHIFT_MIN <= shift <= C.SHIFT_MAX):
        raise ValueError(f"shift {shift} outside [{C.SHIFT_MIN}, {C.SHIFT_MAX}]")
    v = np.asarray(v, dtype=np.int64)
    if shift > 0:
        v = v + (1 << (shift - 1))
    _check_int32(v, "acc + bias + round")
    y = v >> shift  # numpy >> on signed ints is arithmetic (floor)
    return np.clip(y, C.ACT_MIN, C.ACT_MAX).astype(np.int8)


def layer(x: np.ndarray, W: np.ndarray, b: np.ndarray, shift: int,
          relu: bool) -> tuple[np.ndarray, np.ndarray]:
    """One hardware layer.

    x: int [N, K] (int8 values), W: int [K, Nout] (= linear.weight.T),
    b: int32 [Nout]. Returns (acc int32 [N, Nout] WITHOUT bias, y int8 [N, Nout]).
    """
    x64 = np.asarray(x, dtype=np.int64)
    W64 = np.asarray(W, dtype=np.int64)
    acc = x64 @ W64
    _check_int32(acc, "accumulator")
    y = round_shift(acc + np.asarray(b, dtype=np.int64)[None, :], shift)
    if relu:
        y = np.maximum(y, 0).astype(np.int8)
    return acc.astype(np.int32), y


@dataclass
class QModel:
    """Quantized MLP: integer tensors plus power-of-two exponents and shifts."""
    W1: np.ndarray            # int8 [784, 64]  (= fc1.weight.T)
    b1: np.ndarray            # int32 [64]
    W2: np.ndarray            # int8 [64, 16]   (= fc2.weight.T, columns 10-15 zero)
    b2: np.ndarray            # int32 [16]      (entries 10-15 zero)
    fx: int
    fw1: int
    fw2: int
    fh: int
    fo: int
    s1: int = field(init=False)
    s2: int = field(init=False)

    def __post_init__(self) -> None:
        self.W1 = np.asarray(self.W1, dtype=np.int8)
        self.W2 = np.asarray(self.W2, dtype=np.int8)
        self.b1 = np.asarray(self.b1, dtype=np.int32)
        self.b2 = np.asarray(self.b2, dtype=np.int32)
        assert self.W1.shape == (C.N_IN, C.N_HID), self.W1.shape
        assert self.W2.shape == (C.N_HID, C.N_OUT_PAD), self.W2.shape
        assert self.b1.shape == (C.N_HID,) and self.b2.shape == (C.N_OUT_PAD,)
        assert not self.W2[:, C.N_CLASSES:].any() and not self.b2[C.N_CLASSES:].any()
        self.fx, self.fw1, self.fw2, self.fh, self.fo = (
            int(v) for v in (self.fx, self.fw1, self.fw2, self.fh, self.fo))
        self.s1 = self.fx + self.fw1 - self.fh
        self.s2 = self.fh + self.fw2 - self.fo
        for name, s in (("s1", self.s1), ("s2", self.s2)):
            assert C.SHIFT_MIN <= s <= C.SHIFT_MAX, f"{name} = {s} out of range"

    def exponents(self) -> dict[str, int]:
        return {"fx": self.fx, "fw1": self.fw1, "fw2": self.fw2, "fh": self.fh,
                "fo": self.fo, "s1": self.s1, "s2": self.s2}

    def save(self, path: Path = C.QMODEL_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2,
                 spec_version=C.SPEC_VERSION,
                 **{k: np.int64(v) for k, v in self.exponents().items()})

    @classmethod
    def load(cls, path: Path | None = None) -> "QModel":
        z = np.load(path or C.model_file(C.QMODEL_PATH))
        return cls(W1=z["W1"], b1=z["b1"], W2=z["W2"], b2=z["b2"],
                   fx=int(z["fx"]), fw1=int(z["fw1"]), fw2=int(z["fw2"]),
                   fh=int(z["fh"]), fo=int(z["fo"]))


def mlp(x_int: np.ndarray, q: QModel) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Full integer MLP. x_int: int [N, 784] (0..127).

    Returns h_acc int32 [N, 64], h int8 [N, 64], logit_acc int32 [N, 16],
    logits int8 [N, 16] (padded columns 10-15 are always 0). Accumulators
    exclude the bias, matching the hardware ACC registers.
    """
    x = np.atleast_2d(np.asarray(x_int))
    h_acc, h = layer(x, q.W1, q.b1, q.s1, relu=True)
    logit_acc, logits = layer(h, q.W2, q.b2, q.s2, relu=False)
    return h_acc, h, logit_acc, logits


def predict(logits: np.ndarray) -> np.ndarray:
    """argmax over classes 0-9; ties go to the lowest index (np.argmax does this)."""
    return np.argmax(np.asarray(logits)[:, :C.N_CLASSES], axis=1)


def load_qparams(path: Path | None = None) -> dict:
    return json.loads(Path(path or C.model_file(C.QPARAMS_PATH)).read_text())


__all__ = ["round_shift", "layer", "mlp", "predict", "QModel", "OverflowError32",
           "load_qparams", "asdict"]
