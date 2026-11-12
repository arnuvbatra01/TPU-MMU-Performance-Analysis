"""Byte/word layouts shared with the RTL and firmware (Interface contract).

Words: 64 bits = 8 int8 values, byte i in bits [8i+7:8i] (little-endian).
.mem files: one word per line, 16 hex digits, most significant first.

Every packer has an inverse so round trips can be tested.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

from . import config as C
from .golden import QModel

A = C.ARRAY_DIM


# --------------------------------------------------------------------------
# Words and .mem files
# --------------------------------------------------------------------------
def to_words(b: bytes | bytearray | np.ndarray) -> np.ndarray:
    """Bytes (length a multiple of 8) -> uint64 words, little-endian."""
    raw = bytes(b) if not isinstance(b, np.ndarray) else b.astype(np.uint8).tobytes()
    if len(raw) % C.WORD_BYTES:
        raise ValueError(f"{len(raw)} bytes is not a whole number of words")
    return np.frombuffer(raw, dtype="<u8").astype(np.uint64)


def from_words(words: Iterable[int] | np.ndarray) -> bytes:
    """uint64 words -> little-endian bytes (inverse of to_words)."""
    return np.asarray(list(words) if not isinstance(words, np.ndarray) else words,
                      dtype=np.uint64).astype("<u8").tobytes()


def word_to_int8(word: int) -> np.ndarray:
    return np.frombuffer(int(word).to_bytes(8, "little"), dtype=np.int8).copy()


def int8_to_word(v: np.ndarray) -> int:
    return int.from_bytes(np.asarray(v, dtype=np.int8).tobytes(), "little")


def mem_lines(words: Iterable[int]) -> list[str]:
    return [f"{int(w):016x}" for w in words]


def write_mem(path: Path, words: Iterable[int], header: str | None = None) -> None:
    """Write one %016x word per line.

    No comment lines by default: $readmemh accepts // comments but many simple
    C++/Python readers do not, so the SPEC_VERSION lives in a sidecar instead.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = mem_lines(words)
    if header:
        lines = [f"// {header}"] + lines
    path.write_text("\n".join(lines) + "\n")


def read_mem(path: Path) -> np.ndarray:
    words = []
    for line in Path(path).read_text().splitlines():
        line = line.split("//")[0].strip()
        if line:
            words.append(int(line, 16))
    return np.asarray(words, dtype=np.uint64)


def pad_to(b: bytes, multiple: int = C.DDR_ALIGN) -> bytes:
    return b + bytes((-len(b)) % multiple)


# --------------------------------------------------------------------------
# Weight tiles
# --------------------------------------------------------------------------
def tiles(W: np.ndarray) -> np.ndarray:
    """W int8 [K, N] -> tiles int8 [N/8, K/8, 8, 8], tiles[n, k] = W[8k:8k+8, 8n:8n+8].

    tiles[n, k, r, c] = W[8k+r, 8n+c]: row r feeds array row r (input feature
    8k+r), column c produces output 8n+c.
    """
    K, N = W.shape
    if K % A or N % A:
        raise ValueError(f"W shape {W.shape} not a multiple of {A}")
    return np.ascontiguousarray(
        np.asarray(W, dtype=np.int8).reshape(K // A, A, N // A, A).transpose(2, 0, 1, 3))


def untile(T: np.ndarray) -> np.ndarray:
    """Inverse of tiles()."""
    Nt, Kt, _, _ = T.shape
    return np.ascontiguousarray(T.transpose(1, 2, 0, 3).reshape(Kt * A, Nt * A))


def stream_tiles(q: QModel) -> np.ndarray:
    """All 800 tiles in global stream order t (layer, n outer, k inner): int8 [800, 8, 8].

    t = 98n + k for layer 1, t = 784 + 8n + k for layer 2.
    """
    t1 = tiles(q.W1).reshape(C.L1_TILES, A, A)
    t2 = tiles(q.W2).reshape(C.L2_TILES, A, A)
    return np.concatenate([t1, t2], axis=0)


def tile_index(layer: int, n: int, k: int) -> int:
    if layer == 1:
        return C.K1_TILES * n + k
    return C.L1_TILES + C.K2_TILES * n + k


def tile_coords(t: int) -> tuple[int, int, int]:
    """Global tile index -> (layer, n, k)."""
    if t < C.L1_TILES:
        return 1, t // C.K1_TILES, t % C.K1_TILES
    u = t - C.L1_TILES
    return 2, u // C.K2_TILES, u % C.K2_TILES


def tile_bytes(tile: np.ndarray) -> bytes:
    """One 8x8 tile -> 64 bytes: word r = row r, byte c of word r = tile[r, c]."""
    return np.asarray(tile, dtype=np.int8).tobytes(order="C")


# --------------------------------------------------------------------------
# DDR weight blob
# --------------------------------------------------------------------------
def pack_bias(b: np.ndarray) -> bytes:
    """int32 little-endian. In 64-bit words: word j = bias[2j] low, bias[2j+1] high."""
    return np.asarray(b, dtype="<i4").tobytes()


def pack_blob(q: QModel) -> bytes:
    """51,520-byte DDR weight blob: 800 tiles, then bias1 (64 x i32), bias2 (16 x i32)."""
    blob = stream_tiles(q).tobytes() + pack_bias(q.b1) + pack_bias(q.b2)
    assert len(blob) == C.BLOB_BYTES, len(blob)
    return blob


def unpack_blob(blob: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Inverse of pack_blob -> (W1 [784,64], W2 [64,16], b1 [64], b2 [16])."""
    if len(blob) != C.BLOB_BYTES:
        raise ValueError(f"blob is {len(blob)} B, expected {C.BLOB_BYTES}")
    t = np.frombuffer(blob[:C.BLOB_TILE_BYTES], dtype=np.int8).reshape(C.N_TILES, A, A)
    W1 = untile(t[:C.L1_TILES].reshape(C.N1_TILES, C.K1_TILES, A, A))
    W2 = untile(t[C.L1_TILES:].reshape(C.N2_TILES, C.K2_TILES, A, A))
    b1 = np.frombuffer(blob[C.BLOB_BIAS1_OFF:C.BLOB_BIAS2_OFF], dtype="<i4").astype(np.int32)
    b2 = np.frombuffer(blob[C.BLOB_BIAS2_OFF:C.BLOB_BYTES], dtype="<i4").astype(np.int32)
    return W1, W2, b1, b2


def bias_word_values(words: np.ndarray) -> np.ndarray:
    """4-word bias block (uint64) -> 8 int32 biases (bias[c] = half c%2 of word c//2)."""
    return np.frombuffer(from_words(words), dtype="<i4").astype(np.int64)


# --------------------------------------------------------------------------
# Activations: input batch, hidden buffer and output buffer
# --------------------------------------------------------------------------
def batch_bytes(B: int) -> int:
    """Input batch size in bytes, padded to a multiple of 64 (B=1: 832, B=8: 6,272)."""
    n = C.N_IN * B
    return n + (-n) % C.DDR_ALIGN


def pack_rows(v: np.ndarray, B: int) -> np.ndarray:
    """int8 [B, 8m] -> int8 [m*B, 8] with word (j*B + b) = v[b, 8j:8j+8]."""
    v = np.asarray(v, dtype=np.int8)
    if v.ndim != 2 or v.shape[0] != B or v.shape[1] % A:
        raise ValueError(f"bad shape {v.shape} for B={B}")
    m = v.shape[1] // A
    # .copy(): for B = 1 the reshape is a view, and callers must never alias
    # simulator memories.
    return v.reshape(B, m, A).transpose(1, 0, 2).reshape(m * B, A).copy()


def unpack_rows(words: np.ndarray, B: int) -> np.ndarray:
    """Inverse of pack_rows: int8 [m*B, 8] -> [B, 8m]."""
    w = np.asarray(words, dtype=np.int8)
    m = w.shape[0] // B
    return w.reshape(m, B, A).transpose(1, 0, 2).reshape(B, m * A).copy()


def pack_batch(x: np.ndarray, B: int | None = None) -> bytes:
    """Input batch x int8 [B, 784] -> DDR bytes (word k*B + b = x[b, 8k:8k+8]), 64-B padded."""
    x = np.atleast_2d(np.asarray(x))
    B = x.shape[0] if B is None else B
    if not (1 <= B <= C.MAX_B) or x.shape != (B, C.N_IN):
        raise ValueError(f"x shape {x.shape} invalid for B={B}")
    if x.min() < -128 or x.max() > 127:
        raise ValueError("x values do not fit int8")
    return pad_to(pack_rows(x.astype(np.int8), B).tobytes())


def unpack_batch(b: bytes, B: int) -> np.ndarray:
    """Inverse of pack_batch -> int8 [B, 784]."""
    n = C.N_IN * B
    w = np.frombuffer(bytes(b)[:n], dtype=np.int8).reshape(C.K1_TILES * B, A)
    return unpack_rows(w, B)


def pack_hidden(h: np.ndarray) -> np.ndarray:
    """h int8 [B, 64] -> HBUF words int8 [8B, 8] (word n*B + b = h[b, 8n:8n+8])."""
    return pack_rows(h, np.atleast_2d(h).shape[0])


def unpack_out(out: np.ndarray, B: int) -> np.ndarray:
    """OUT buffer int8 [>=2B, 8] -> logits int8 [B, 16] (word n*B + b = logits[b, 8n:8n+8])."""
    return unpack_rows(np.asarray(out, dtype=np.int8)[:C.N2_TILES * B], B)


def batches(x: np.ndarray, B: int) -> list[np.ndarray]:
    """Split int8 [N, 784] into full batches of B (N must be a multiple of B)."""
    if len(x) % B:
        raise ValueError(f"{len(x)} images is not a multiple of B={B}")
    return [x[i:i + B] for i in range(0, len(x), B)]
