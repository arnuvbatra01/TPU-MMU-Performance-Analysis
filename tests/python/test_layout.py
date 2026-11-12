"""Acceptance test 5 (layout round trips) plus byte-level contract checks."""
from __future__ import annotations

import numpy as np
import pytest

from MNIST import config as C
from MNIST import layout


def test_5_blob_round_trip(q, blob):
    assert len(blob) == C.BLOB_BYTES == 51_520
    W1, W2, b1, b2 = layout.unpack_blob(blob)
    assert (W1 == q.W1).all() and (W2 == q.W2).all()
    assert (b1 == q.b1).all() and (b2 == q.b2).all()


def test_5_pack_batch_b1_is_raw_pixels(test_set):
    x = test_set[2][:1]
    b = layout.pack_batch(x, 1)
    assert len(b) == 832
    assert b[:C.N_IN] == x.astype(np.int8).tobytes() and b[C.N_IN:] == bytes(48)
    assert (layout.unpack_batch(b, 1) == x).all()


def test_pack_batch_b8_layout(test_set):
    x = test_set[2][:8]
    b = layout.pack_batch(x, 8)
    assert len(b) == 6272
    w = np.frombuffer(b, np.int8).reshape(-1, 8)
    for k in (0, 1, 50, 97):
        for bi in range(8):
            assert (w[k * 8 + bi] == x[bi, 8 * k:8 * k + 8]).all()
    assert (layout.unpack_batch(b, 8) == x).all()


def test_tile_contract(q, blob):
    """Byte c of word r of tile t = W[8k+r, 8n+c], tiles in stream order."""
    rng = np.random.default_rng(0)
    for t in list(rng.integers(0, C.N_TILES, 40)) + [0, 97, 98, 783, 784, 791, 792, 799]:
        lyr, n, k = layout.tile_coords(int(t))
        assert layout.tile_index(lyr, n, k) == t
        W = q.W1 if lyr == 1 else q.W2
        words = layout.to_words(blob[64 * t:64 * t + 64])
        for r in range(8):
            v = layout.word_to_int8(words[r])
            assert (v == W[8 * k + r, 8 * n:8 * n + 8]).all()
    assert layout.tile_index(1, 1, 0) == 98 and layout.tile_index(2, 1, 0) == 792


def test_word_little_endian():
    b = bytes(range(8))
    w = layout.to_words(b)[0]
    assert int(w) == int.from_bytes(b, "little") == 0x0706050403020100
    assert layout.mem_lines([w]) == ["0706050403020100"]
    assert layout.from_words([w]) == b
    assert layout.int8_to_word(np.array([-1, 0, 0, 0, 0, 0, 0, 0])) == 0xFF


def test_bias_blocks(q, blob):
    """Word j of block n = bias[8n+2j] low half, bias[8n+2j+1] high half."""
    words = layout.to_words(blob[C.BLOB_BIAS1_OFF:])
    assert len(words) == 40  # 320 B -> BIAS1 (32 words) + BIAS2 (8 words)
    for n in range(8):
        for j in range(4):
            w = int(words[4 * n + j])
            lo, hi = np.array([w & 0xFFFFFFFF, w >> 32], dtype=np.uint32).view(np.int32)
            assert lo == q.b1[8 * n + 2 * j] and hi == q.b1[8 * n + 2 * j + 1]
        assert (layout.bias_word_values(words[4 * n:4 * n + 4]) == q.b1[8 * n:8 * n + 8]).all()
    assert (layout.bias_word_values(words[32:36]) == q.b2[:8]).all()


def test_tiles_untile_round_trip(rng):
    W = rng.integers(-127, 128, (64, 16)).astype(np.int8)
    assert (layout.untile(layout.tiles(W)) == W).all()
    with pytest.raises(ValueError):
        layout.tiles(np.zeros((10, 8), np.int8))


def test_mem_round_trip(tmp_path, blob):
    words = layout.to_words(blob)
    p = tmp_path / "w.mem"
    layout.write_mem(p, words)
    assert (layout.read_mem(p) == words).all()
    assert all(len(line) == 16 for line in p.read_text().splitlines())


def test_hidden_and_out_layout(rng):
    B = 3
    h = rng.integers(0, 128, (B, 64)).astype(np.int8)
    w = layout.pack_hidden(h)
    assert (w[2 * B + 1] == h[1, 16:24]).all()  # word n*B + b
    out = rng.integers(-128, 128, (16, 8)).astype(np.int8)
    lg = layout.unpack_out(out, B)
    assert (lg[1, :8] == out[1]).all() and (lg[1, 8:] == out[B + 1]).all()
