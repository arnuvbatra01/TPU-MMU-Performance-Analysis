"""Acceptance tests 1-4: accuracy, saturation, overflow, golden vs naive loops."""
from __future__ import annotations

import numpy as np
import pytest

from MNIST import config as C
from MNIST import golden, train


def test_1_float_accuracy(model, test_set):
    px, y, _ = test_set
    acc = train.evaluate(model, px, y)
    assert acc >= C.TARGET_FLOAT_ACC, f"float accuracy {acc:.4f}"


def test_2_integer_accuracy_and_saturation(model, q, test_set, qparams):
    px, y, x = test_set
    float_acc = train.evaluate(model, px, y)
    _, h, _, logits = golden.mlp(x, q)
    int_acc = (golden.predict(logits) == y).mean()
    assert int_acc >= float_acc - C.TARGET_INT_DROP, (int_acc, float_acc)
    lg = logits[:, :C.N_CLASSES]
    sat = ((lg == C.ACT_MAX) | (lg == C.ACT_MIN)).mean()
    assert sat < C.TARGET_LOGIT_SAT, sat
    # qparams.json reports the same numbers
    assert qparams["int_acc"] == pytest.approx(int_acc)
    assert qparams["float_acc"] == pytest.approx(float_acc)
    assert qparams["logit_sat"] == pytest.approx(sat)
    assert qparams["hidden_sat"] == pytest.approx((h == C.ACT_MAX).mean())
    assert qparams["spec_version"] == C.SPEC_VERSION
    for k, v in q.exponents().items():
        assert qparams[k] == v


def test_3_no_int32_overflow(q, test_set):
    x = test_set[2].astype(np.int64)
    acc1 = x @ q.W1.astype(np.int64)
    pre1 = acc1 + q.b1.astype(np.int64) + (1 << (q.s1 - 1) if q.s1 else 0)
    h = golden.mlp(test_set[2], q)[1].astype(np.int64)
    acc2 = h @ q.W2.astype(np.int64)
    pre2 = acc2 + q.b2.astype(np.int64) + (1 << (q.s2 - 1) if q.s2 else 0)
    for v in (acc1, pre1, acc2, pre2):
        assert C.INT32_MIN <= v.min() and v.max() <= C.INT32_MAX
    # The guide's analytic bound also holds
    assert C.N_IN * 128 * 128 + int(np.abs(q.b1.astype(np.int64)).max()) < 2**31


def _naive_layer(x, W, b, s, relu):
    K, N = W.shape
    out_acc, out = [], []
    for n in range(N):
        acc = 0
        for k in range(K):
            acc += int(x[k]) * int(W[k, n])
        v = acc + int(b[n]) + (2 ** (s - 1) if s > 0 else 0)
        y = v // (2 ** s)  # floor division == arithmetic shift
        y = max(-128, min(127, y))
        if relu:
            y = max(0, y)
        out_acc.append(acc)
        out.append(y)
    return out_acc, out


def test_4_golden_matches_naive_loops(q, test_set):
    x = test_set[2][:16]
    h_acc, h, l_acc, logits = golden.mlp(x, q)
    for i in range(16):
        a1, y1 = _naive_layer(x[i], q.W1, q.b1, q.s1, True)
        a2, y2 = _naive_layer(y1, q.W2, q.b2, q.s2, False)
        assert list(h_acc[i]) == a1 and list(h[i]) == y1
        assert list(l_acc[i]) == a2 and list(logits[i]) == y2


@pytest.mark.parametrize("v,s,expect", [
    (0, 0, 0), (5, 0, 5), (200, 0, 127), (-200, 0, -128),
    (3, 1, 2),      # 1.5 -> 2   (half up)
    (-3, 1, -1),    # -1.5 -> -1 (half up, not away from zero)
    (-5, 1, -2),    # -2.5 -> -2
    (6, 2, 2),      # 1.5 -> 2
    (5, 2, 1),      # 1.25 -> 1
    (-6, 2, -1),    # -1.5 -> -1
    (127 * 2048 + 1023, 11, 127), (128 * 2048, 11, 127), (-129 * 2048, 11, -128),
])
def test_round_shift(v, s, expect):
    assert int(golden.round_shift(np.array([v]), s)[0]) == expect


def test_round_shift_rejects_overflow_and_bad_shift():
    with pytest.raises(golden.OverflowError32):
        golden.round_shift(np.array([2**31 - 1]), 1)  # + rounding term overflows
    with pytest.raises(ValueError):
        golden.round_shift(np.array([0]), 32)


def test_relu_applied_after_clip():
    W = np.array([[1]], dtype=np.int8)
    _, y = golden.layer(np.array([[-100]]), W, np.array([-100]), 0, relu=True)
    assert y[0, 0] == 0
    _, y = golden.layer(np.array([[100]]), W, np.array([100]), 0, relu=True)
    assert y[0, 0] == 127


def test_padded_logits_are_zero(q, x64):
    assert not golden.mlp(x64, q)[3][:, C.N_CLASSES:].any()


def test_argmax_ties_go_to_lowest_index():
    lg = np.zeros((1, C.N_OUT_PAD), np.int8)
    lg[0, 3] = lg[0, 7] = 5
    lg[0, 12] = 100  # padding columns never win
    assert golden.predict(lg)[0] == 3
