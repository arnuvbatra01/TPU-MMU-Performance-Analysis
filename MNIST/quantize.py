"""Post-training power-of-two quantization -> artifacts/qmodel.npz + qparams.json.

A value v with exponent f is stored as round(v * 2^f).
  fx = 7 (input), fw = floor(log2(127 / max|W|)) per layer,
  b_int = round(b * 2^(fin + fw)), fh / fo = floor(log2(127 / p)) where p is the
  99.99th percentile of |activation| over 10,000 training images,
  s = fin + fw - fout with 0 <= s <= 31.

Run: python -m MNIST.quantize
"""
from __future__ import annotations

import json
import math

import numpy as np
import torch

from . import config as C
from . import data, golden, train


def weight_exponent(W: np.ndarray) -> int:
    return int(math.floor(math.log2(C.W_QMAX / float(np.abs(W).max()))))


def act_exponent(p: float) -> int:
    return int(math.floor(math.log2(C.ACT_MAX / p)))


def quantize_tensor(v: np.ndarray, f: int, lo: int, hi: int) -> np.ndarray:
    """round(v * 2^f), clipped. np.round (half to even) is fine offline."""
    return np.clip(np.round(v.astype(np.float64) * 2.0 ** f), lo, hi).astype(np.int64)


@torch.no_grad()
def calibrate(model: train.MLP) -> tuple[float, float]:
    """99.99th percentile of |hidden| (post-ReLU, as stored) and |logits|."""
    px, _ = data.load_mnist(train=True)
    rng = np.random.default_rng(C.SEED)
    idx = np.sort(rng.choice(len(px), C.CALIB_IMAGES, replace=False))
    x = data.hw_to_float(data.to_hw(px[idx]))
    h = model.hidden(x)
    logits = model.fc2(h)
    p_h = float(np.percentile(h.abs().numpy(), C.CALIB_PERCENTILE))
    p_o = float(np.percentile(logits.abs().numpy(), C.CALIB_PERCENTILE))
    return p_h, p_o


def build_qmodel(model: train.MLP, fh: int, fo: int) -> golden.QModel:
    W1 = model.fc1.weight.detach().numpy().T            # [784, 64]
    b1 = model.fc1.bias.detach().numpy()
    W2 = model.fc2.weight.detach().numpy().T            # [64, 10]
    b2 = model.fc2.bias.detach().numpy()
    fw1, fw2 = weight_exponent(W1), weight_exponent(W2)

    W1q = quantize_tensor(W1, fw1, -C.W_QMAX, C.W_QMAX)
    W2q = np.zeros((C.N_HID, C.N_OUT_PAD), dtype=np.int64)
    W2q[:, :C.N_CLASSES] = quantize_tensor(W2, fw2, -C.W_QMAX, C.W_QMAX)
    b1q = quantize_tensor(b1, C.FX + fw1, C.INT32_MIN, C.INT32_MAX)
    b2q = np.zeros(C.N_OUT_PAD, dtype=np.int64)
    b2q[:C.N_CLASSES] = quantize_tensor(b2, fh + fw2, C.INT32_MIN, C.INT32_MAX)
    return golden.QModel(W1=W1q, b1=b1q, W2=W2q, b2=b2q,
                         fx=C.FX, fw1=fw1, fw2=fw2, fh=fh, fo=fo)


def int_metrics(q: golden.QModel, x_int: np.ndarray, labels: np.ndarray) -> dict:
    """Accuracy, saturation rates and accumulator ranges of the integer model.

    golden.layer raises OverflowError32 if anything leaves int32 (acceptance 3).
    """
    h_acc, h, logit_acc, logits = golden.mlp(x_int, q)
    lg = logits[:, :C.N_CLASSES]
    pre_bias_max = int(max(np.abs(h_acc).max(), np.abs(logit_acc).max()))
    return {
        "int_acc": float((golden.predict(logits) == labels).mean()),
        "logit_sat": float(((lg == C.ACT_MAX) | (lg == C.ACT_MIN)).mean()),
        "hidden_sat": float((h == C.ACT_MAX).mean()),
        "hidden_zero": float((h == 0).mean()),
        "max_abs_acc": pre_bias_max,
        "h_acc_range": [int(h_acc.min()), int(h_acc.max())],
        "logit_acc_range": [int(logit_acc.min()), int(logit_acc.max())],
    }


def meets_targets(float_acc: float, m: dict) -> bool:
    return (m["int_acc"] >= float_acc - C.TARGET_INT_DROP
            and m["logit_sat"] < C.TARGET_LOGIT_SAT)


def quantize(model: train.MLP, verbose: bool = True) -> tuple[golden.QModel, dict]:
    te_px, te_y = data.load_mnist(train=False)
    x_te = data.to_hw(te_px)
    float_acc = train.evaluate(model, te_px, te_y)
    p_h, p_o = calibrate(model)
    fh0, fo0 = act_exponent(p_h), act_exponent(p_o)

    q = build_qmodel(model, fh0, fo0)
    m = int_metrics(q, x_te, te_y)
    chosen = "percentile"
    if not meets_targets(float_acc, m):
        # Guide fallback 1: fh, fo +/- 1. Choose on TRAINING calibration images
        # (never on the test set), then report test metrics for the winner.
        tr_px, tr_y = data.load_mnist(train=True)
        x_cal, y_cal = data.to_hw(tr_px[:C.CALIB_IMAGES]), tr_y[:C.CALIB_IMAGES]
        best = None
        for dfh in (-1, 0, 1):
            for dfo in (-1, 0, 1):
                try:
                    cand = build_qmodel(model, fh0 + dfh, fo0 + dfo)
                except AssertionError:
                    continue  # shift out of range
                cm = int_metrics(cand, x_cal, y_cal)
                if cm["logit_sat"] >= C.TARGET_LOGIT_SAT:
                    continue
                if best is None or cm["int_acc"] > best[0]:
                    best = (cm["int_acc"], cand, dfh, dfo)
        if best is not None:
            q = best[1]
            m = int_metrics(q, x_te, te_y)
            chosen = f"search fh{best[2]:+d} fo{best[3]:+d}"

    qparams = {
        "spec_version": C.SPEC_VERSION,
        "seed": C.SEED,
        **q.exponents(),
        "calib": {"images": C.CALIB_IMAGES, "percentile": C.CALIB_PERCENTILE,
                  "p_hidden": p_h, "p_logits": p_o, "chosen": chosen,
                  "hidden_stat": "post-ReLU |h| (float model)"},
        "float_acc": float_acc,
        **m,
        "int_minus_float": m["int_acc"] - float_acc,
        "meets_targets": meets_targets(float_acc, m) and float_acc >= C.TARGET_FLOAT_ACC,
        "targets": {"float_acc": C.TARGET_FLOAT_ACC, "int_drop": C.TARGET_INT_DROP,
                    "logit_sat": C.TARGET_LOGIT_SAT},
        "max_abs_W1": int(np.abs(q.W1.astype(int)).max()),
        "max_abs_W2": int(np.abs(q.W2.astype(int)).max()),
        "max_abs_b1": int(np.abs(q.b1.astype(np.int64)).max()),
        "max_abs_b2": int(np.abs(q.b2.astype(np.int64)).max()),
        "n_test": int(len(te_y)),
    }
    if verbose:
        print(f"[quantize] exponents {q.exponents()}  ({chosen})")
        print(f"[quantize] float {float_acc * 100:.2f}%  int {m['int_acc'] * 100:.2f}%  "
              f"logit sat {m['logit_sat'] * 100:.4f}%  hidden sat {m['hidden_sat'] * 100:.4f}%")
    return q, qparams


def save(q: golden.QModel, qparams: dict) -> None:
    q.save(C.QMODEL_PATH)
    C.QPARAMS_PATH.write_text(json.dumps(qparams, indent=2) + "\n")


def main() -> None:
    q, qp = quantize(train.load())
    save(q, qp)
    print(f"[quantize] -> {C.QMODEL_PATH}, {C.QPARAMS_PATH}")
    if not qp["meets_targets"]:
        raise SystemExit("[quantize] accuracy/saturation targets NOT met")


if __name__ == "__main__":
    main()
