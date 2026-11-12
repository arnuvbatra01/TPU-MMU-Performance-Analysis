"""Shared fixtures. Run from ESE_6800/: `pytest tests/python`.

The trained model is the only slow input; if artifacts/model_fp32.pt or
qmodel.npz are missing they are built once (train ~20 s, quantize ~2 s).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from MNIST import config as C  # noqa: E402


@pytest.fixture(scope="session")
def model():
    from MNIST import train

    if not C.MODEL_FP32_PATH.exists():
        m, info = train.train(verbose=False)
        train.save(m, info)
    return train.load()


@pytest.fixture(scope="session")
def q(model):
    from MNIST import golden, quantize

    if not (C.QMODEL_PATH.exists() and C.QPARAMS_PATH.exists()):
        qm, qp = quantize.quantize(model, verbose=False)
        quantize.save(qm, qp)
    return golden.QModel.load()


@pytest.fixture(scope="session")
def qparams(q):
    from MNIST import golden

    return golden.load_qparams()


@pytest.fixture(scope="session")
def test_set():
    from MNIST import data

    px, y = data.load_mnist(train=False)
    return px, y, data.to_hw(px)


@pytest.fixture(scope="session")
def x64(test_set):
    return test_set[2][:C.N_GOLDEN_IMAGES]


@pytest.fixture(scope="session")
def blob(q):
    from MNIST import layout

    return layout.pack_blob(q)


@pytest.fixture(scope="session")
def rng():
    return np.random.default_rng(C.SEED)
