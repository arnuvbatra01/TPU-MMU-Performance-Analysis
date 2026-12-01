"""Float training of the 784 -> 64 -> 10 MLP on CPU -> artifacts/model_fp32.pt.

Run: python -m MNIST.train
"""
from __future__ import annotations

import argparse
import random
import time

import numpy as np
import torch
from torch import nn

from . import config as C
from . import data


class MLP(nn.Module):
    """784 -> 64 (ReLU) -> 10. No normalization layers, no softmax at inference."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(C.N_IN, C.N_HID)
        self.fc2 = nn.Linear(C.N_HID, C.N_CLASSES)

    def hidden(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.fc1(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.hidden(x))


def seed_everything(seed: int = C.SEED) -> torch.Generator:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    return torch.Generator().manual_seed(seed)


@torch.no_grad()
def evaluate(model: MLP, pixels: np.ndarray, labels: np.ndarray) -> float:
    """Accuracy on clean images with the exact hardware input transform."""
    model.eval()
    correct = 0
    for i in range(0, len(pixels), C.EVAL_BATCH):
        x = data.hw_to_float(data.to_hw(pixels[i:i + C.EVAL_BATCH]))
        pred = model(x).argmax(dim=1).numpy()
        correct += int((pred == labels[i:i + C.EVAL_BATCH]).sum())
    return correct / len(pixels)


def train(epochs: int = C.EPOCHS, verbose: bool = True) -> tuple[MLP, dict]:
    gen = seed_everything()
    model = MLP()
    tr_px, tr_y = data.load_mnist(train=True)
    te_px, te_y = data.load_mnist(train=False)
    tr_px_t = torch.from_numpy(tr_px)
    tr_y_t = torch.from_numpy(tr_y)

    opt = torch.optim.Adam(model.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        perm = torch.randperm(len(tr_px_t), generator=gen)
        total = 0.0
        for i in range(0, len(perm), C.BATCH_SIZE):
            idx = perm[i:i + C.BATCH_SIZE]
            px = data.augment(tr_px_t[idx], gen)
            x = data.pixels_to_float_input(px)
            loss = loss_fn(model(x), tr_y_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        acc = evaluate(model, te_px, te_y)
        history.append({"epoch": ep + 1, "loss": total / len(perm), "test_acc": acc})
        if verbose:
            print(f"[train] epoch {ep + 1:2d}/{epochs} loss {total / len(perm):.4f} "
                  f"test acc {acc * 100:.2f}% ({time.time() - t0:.1f}s)", flush=True)
    info = {"float_acc": evaluate(model, te_px, te_y), "history": history}
    return model, info


def save(model: MLP, info: dict) -> None:
    C.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "info": info,
                "spec_version": C.SPEC_VERSION, "seed": C.SEED}, C.MODEL_FP32_PATH)


def load() -> MLP:
    ckpt = torch.load(C.model_file(C.MODEL_FP32_PATH), map_location="cpu", weights_only=False)
    model = MLP()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    args = ap.parse_args()
    model, info = train(args.epochs)
    save(model, info)
    print(f"[train] float accuracy {info['float_acc'] * 100:.2f}% -> {C.MODEL_FP32_PATH}")


if __name__ == "__main__":
    main()
