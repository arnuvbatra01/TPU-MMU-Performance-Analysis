"""Regenerate everything end to end, deterministically, on CPU.

    python -m MNIST.build_all            # reuse the float model (artifacts/, else pretrained/)
    python -m MNIST.build_all --retrain  # retrain the float model too (~20 s)
    python -m MNIST.build_all --clean    # delete artifacts/ first, then retrain (full rebuild)

Steps: train -> quantize -> compile + static checks -> isasim vs golden for
every config (B = 1 and 8) -> export -> fake-CSV figures.
"""
from __future__ import annotations

import argparse
import shutil
import time

from . import config as C


def verify_sim(q, n_images: int = C.N_GOLDEN_IMAGES, verbose: bool = True) -> None:
    """isasim == golden bit for bit and DDR bytes == prediction, every config, B in {1, 8}."""
    from . import compiler, data, golden, harness, isasim, layout

    px, _ = data.load_mnist(train=False)
    x = data.to_hw(px[:n_images])
    _, h_ref, _, ref = golden.mlp(x, q)
    blob = layout.pack_blob(q)
    seen = set()
    for cfg in harness.configs():
        for B in sorted({1, C.SWEEP_B, cfg.B}):
            if (cfg.P, cfg.prefetch, B) in seen:
                continue
            seen.add((cfg.P, cfg.prefetch, B))
            c = compiler.compile(cfg.P, cfg.prefetch, B, q)
            v = compiler.check_compiled(c)
            if v:
                raise RuntimeError(f"{cfg.id} B={B}: static check failed: {v[:3]}")
            logits, st = isasim.run(c.preload, c.infer, blob, layout.batches(x, B))
            if not ((logits == ref).all() and (st["h"] == h_ref).all()):
                raise RuntimeError(f"{cfg.id} B={B}: isasim != golden")
            if any(b != c.stats["ddr_bytes_per_batch"] for b in st["ddr_bytes_per_batch"]) \
                    or st["ddr_bytes_preload"] != c.stats["ddr_bytes_preload"]:
                raise RuntimeError(f"{cfg.id} B={B}: simulator DDR bytes != prediction")
    if verbose:
        print(f"[verify] isasim == golden on {n_images} images for {len(seen)} "
              "(P, prefetch, B) programs; DDR bytes match predictions")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--retrain", action="store_true", help="retrain even if a model exists")
    ap.add_argument("--clean", action="store_true", help="delete artifacts/ first, then retrain")
    ap.add_argument("--skip-verify", action="store_true", help="skip the simulator sweep")
    ap.add_argument("--no-figures", action="store_true", help="skip fake-CSV figures")
    a = ap.parse_args(argv)
    t0 = time.time()

    from . import export, golden, harness, quantize, train

    if a.clean and C.ARTIFACTS_DIR.exists():
        shutil.rmtree(C.ARTIFACTS_DIR)
    C.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    if a.retrain or a.clean or not C.model_file(C.MODEL_FP32_PATH).exists():
        model, info = train.train()
        train.save(model, info)
    else:
        print(f"[train] reusing {C.model_file(C.MODEL_FP32_PATH)} (pass --retrain to retrain)")
    model = train.load()

    q, qp = quantize.quantize(model)
    quantize.save(q, qp)
    if not qp["meets_targets"]:
        raise SystemExit("[quantize] accuracy/saturation targets NOT met; see qparams.json")
    q = golden.QModel.load()  # exercise the saved file, exactly what consumers see

    if not a.skip_verify:
        verify_sim(q)
    export.export_all(harness.configs(), q)

    if not a.no_figures:
        rows = harness.fake_results()
        harness.write_csv(rows, C.RESULTS_DIR / "results_fake.csv")
        harness.figures(rows, out_dir=C.FIGURES_DIR / "fake", fake=True)
        print(f"[harness] fake CSV + figures -> {C.FIGURES_DIR / 'fake'}")
    print(f"[build_all] done in {time.time() - t0:.0f}s (SPEC_VERSION {C.SPEC_VERSION})")


if __name__ == "__main__":
    main()
