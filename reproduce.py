#!/usr/bin/env python3
"""Check this project's results without the board.

    python reproduce.py              # every check (needs Verilator 5+, g++ and make)
    python reproduce.py --no-rtl     # only the checks that need just Python
    python reproduce.py --out DIR    # where the regenerated results go

On any OS, Docker has everything installed: see README.MD.

  [1] Golden model   the shipped weights classify the MNIST test set with the
                     expected accuracy, the same as the board measured
  [2] RTL            the Verilog TPU, simulated, matches the golden model bit
                     for bit (demo config, 16 images)
  [3] Sweep          all 95 rows measured on the board (19 configs x 5 DDR
                     throttles), simulated and compared with the board: logits
                     bit-exact, DDR bytes and compute/stall cycles equal, total
                     cycles within 0.05 %. One batch per row: the cycle counts
                     do not depend on the image data
  [4] Analysis       the tables and figures, regenerated from the board's data;
                     summary.md must equal the one in analysis/

Exits with 0 only if no check failed.
"""
from __future__ import annotations

import argparse
import platform
import sys
import time
from pathlib import Path

import numpy as np

from MNIST import compiler, data, golden, harness, layout, rtlsim
from MNIST import config as C

BOARD_CSV = C.REPO_ROOT / "analysis" / "data" / "results.csv"
SUMMARY = C.REPO_ROOT / "analysis" / "summary.md"

TEST_CORRECT = 9727        # golden model on all 10,000 test images
DEMO_IMAGES = 16
SIM_TIMEOUT_S = 120        # per simulation; each takes about a second or less
CYCLE_TOL = 0.0005         # total cycles, board vs RTL; the DMA's latency is the difference
EXACT = ("cycles_active", "cycles_wstall", "cycles_wload", "ddr_bytes")


def say(text: str = "") -> None:
    print(f"      {text}", flush=True)


def expect(ok: bool, what: str) -> None:
    if not ok:
        raise AssertionError(what)


def check_golden(q: golden.QModel, x: np.ndarray, y: np.ndarray, board: list[dict]) -> None:
    ok = golden.predict(golden.mlp(x, q)[3]) == y
    first, total = int(ok[:C.N_INPUT_IMAGES].sum()), int(ok.sum())
    measured = sorted({r["correct"] for r in board})
    say(f"first {C.N_INPUT_IMAGES:,} images: {first} correct (board: {measured})")
    say(f"all {len(y):,} images: {total} correct ({total / len(y):.2%})")
    expect(measured == [first], "the board's accuracy differs from the golden model's")
    expect(total == TEST_CORRECT, f"expected {TEST_CORRECT} correct")
    expect(not any(r["bitexact_fail"] for r in board), "a board row was not bit-exact")


def simulate(cfg: C.SweepConfig, throttle: int, n: int, q: golden.QModel, blob: bytes,
             x: np.ndarray, y: np.ndarray) -> dict:
    """Run n images of one config on the RTL; returns a harness CSV row."""
    c = compiler.compile(cfg.P, cfg.prefetch, cfg.B, q)
    logits, stats = rtlsim.run(c.preload, c.infer, blob, layout.batches(x[:n], cfg.B),
                               throttle=throttle, timeout_s=SIM_TIMEOUT_S)
    return rtlsim.csv_row(cfg, throttle, stats, logits, golden.mlp(x[:n], q)[3], y)


def check_rtl(q: golden.QModel, blob: bytes, x: np.ndarray, y: np.ndarray) -> None:
    row = simulate(C.DEMO_CONFIG, 1, DEMO_IMAGES, q, blob, x, y)
    say(f"{DEMO_IMAGES - row['bitexact_fail']}/{DEMO_IMAGES} images bit-exact, "
        f"{row['correct']}/{DEMO_IMAGES} classified correctly")
    expect(row["bitexact_fail"] == 0, "the RTL's logits differ from the golden model's")


def speedups(rows: dict[tuple[str, int], dict]) -> dict[str, list[float]]:
    """The two headline results, from cycles per image."""
    def cyc(P: int, prefetch: bool, n: int) -> float:
        r = rows[C.SweepConfig(P, prefetch, C.SWEEP_B).id, n]
        return r["cycles_total"] / r["n_images"]

    return {"Pinning all weights (prefetch on)":
                [cyc(0, True, n) / cyc(C.N_TILES, True, n) for n in C.THROTTLES],
            "Prefetch (nothing pinned)":
                [cyc(0, False, n) / cyc(0, True, n) for n in C.THROTTLES]}


def check_sweep(q: golden.QModel, blob: bytes, x: np.ndarray, y: np.ndarray,
                board_rows: list[dict], out: Path) -> None:
    board = {(r["cfg_id"], r["throttle"]): r for r in board_rows}
    want = [(cfg, n) for n in C.THROTTLES for cfg in harness.configs()]
    expect(len(board_rows) == len(want) and set(board) == {(c.id, n) for c, n in want},
           f"{BOARD_CSV.name} does not hold each of the {len(want)} sweep rows once")

    sim: dict[tuple[str, int], dict] = {}
    problems: list[str] = []
    worst = 0.0
    for n in C.THROTTLES:
        for cfg in harness.configs():
            row = sim[cfg.id, n] = simulate(cfg, n, cfg.B, q, blob, x, y)
            meas = board[cfg.id, n]
            runs = meas["n_images"] // meas["B"]   # the board's counters cover every batch
            gap = abs(meas["cycles_total"] / runs / row["cycles_total"] - 1)
            worst = max(worst, gap)
            where = f"{cfg.id} N={n}"
            if row["bitexact_fail"]:
                problems.append(f"{where}: logits differ from the golden model's")
            problems += [f"{where}: {k} is {row[k]}, board measured {meas[k] / runs:g}"
                         for k in EXACT if meas[k] != row[k] * runs]
            if gap > CYCLE_TOL:
                problems.append(f"{where}: total cycles differ by {gap:.3%}")
        say(f"throttle N={n:<2d}: {len(harness.configs())} configs simulated")
    harness.write_csv(list(sim.values()), out / "rtl_sim.csv")

    for p in problems[:10]:
        say(p)
    say(f"{len(sim)} rows compared; largest difference in total cycles: {worst:.3%}")
    say()
    say(f"{'Speedup':<42s}" + "".join(f"{f'N={n}':>8s}" for n in C.THROTTLES))
    on_board, on_rtl = speedups(board), speedups(sim)
    for name in on_board:
        for who, vals in (("board", on_board[name]), ("RTL", on_rtl[name])):
            say(f"{name + ', ' + who:<42s}" + "".join(f"{f'{v:.2f}x':>8s}" for v in vals))
    expect(not problems, f"{len(problems)} difference(s) between the RTL and the board")


def check_analysis(out: Path) -> None:
    from analysis import plot_sweep

    plot_sweep.main(["--out", str(out)])
    same = (out / "summary.md").read_text() == SUMMARY.read_text()
    say(f"summary.md {'equals' if same else 'DIFFERS from'} analysis/summary.md")
    expect(same, "the regenerated tables differ")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-rtl", action="store_true", help="skip the RTL simulation ([2] and [3])")
    ap.add_argument("--out", type=Path, default=C.REPO_ROOT / "reproduce_out",
                    help="where the regenerated results go (default: reproduce_out/)")
    a = ap.parse_args(argv)
    out = a.out.resolve()
    if out == SUMMARY.parent:
        ap.error("--out would overwrite the results in analysis/; pick another folder")
    if not a.no_rtl and not rtlsim.available():
        ap.error("the RTL checks need Verilator 5 or later. Use Docker (see README.MD), "
                 "or pass --no-rtl to skip them")
    out.mkdir(parents=True, exist_ok=True)

    ver = rtlsim.verilator_version()
    print(f"Python {platform.python_version()}, numpy {np.__version__}, Verilator "
          f"{'%d.%03d' % ver if ver else 'not installed'}, {platform.system()} {platform.machine()}")

    # Always the shipped model, even if another one was trained in artifacts/.
    q = golden.QModel.load(C.PRETRAINED_DIR / C.QMODEL_PATH.name)
    blob = layout.pack_blob(q)
    px, y = data.load_mnist(train=False)
    x = data.to_hw(px)
    board = harness.read_csv(BOARD_CSV)

    checks = [
        ("Golden model on the MNIST test set", False, lambda: check_golden(q, x, y, board)),
        ("RTL simulation against the golden model", True, lambda: check_rtl(q, blob, x, y)),
        ("RTL simulation against the board's sweep", True,
         lambda: check_sweep(q, blob, x, y, board, out)),
        ("Tables and figures from the board's data", False, lambda: check_analysis(out)),
    ]
    results = []
    for i, (title, needs_rtl, fn) in enumerate(checks, 1):
        print(f"\n[{i}/{len(checks)}] {title}", flush=True)
        t0 = time.time()
        if needs_rtl and a.no_rtl:
            status = "SKIP"
        else:
            try:
                fn()
                status = "PASS"
            except Exception as e:  # report it, then still run the other checks
                say(f"{type(e).__name__}: {e}")
                status = "FAIL"
        say(f"{status} ({time.time() - t0:.1f} s)")
        results.append((status, title))

    print("\nSummary")
    for status, title in results:
        say(f"{status}  {title}")
    say(f"Results are in {out}")
    failed = sum(s == "FAIL" for s, _ in results)
    skipped = sum(s == "SKIP" for s, _ in results)
    if failed:
        print(f"\n{failed} CHECK(S) FAILED")
    elif skipped:
        print(f"\nNO FAILURES, BUT {skipped} CHECK(S) SKIPPED")
    else:
        print("\nALL CHECKS PASSED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
