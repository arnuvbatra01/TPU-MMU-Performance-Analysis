"""Experiment harness: sweep configs, UART capture, CSV and the report figures.

  python -m MNIST.harness configs
  python -m MNIST.harness capture --port /dev/ttyUSB1 [--baud 115200]
  python -m MNIST.harness fake                     # perfmodel CSV, before the board works
  python -m MNIST.harness figures [--csv results/results.csv] [--fclk 90.909e6] [--throttle 4]

Board output: lines starting with "CSV," (columns = config.CSV_COLUMNS, no
header needed) until a line "DONE". Everything else is kept in the raw log.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
import warnings
from pathlib import Path
from typing import Iterable

from . import config as C


# --------------------------------------------------------------------------
# Configurations
# --------------------------------------------------------------------------
def configs(include_demo: bool = True) -> list[C.SweepConfig]:
    """P in {0, 100, ..., 800} x prefetch {on, off} at B = 8, plus the demo config."""
    cfgs = [C.SweepConfig(P, pf, C.SWEEP_B) for P in C.SWEEP_P for pf in C.SWEEP_PREFETCH]
    if include_demo:
        cfgs.append(C.DEMO_CONFIG)
    return cfgs


# --------------------------------------------------------------------------
# CSV
# --------------------------------------------------------------------------
INT_COLS = [c for c in C.CSV_COLUMNS if c != "cfg_id"]


def parse_row(fields: list[str]) -> dict:
    if len(fields) != len(C.CSV_COLUMNS):
        raise ValueError(f"expected {len(C.CSV_COLUMNS)} columns, got {len(fields)}: {fields}")
    row = dict(zip(C.CSV_COLUMNS, (f.strip() for f in fields)))
    for k in INT_COLS:
        row[k] = int(row[k], 0)
    return row


def parse_lines(lines: Iterable[str]) -> tuple[list[dict], bool]:
    """Board log lines -> (rows, saw_done). Ignores non-CSV lines and a header row."""
    rows, done = [], False
    for line in lines:
        line = line.strip()
        if line == C.CSV_DONE:
            done = True
            break
        if not line.startswith(C.CSV_PREFIX):
            continue
        fields = line[len(C.CSV_PREFIX):].split(",")
        if fields and fields[0].strip() == "cfg_id":
            continue  # header
        rows.append(parse_row(fields))
    return rows, done


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=C.CSV_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in C.CSV_COLUMNS})


def read_csv(path: Path) -> list[dict]:
    with Path(path).open(newline="") as f:
        return [parse_row([r[c] for c in C.CSV_COLUMNS]) for r in csv.DictReader(f)]


def capture(port: str = C.DEFAULT_PORT, baud: int = C.DEFAULT_BAUD,
            out_dir: Path = C.RESULTS_DIR, timeout_s: float = 3600.0) -> list[dict]:
    """Read the board's sweep output over UART until DONE; save CSV and raw log."""
    import serial  # pyserial

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path, csv_path = out_dir / "results_raw.log", out_dir / "results.csv"
    lines: list[str] = []
    deadline = time.monotonic() + timeout_s
    with serial.Serial(port, baud, timeout=1.0) as ser, raw_path.open("w") as raw:
        while time.monotonic() < deadline:
            line = ser.readline().decode("ascii", errors="replace")
            if not line:
                continue
            raw.write(line)
            raw.flush()
            lines.append(line)
            if line.strip().startswith(C.CSV_PREFIX):
                print(line.strip(), flush=True)
            if line.strip() == C.CSV_DONE:
                break
    rows, done = parse_lines(lines)
    if not done:
        warnings.warn(f"no {C.CSV_DONE} line before timeout; saving {len(rows)} rows")
    write_csv(rows, csv_path)
    print(f"[harness] {len(rows)} rows -> {csv_path} (raw log {raw_path})")
    return rows


# --------------------------------------------------------------------------
# Fake results from the performance model
# --------------------------------------------------------------------------
def fake_results(n_images: int = C.N_INPUT_IMAGES) -> list[dict]:
    """One row per (throttle, sweep config) predicted by perfmodel; bit exact by construction."""
    from . import compiler, data, golden, perfmodel

    q = golden.QModel.load()
    px, y = data.load_mnist(train=False)
    correct = int((golden.predict(golden.mlp(data.to_hw(px[:n_images]), q)[3])
                   == y[:n_images]).sum())
    rows = []
    for thr in C.THROTTLES:
        for cfg in configs(include_demo=False):
            c = compiler.compile(cfg.P, cfg.prefetch, cfg.B, q)
            nb = n_images // cfg.B
            pc = perfmodel.predict_config(c.infer, thr, nb)
            rows.append({"cfg_id": cfg.id, "P": cfg.P, "prefetch": int(cfg.prefetch),
                         "B": cfg.B, "throttle": thr, "n_images": nb * cfg.B,
                         "correct": correct, "bitexact_fail": 0, **pc,
                         "ddr_bytes": c.stats["ddr_bytes_per_batch"] * nb})
    return rows


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def predicted_ddr_bytes(row: dict) -> int:
    from . import compiler

    return compiler.predicted_ddr_bytes(row["P"], row["B"]) * (row["n_images"] // row["B"])


def _style(plt) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 8, "axes.titlesize": 9,
        "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.edgecolor": C.FIG_MUTED, "axes.labelcolor": C.FIG_TEXT,
        "xtick.color": C.FIG_MUTED, "ytick.color": C.FIG_MUTED, "text.color": C.FIG_TEXT,
        "axes.grid": True, "grid.color": C.FIG_GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "lines.linewidth": 1.5, "lines.markersize": 4, "legend.frameon": False,
        "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42,
    })


def _save(fig, out_dir: Path, name: str, note: str = "") -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if note:
        fig.text(0.0, 1.0, note.upper(), fontsize=6.5, color=C.FIG_SERIES[7],
                 ha="left", va="bottom", fontweight="bold")
    paths = [out_dir / f"{name}.png", out_dir / f"{name}.pdf"]
    for p in paths:
        fig.savefig(p)
    return paths


def figures(rows: list[dict], f_clk: float = C.F_CLK_HZ, out_dir: Path = C.FIGURES_DIR,
            throttle: int | None = None, fake: bool = False) -> list[Path]:
    """Draw the four report figures (PNG + PDF). Returns the written paths."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    _style(plt)
    note = "Model prediction (matches RTL simulation), not measured." if fake else ""
    bad = [r for r in rows if r["bitexact_fail"] > 0]
    if bad:
        warnings.warn("excluded from figures 1-3 (bitexact_fail > 0): "
                      + ", ".join(f"{r['cfg_id']}@N={r['throttle']}" for r in bad))
    good = [r for r in rows if r["bitexact_fail"] == 0 and r["cycles_total"] > 0]
    throttles = sorted({r["throttle"] for r in rows})
    color = {thr: C.FIG_SERIES[i] for i, thr in enumerate(sorted(C.THROTTLES))}
    for thr in throttles:
        color.setdefault(thr, C.FIG_MUTED)
    written: list[Path] = []

    def ips(r: dict) -> float:
        return r["n_images"] * f_clk / r["cycles_total"]

    # 1. Throughput vs pinned fraction -------------------------------------
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for thr in throttles:
        for pf, ls in ((1, "-"), (0, "--")):
            pts = sorted((r["P"] / C.N_TILES, ips(r)) for r in good
                         if r["throttle"] == thr and r["prefetch"] == pf)
            if pts:
                ax.plot(*zip(*pts), ls=ls, color=color[thr], marker="o" if pf else None,
                        markersize=3)
    ax.set_xlabel("Pinned fraction P / 800")
    ax.set_ylabel("Throughput (inferences / s)")
    ax.set_title("Throughput vs pinned capacity", loc="left")
    ax.set_ylim(bottom=0)
    handles = [Line2D([], [], color=color[t], label=f"N = {t}") for t in throttles]
    handles += [Line2D([], [], color=C.FIG_MUTED, ls="-", label="prefetch on"),
                Line2D([], [], color=C.FIG_MUTED, ls="--", label="prefetch off")]
    ax.legend(handles=handles, title="DDR throttle (one beat per N cycles)", ncol=4,
              loc="upper center", bbox_to_anchor=(0.5, -0.22), title_fontsize=7)
    written += _save(fig, out_dir, "fig1_throughput", note)
    plt.close(fig)

    # 2. Stacked cycle breakdown -------------------------------------------
    thr2 = throttle if throttle is not None else (4 if 4 in throttles else throttles[-1])
    sel = [r for P in (0, 400, 800) for pf in (1, 0) for r in good
           if r["P"] == P and r["prefetch"] == pf and r["throttle"] == thr2]
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    parts = [("cycles_active", "Active"), ("cycles_wstall", "Weight stall"),
             ("cycles_dmawait", "DMA wait"), (None, "Other")]
    labels = [f"P={r['P']}\n{'pf on' if r['prefetch'] else 'pf off'}" for r in sel]
    bottoms = [0.0] * len(sel)
    for i, (key, name) in enumerate(parts):
        vals = []
        for r in sel:
            per_img = r["n_images"]
            if key is None:
                v = r["cycles_total"] - r["cycles_active"] - r["cycles_wstall"] - r["cycles_dmawait"]
            else:
                v = r[key]
            vals.append(max(v, 0) / per_img)
        ax.bar(range(len(sel)), vals, bottom=bottoms, width=0.65, label=name,
               color=C.FIG_SERIES[i] if key else "#c3c2b7", edgecolor="white", linewidth=1.0)
        bottoms = [b + v for b, v in zip(bottoms, vals)]
    ax.set_xticks(range(len(sel)), labels)
    ax.set_ylabel("Cycles per image")
    ax.set_title(f"Cycle breakdown, throttle N = {thr2}", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=4)
    ax.grid(axis="x", visible=False)
    written += _save(fig, out_dir, "fig2_cycle_breakdown", note)
    plt.close(fig)

    # 3. Roofline -----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    peak = C.PEAK_OPS_PER_CYCLE * f_clk / 1e9
    xs = [C.OPS_PER_IMAGE * r["n_images"] / r["ddr_bytes"] for r in good if r["ddr_bytes"]]
    lo, hi = (min(xs) / 2, max(xs) * 2) if xs else (1, 1000)
    grid_x = [lo * (hi / lo) ** (i / 100) for i in range(101)]
    ax.axhline(peak, color=C.FIG_TEXT, lw=1.0)
    ax.text(lo * 1.05, peak * 1.08, f"compute peak {peak:.1f} GOPS", fontsize=6.5,
            color=C.FIG_MUTED)
    for thr in throttles:
        bw = C.BEAT_BYTES / thr * f_clk / 1e9  # GB/s
        ax.plot(grid_x, [min(peak, bw * x) for x in grid_x], color=color[thr], lw=0.8, ls=":")
        for pf, mk in ((1, "o"), (0, "^")):
            pts = [(C.OPS_PER_IMAGE * r["n_images"] / r["ddr_bytes"],
                    C.OPS_PER_IMAGE * r["n_images"] / (r["cycles_total"] / f_clk) / 1e9)
                   for r in good if r["throttle"] == thr and r["prefetch"] == pf and r["ddr_bytes"]]
            if pts:
                ax.scatter(*zip(*pts), color=color[thr], marker=mk, s=14,
                           edgecolors="white", linewidths=0.6, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Operational intensity (ops / DDR byte)")
    ax.set_ylabel("Achieved GOPS")
    ax.set_title("Roofline", loc="left")
    handles = [Line2D([], [], color=color[t], marker="o", ls=":", label=f"N = {t}")
               for t in throttles]
    handles += [Line2D([], [], color=C.FIG_MUTED, marker="o", ls="", label="prefetch on"),
                Line2D([], [], color=C.FIG_MUTED, marker="^", ls="", label="prefetch off")]
    ax.legend(handles=handles, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2),
              fontsize=6)
    fig.text(0.0, -0.2, "Ops = 2 x 51,200 MACs per image, padded output columns included.\n"
             "Dotted: DDR bandwidth ceiling (8/N bytes per cycle).",
             fontsize=6, color=C.FIG_MUTED, va="top")
    written += _save(fig, out_dir, "fig3_roofline", note)
    plt.close(fig)

    # 4. Measured vs predicted DDR bytes ------------------------------------
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    pred = [predicted_ddr_bytes(r) / 1e6 for r in rows]
    meas = [r["ddr_bytes"] / 1e6 for r in rows]
    mism = [r for r in rows if r["ddr_bytes"] != predicted_ddr_bytes(r)]
    if mism:
        warnings.warn(f"{len(mism)} rows have measured != predicted DDR bytes (a bug): "
                      + ", ".join(f"{r['cfg_id']}@N={r['throttle']}" for r in mism[:10]))
    m = max(pred + meas + [1e-6]) * 1.05
    ax.plot([0, m], [0, m], color=C.FIG_MUTED, lw=1.0, ls="--", label="measured = predicted")
    ok = [(p, v) for p, v, r in zip(pred, meas, rows) if r not in mism]
    if ok:
        ax.scatter(*zip(*ok), color=C.FIG_SERIES[0], s=14, edgecolors="white", linewidths=0.6,
                   zorder=3, label="match")
    if mism:
        ax.scatter([predicted_ddr_bytes(r) / 1e6 for r in mism],
                   [r["ddr_bytes"] / 1e6 for r in mism], color=C.FIG_SERIES[7], marker="x",
                   s=20, zorder=4, label=f"MISMATCH ({len(mism)})")
    ax.set_xlabel("Predicted DDR bytes (MB)")
    ax.set_ylabel("Measured DDR bytes (MB)")
    ax.set_title("DDR bytes: measured vs predicted", loc="left")
    ax.legend(loc="upper left")
    written += _save(fig, out_dir, "fig4_ddr_bytes", note)
    plt.close(fig)
    return written


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("configs", help="list the sweep configurations")
    cp = sub.add_parser("capture", help="read CSV lines from the board until DONE")
    cp.add_argument("--port", default=C.DEFAULT_PORT)
    cp.add_argument("--baud", type=int, default=C.DEFAULT_BAUD)
    cp.add_argument("--out", type=Path, default=C.RESULTS_DIR)
    cp.add_argument("--timeout", type=float, default=3600.0)
    fk = sub.add_parser("fake", help="write a perfmodel-predicted CSV and figures")
    fk.add_argument("--out", type=Path, default=C.RESULTS_DIR / "results_fake.csv")
    fk.add_argument("--fclk", type=float, default=C.F_CLK_HZ)
    fg = sub.add_parser("figures", help="draw the four figures from a CSV")
    fg.add_argument("--csv", type=Path, default=C.RESULTS_DIR / "results.csv")
    fg.add_argument("--fclk", type=float, default=C.F_CLK_HZ)
    fg.add_argument("--throttle", type=int, default=None, help="throttle for figure 2")
    fg.add_argument("--out", type=Path, default=C.FIGURES_DIR)
    fg.add_argument("--fake", action="store_true", help="label figures as model predictions")
    a = ap.parse_args(argv)

    if a.cmd == "configs":
        for cfg in configs():
            print(cfg.id, cfg)
    elif a.cmd == "capture":
        capture(a.port, a.baud, a.out, a.timeout)
    elif a.cmd == "fake":
        rows = fake_results()
        write_csv(rows, a.out)
        paths = figures(rows, a.fclk, C.FIGURES_DIR / "fake", fake=True)
        print(f"[harness] fake CSV -> {a.out}; {len(paths)} figure files -> {paths[0].parent}")
    elif a.cmd == "figures":
        rows = read_csv(a.csv)
        paths = figures(rows, a.fclk, a.out, a.throttle, a.fake)
        print(f"[harness] {len(paths)} figure files -> {a.out}")


if __name__ == "__main__":
    main(sys.argv[1:])
