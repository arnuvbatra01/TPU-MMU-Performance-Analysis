"""Figures and tables for the CMEM sweep measured on the Blackboard.

    python -m analysis.plot_sweep                          # analysis/data/results.csv
    python -m analysis.plot_sweep --csv other.csv --fclk 90.909e6

Reads the CSV that `python -m MNIST.harness capture --out analysis/data` saved,
predicts every row with MNIST/perfmodel.py for comparison, and writes
analysis/figures/*.png and *.pdf, and analysis/summary.md (the numbers behind
every figure). Rows that are not bit-exact are left out of the performance
figures and listed.
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np

from MNIST import compiler, golden, harness, perfmodel
from MNIST import config as C

HERE = Path(__file__).resolve().parent
DATA_CSV = HERE / "data" / "results.csv"
FIG_DIR = HERE / "figures"
SUMMARY = HERE / "summary.md"

# Light chart chrome and colors from the data-viz reference palette (checked
# with its validate_palette.js). Throttle is ordinal, each step halves the DDR
# bandwidth: one blue ramp, darker = more bandwidth. The cycle categories are
# nominal: categorical slots 1-3, and neutral gray for the remainder.
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
THROTTLE_COLOR = {1: "#104281", 2: "#1c5cab", 4: "#2a78d6", 8: "#5598e7", 16: "#86b6ef"}
PARTS = (("cycles_active", "Active (array fed)", "#2a78d6"),
         ("cycles_wstall", "Weight stall", "#eb6834"),
         ("cycles_dmawait", "DMA wait", "#1baf7a"),
         (None, "Other (fetch, activate, drain)", "#c3c2b7"))


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load(csv_path: Path, f_clk: float) -> list[dict]:
    """Measured rows, each with its perfmodel prediction and derived rates."""
    rows = harness.read_csv(csv_path)
    q = golden.QModel.load()
    progs: dict = {}
    for r in rows:
        key = (r["P"], r["prefetch"], r["B"])
        if key not in progs:
            progs[key] = compiler.compile(r["P"], bool(r["prefetch"]), r["B"], q).infer
        r["batches"] = r["n_images"] // r["B"]
        r["model"] = perfmodel.predict_config(progs[key], r["throttle"], r["batches"])
        r["ddr_pred"] = harness.predicted_ddr_bytes(r)
        r["ips"] = r["n_images"] * f_clk / r["cycles_total"]
        r["gops"] = C.OPS_PER_IMAGE * r["n_images"] / (r["cycles_total"] / f_clk) / 1e9
        r["intensity"] = C.OPS_PER_IMAGE * r["n_images"] / r["ddr_bytes"]
    return rows


def sweep_rows(rows: list[dict]) -> list[dict]:
    """The B = 8 sweep, bit-exact rows only (the demo row is B = 1)."""
    sweep = [r for r in rows if r["cfg_id"] != C.DEMO_ID]
    bad = [r for r in sweep if r["bitexact_fail"]]
    if bad:
        warnings.warn("left out of the figures (not bit-exact): "
                      + ", ".join(f"{r['cfg_id']}@N={r['throttle']}" for r in bad))
    return [r for r in sweep if not r["bitexact_fail"]]


def pick(rows: list[dict], **kw) -> list[dict]:
    return sorted((r for r in rows if all(r[k] == v for k, v in kw.items())),
                  key=lambda r: r["P"])


def one(rows: list[dict], **kw) -> dict:
    got = pick(rows, **kw)
    if len(got) != 1:
        raise KeyError(f"expected one row for {kw}, found {len(got)}")
    return got[0]


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _style(plt) -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.size": 8.5, "axes.titlesize": 9,
        "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlecolor": INK,
        "axes.labelsize": 8.5, "axes.labelcolor": INK2, "text.color": INK,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "xtick.color": AXIS, "ytick.color": AXIS,
        "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "legend.fontsize": 8,
        "legend.frameon": False, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "lines.linewidth": 1.6, "lines.markersize": 4.5, "figure.dpi": 100,
        "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.08,
        "pdf.fonttype": 42,
    })


def _save(fig, name: str) -> list[Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    paths = [FIG_DIR / f"{name}.png", FIG_DIR / f"{name}.pdf"]
    for p in paths:
        fig.savefig(p)
    return paths


def _throttle_legend(fig, plt, y: float = 1.0) -> None:
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=THROTTLE_COLOR[t], marker="o", markeredgecolor=SURFACE,
                      label=f"N = {t}  ({8 / t:g} B/cycle)") for t in C.THROTTLES]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, y), ncol=5,
               title="DDR throttle: the stream takes one 8-byte beat per N cycles",
               title_fontsize=8, handlelength=1.6, columnspacing=1.4)


def fig_throughput(good: list[dict], plt) -> list[Path]:
    """Throughput vs pinned capacity, prefetch on and off (TPUv4i Fig. 13 analogue)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True,
                             gridspec_kw={"wspace": 0.12})
    for ax, pf, title in zip(axes, (1, 0), ("Prefetch on", "Prefetch off")):
        for thr in C.THROTTLES:
            rs = pick(good, prefetch=pf, throttle=thr)
            xs = [100 * r["P"] / C.N_TILES for r in rs]
            ys = [r["ips"] / 1e3 for r in rs]
            ax.plot(xs, ys, color=THROTTLE_COLOR[thr], marker="o", markeredgecolor=SURFACE,
                    markeredgewidth=0.8, clip_on=False, zorder=3)
            if pf == 0:      # the panels share their P = 100 % values: label once
                ax.annotate(f"N = {thr}", (xs[-1], ys[-1]), xytext=(7, 0),
                            textcoords="offset points", va="center", fontsize=7.5, color=INK2)
        ax.set_title(title)
        ax.set_xlim(0, 100)
        ax.set_xticks(range(0, 101, 25))
        ax.set_xlabel("Weights pinned in CMEM (% of 800 tiles)")
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Thousand inferences / s")
    _throttle_legend(fig, plt, 1.0)
    return _save(fig, "fig1_throughput_vs_pinned")


def fig_speedup(good: list[dict], plt) -> list[Path]:
    """What pinning buys at each bandwidth: throughput relative to P = 0."""
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    ax.axhline(1.0, color=AXIS, lw=0.8, zorder=1)
    for thr in C.THROTTLES:
        rs = pick(good, prefetch=1, throttle=thr)
        base = rs[0]["ips"]
        xs = [100 * r["P"] / C.N_TILES for r in rs]
        ys = [r["ips"] / base for r in rs]
        ax.plot(xs, ys, color=THROTTLE_COLOR[thr], marker="o", markeredgecolor=SURFACE,
                markeredgewidth=0.8, clip_on=False, zorder=3)
        ax.annotate(f"N = {thr}: {ys[-1]:.2f}x", (xs[-1], ys[-1]), xytext=(7, 0),
                    textcoords="offset points", va="center", fontsize=7.5, color=INK2)
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 25))
    ax.set_ylim(0, 6.6)
    ax.set_xlabel("Weights pinned in CMEM (% of 800 tiles)")
    ax.set_ylabel("Speedup over pinning nothing")
    ax.set_title("Pinning pays off as DDR bandwidth shrinks (prefetch on)")
    return _save(fig, "fig2_pinning_speedup")


def fig_breakdown(good: list[dict], plt) -> list[Path]:
    """Where the cycles go in the three regimes: compute, latency and bandwidth bound."""
    Ps = (0, 200, 400, 600, 800)
    panels = ((1, 1, "N = 1, prefetch on"), (1, 0, "N = 1, prefetch off"),
              (16, 1, "N = 16, prefetch on"))
    from matplotlib.ticker import StrMethodFormatter

    fig = plt.figure(figsize=(7.0, 3.0))
    # The N = 16 panel has its own y scale: a spacer column keeps its axis apart.
    gs = fig.add_gridspec(1, 4, wspace=0.1, width_ratios=(1, 1, 0.22, 1))
    ax0 = fig.add_subplot(gs[0])
    axes = [ax0, fig.add_subplot(gs[1], sharey=ax0), fig.add_subplot(gs[3])]
    for ax, (thr, pf, title) in zip(axes, panels):
        rs = [one(good, P=P, prefetch=pf, throttle=thr) for P in Ps]
        bottom = np.zeros(len(rs))
        for key, name, color in PARTS:
            if key is None:
                vals = np.array([r["cycles_total"] - r["cycles_active"] - r["cycles_wstall"]
                                 - r["cycles_dmawait"] for r in rs], float)
            else:
                vals = np.array([r[key] for r in rs], float)
            vals /= np.array([r["n_images"] for r in rs], float)
            ax.bar(range(len(rs)), vals, bottom=bottom, width=0.62, color=color,
                   edgecolor=SURFACE, linewidth=1.0, label=name)
            bottom += vals
        ax.set_xticks(range(len(rs)), [str(P) for P in Ps])
        ax.set_xlabel("Pinned tiles P")
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    plt.setp(axes[1].get_yticklabels(), visible=False)
    for ax in axes:
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axes[0].set_ylabel("Cycles per image")
    axes[2].set_ylabel("Cycles per image (own scale)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4,
               handlelength=1.0, columnspacing=1.4)
    return _save(fig, "fig3_cycle_breakdown")


def fig_roofline(good: list[dict], f_clk: float, plt) -> list[Path]:
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    peak = C.PEAK_OPS_PER_CYCLE * f_clk / 1e9
    x = np.geomspace(6, 400, 200)
    ax.plot(x, np.full_like(x, peak), color=INK2, lw=1.0)
    ax.text(7, peak * 1.07, f"compute peak {peak:.1f} GOPS (128 ops/cycle)", fontsize=7.5,
            color=INK2)
    for thr in C.THROTTLES:
        bw = C.BEAT_BYTES / thr * f_clk / 1e9                       # GB/s
        ax.plot(x, np.minimum(peak, bw * x), color=THROTTLE_COLOR[thr], lw=0.9, zorder=2)
        ax.text(7, bw * 7 * 1.12, f"N = {thr}", fontsize=7, color=INK2, rotation=0)
        for pf, face in ((1, THROTTLE_COLOR[thr]), (0, SURFACE)):
            rs = pick(good, prefetch=pf, throttle=thr)
            ax.scatter([r["intensity"] for r in rs], [r["gops"] for r in rs], s=22, zorder=3,
                       facecolor=face, edgecolor=THROTTLE_COLOR[thr], linewidths=1.0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(6, 400)
    ax.set_ylim(0.3, 25)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("Operational intensity (ops per DDR byte)")
    ax.set_ylabel("Achieved GOPS")
    ax.set_title("Roofline: each throttle's bandwidth ceiling")
    handles = [Line2D([], [], color=INK2, marker="o", ls="", markerfacecolor=INK2,
                      label="prefetch on"),
               Line2D([], [], color=INK2, marker="o", ls="", markerfacecolor=SURFACE,
                      label="prefetch off")]
    ax.legend(handles=handles, loc="lower right")
    _throttle_legend(fig, plt, 1.0)
    fig.text(0.0, -0.04, "Points left to right: P = 0 to 800. Ops = 2 x 51,200 MACs per image, "
             "padded output columns included.", fontsize=7, color=MUTED, va="top")
    return _save(fig, "fig4_roofline")


def fig_cmem_vs_normal(good: list[dict], f_clk: float, plt) -> list[Path]:
    """Normal TPU (every weight streamed from DDR) against CMEM (every weight on-chip).

    Only the two ends of the sweep, P = 0 and P = 800. Both use the prefetch-on
    rows: prefetch speeds up the normal TPU and has nothing to fetch when every
    weight is pinned, so this is the stronger baseline and the gap is CMEM's.
    """
    sides = ((0, "Normal: all weights streamed from DDR", "#eb6834"),
             (C.N_TILES, "CMEM: all weights kept on-chip", "#2a78d6"))
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    x = np.arange(len(C.THROTTLES))
    width, gap = 0.3, 0.03
    ips = {}
    for side, (P, name, color) in zip((-1, 1), sides):
        ips[P] = np.array([one(good, P=P, prefetch=1, throttle=t)["ips"] for t in C.THROTTLES])
        ax.bar(x + side * (width + gap) / 2, ips[P] / 1e3, width=width, color=color, label=name)
    for i, (normal, cmem) in enumerate(zip(ips[0], ips[C.N_TILES])):
        ax.annotate(f"{cmem / normal:.2f}x", (i + (width + gap) / 2, cmem / 1e3), xytext=(0, 3),
                    textcoords="offset points", ha="center", fontsize=8, fontweight="bold",
                    color=INK, bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 0.8})
    ax.set_xticks(x, [f"{C.BEAT_BYTES / t * f_clk / 1e6:.0f}\n" + ("(full)" if t == 1 else f"(1/{t})")
                      for t in C.THROTTLES])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 125)
    ax.set_yticks(range(0, 101, 25))
    ax.set_xlabel("DDR bandwidth, MB/s (fraction of full speed)")
    ax.set_ylabel("Thousand inferences / s")
    ax.set_title("CMEM vs normal: CMEM helps more as DDR gets slower")
    ax.legend(loc="upper right", handlelength=1.0, borderaxespad=0.2)
    fig.text(0.0, -0.1, "Labels: CMEM speedup over normal. Measured on the board, batch of 8. "
             "The one-time CMEM load is not counted.", fontsize=7, color=MUTED, va="top")
    return _save(fig, "fig6_cmem_vs_normal")


def fig_roofline_cmem_vs_normal(good: list[dict], f_clk: float, plt) -> list[Path]:
    """The roofline with only the fig_cmem_vs_normal rows: P = 0 and P = 800, prefetch on."""
    from matplotlib.ticker import FixedLocator, NullLocator, StrMethodFormatter

    fig, ax = plt.subplots(figsize=(5.4, 3.9))
    peak = C.PEAK_OPS_PER_CYCLE * f_clk / 1e9
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(6, 300)
    ax.set_ylim(0.33, 18)
    x = np.geomspace(6, 300, 400)
    ax.plot(x, np.full_like(x, peak), color=INK2, lw=1.2, zorder=2)
    ax.text(6.4, peak * 1.06, f"Compute peak: {peak:.1f} GOPS", fontsize=7.5, color=INK2)

    normal = [one(good, P=0, prefetch=1, throttle=t) for t in C.THROTTLES]
    cmem = [one(good, P=C.N_TILES, prefetch=1, throttle=t) for t in C.THROTTLES]
    for t, n, c in zip(C.THROTTLES, normal, cmem):
        bw = C.BEAT_BYTES / t * f_clk / 1e9                         # GB/s
        sloped = x[bw * x <= peak]
        ax.plot(np.append(sloped, peak / bw), np.append(bw * sloped, peak), color=AXIS, lw=1.0,
                zorder=1)
        (xa, ya), (xb, yb) = ax.transData.transform([(8, bw * 8), (16, bw * 16)])
        ax.annotate(f"{bw * 1e3:.0f} MB/s", (8, bw * 8), xytext=(-2, 3),
                    textcoords="offset points", fontsize=7, color=INK2,
                    rotation=np.degrees(np.arctan2(yb - ya, xb - xa)), rotation_mode="anchor")
        ax.annotate("", (c["intensity"], c["gops"]), (n["intensity"], n["gops"]), zorder=2,
                    arrowprops={"arrowstyle": "-|>", "color": MUTED, "lw": 0.8,
                                "shrinkA": 5, "shrinkB": 4, "mutation_scale": 7})
    for rs, name, color in ((normal, "Normal: weights streamed from DDR", "#eb6834"),
                            (cmem, "CMEM: weights kept on-chip", "#2a78d6")):
        ax.scatter([r["intensity"] for r in rs], [r["gops"] for r in rs], s=42, zorder=4,
                   color=color, edgecolor=SURFACE, linewidths=1.0, label=name)

    x0, x1 = normal[0]["intensity"], cmem[0]["intensity"]
    ax.annotate("", (x1, 0.375), (x0, 0.375),
                arrowprops={"arrowstyle": "<|-|>", "color": INK2, "lw": 0.8,
                            "shrinkA": 0, "shrinkB": 0, "mutation_scale": 7})
    ax.text(np.sqrt(x0 * x1), 0.4, f"{x1 / x0:.1f}x more ops per DDR byte", fontsize=7.5,
            color=INK, ha="center")
    ax.xaxis.set_major_locator(FixedLocator([10, 20, 50, 100, 200]))
    ax.yaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5, 10]))
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_minor_locator(NullLocator())
        axis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.set_xlabel("Operational intensity (ops per DDR byte)")
    ax.set_ylabel("Achieved GOPS")
    ax.set_title("Roofline: CMEM needs far less DDR, so it runs faster", pad=24)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, handletextpad=0.2,
              columnspacing=0.8, borderpad=0, borderaxespad=0.4)
    fig.text(0.0, -0.04, "Gray lines: DDR roofs. Each arrow joins the two setups at one DDR speed. "
             "Batch of 8;\nthe one-time CMEM load is not counted. Ops = 2 x 51,200 MACs per image, "
             "padding included.", fontsize=7, color=MUTED, va="top")
    return _save(fig, "fig7_roofline_cmem_vs_normal")


def fig_validation(rows: list[dict], plt) -> list[Path]:
    """The board against the compiler (DDR bytes) and the cycle model (perfmodel)."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw={"wspace": 0.3})
    pred = np.array([r["ddr_pred"] for r in rows]) / 1e6
    meas = np.array([r["ddr_bytes"] for r in rows]) / 1e6
    exact = sum(r["ddr_bytes"] == r["ddr_pred"] for r in rows)
    m = max(pred.max(), meas.max()) * 1.05
    a.plot([0, m], [0, m], color=AXIS, lw=0.9, zorder=1)
    a.scatter(pred, meas, s=20, color="#2a78d6", edgecolor=SURFACE, linewidths=0.6, zorder=3)
    a.set_xlim(0, m)
    a.set_ylim(0, m)
    a.grid(axis="x", visible=True)
    a.set_xlabel("Predicted by the compiler (MB per row)")
    a.set_ylabel("Measured DDR bytes (MB per row)")
    a.set_title(f"DDR bytes: {exact} / {len(rows)} rows exact")

    throttles = list(C.THROTTLES)
    rng = np.random.default_rng(0)
    xs, ys = [], []
    for r in rows:
        xs.append(throttles.index(r["throttle"]) + rng.uniform(-0.18, 0.18))
        ys.append((r["cycles_total"] - r["model"]["cycles_total"]) / r["batches"])
    worst = max(rows, key=lambda r: abs(r["cycles_total"] - r["model"]["cycles_total"])
                / r["model"]["cycles_total"])
    pct = 100 * (worst["cycles_total"] - worst["model"]["cycles_total"]) / worst["model"]["cycles_total"]
    b.axhline(0, color=AXIS, lw=0.9, zorder=1)
    b.scatter(xs, ys, s=18, color="#2a78d6", edgecolor=SURFACE, linewidths=0.6, zorder=3)
    b.set_xticks(range(len(throttles)), [f"N = {t}" for t in throttles])
    b.set_ylim(min(0, min(ys)) - 0.2, max(ys) * 1.25 + 0.2)
    b.grid(axis="x", visible=False)
    b.set_ylabel("Board minus model, cycles per run")
    b.set_title(f"Cycles: every row within {abs(pct):.2f} % of the model")
    return _save(fig, "fig5_board_vs_model")


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------
def summary(rows: list[dict], good: list[dict], f_clk: float, csv_path: Path) -> str:
    Ps = sorted({r["P"] for r in good})
    n_exact = sum(not r["bitexact_fail"] for r in rows)
    ddr_ok = sum(r["ddr_bytes"] == r["ddr_pred"] for r in rows)
    dev = [abs(r["cycles_total"] - r["model"]["cycles_total"]) / r["model"]["cycles_total"]
           for r in rows]
    same = sum(all(r[k] == r["model"][k] for k in ("cycles_active", "cycles_wstall",
                                                    "cycles_wload")) for r in rows)
    try:
        shown = csv_path.relative_to(C.REPO_ROOT).as_posix()
    except ValueError:
        shown = csv_path
    out = [
        "# CMEM sweep: summary",
        "",
        f"Generated by `python -m analysis.plot_sweep` from `{shown}`; f_clk = "
        f"{f_clk / 1e6:.3f} MHz. Do not edit by hand.",
        "",
        "## Checks",
        "",
        f"- Rows: {len(rows)}; bit-exact with golden: {n_exact} / {len(rows)}; "
        f"correct per row: {', '.join(str(c) for c in sorted({r['correct'] for r in rows}))} "
        f"of {rows[0]['n_images']}.",
        f"- DDR bytes equal to the compiler's prediction: {ddr_ok} / {len(rows)}.",
        f"- Total cycles vs perfmodel: largest deviation {100 * max(dev):.3f} %. Active, weight-stall "
        f"and weight-load cycles identical to the model in {same} / {len(rows)} rows; the "
        "remainder is DMA wait (the board's DMA latency).",
        "",
    ]

    def table(title: str, fmt, pf: int) -> None:
        out.extend([f"## {title}", "", "| P | " + " | ".join(f"N = {t}" for t in C.THROTTLES) + " |",
                    "| ---: | " + " | ".join("---:" for _ in C.THROTTLES) + " |"])
        for P in Ps:
            cells = [fmt(one(good, P=P, prefetch=pf, throttle=t)) for t in C.THROTTLES]
            out.append(f"| {P} | " + " | ".join(cells) + " |")
        out.append("")

    table("Throughput, thousand inferences / s (prefetch on)", lambda r: f"{r['ips'] / 1e3:.1f}", 1)
    table("Throughput, thousand inferences / s (prefetch off)", lambda r: f"{r['ips'] / 1e3:.1f}", 0)
    table("Cycles per image: active / weight stall / DMA wait / other (prefetch on)",
          lambda r: "{} / {} / {} / {}".format(*(round(v / r["n_images"]) for v in (
              r["cycles_active"], r["cycles_wstall"], r["cycles_dmawait"],
              r["cycles_total"] - r["cycles_active"] - r["cycles_wstall"] - r["cycles_dmawait"]))),
          1)
    out.extend(["## Speedups", "", "| N | pinning, prefetch on (P = 800 vs 0) | "
                "prefetch at P = 0 (on vs off) |", "| ---: | ---: | ---: |"])
    for t in C.THROTTLES:
        pin = one(good, P=Ps[-1], prefetch=1, throttle=t)["ips"] / one(good, P=0, prefetch=1, throttle=t)["ips"]
        pre = one(good, P=0, prefetch=1, throttle=t)["ips"] / one(good, P=0, prefetch=0, throttle=t)["ips"]
        out.append(f"| {t} | {pin:.2f}x | {pre:.2f}x |")
    demo = [r for r in rows if r["cfg_id"] == C.DEMO_ID]
    if demo:
        out.extend(["", "## Demo config (P = 800, B = 1)", "", "| N | thousand inferences / s | cycles per image |",
                    "| ---: | ---: | ---: |"])
        for r in sorted(demo, key=lambda r: r["throttle"]):
            out.append(f"| {r['throttle']} | {r['ips'] / 1e3:.1f} | {r['cycles_total'] // r['n_images']:,} |")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> None:
    global FIG_DIR, SUMMARY

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, default=DATA_CSV)
    ap.add_argument("--fclk", type=float, default=C.F_CLK_HZ, help="PL clock in Hz")
    ap.add_argument("--out", type=Path, default=HERE,
                    help="where summary.md and figures/ go (default: analysis/)")
    a = ap.parse_args(argv)
    FIG_DIR, SUMMARY = a.out / "figures", a.out / "summary.md"

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    rows = load(a.csv, a.fclk)
    good = sweep_rows(rows)
    paths = []
    paths += fig_throughput(good, plt)
    paths += fig_speedup(good, plt)
    paths += fig_breakdown(good, plt)
    paths += fig_roofline(good, a.fclk, plt)
    paths += fig_validation(rows, plt)
    paths += fig_cmem_vs_normal(good, a.fclk, plt)
    paths += fig_roofline_cmem_vs_normal(good, a.fclk, plt)
    plt.close("all")
    SUMMARY.write_text(summary(rows, good, a.fclk, a.csv.resolve()))
    print(f"[analysis] {len(rows)} rows; {len(paths)} figure files -> {FIG_DIR}; table -> {SUMMARY}")


if __name__ == "__main__":
    main()
