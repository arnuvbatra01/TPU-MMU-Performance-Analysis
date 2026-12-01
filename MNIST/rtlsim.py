"""Run the RTL (RTL/src) in Verilator and compare it with the golden model.

    python -m MNIST.rtlsim                       # demo config, 16 images
    python -m MNIST.rtlsim --config all          # every config (one batch of 8 each)
    python -m MNIST.rtlsim --config p000_pf1_b8 --images 64 --throttle 4
    python -m MNIST.rtlsim --lint                # verilator --lint-only -Wall on RTL/src

The testbench (RTL/verif/tb_tpu.sv) plays the firmware: it loads the program
through AXI4-Lite, pushes the DDR data over AXI-Stream in the order
compiler.stream_segments gives, and reads OUT and the counters back.

Needs Verilator 5 or later (`--binary --timing`). Build output goes to
RTL/verif/build/ (gitignored).

API: run(preload, infer, blob, batches, throttle=1, stall=0) -> (logits, stats)
with the same shape as isasim.run, plus the hardware counters per batch.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from . import config as C
from . import compiler, isasim, layout

RTL_SRC = C.REPO_ROOT / "RTL" / "src"
VERIF_DIR = C.REPO_ROOT / "RTL" / "verif"
BUILD_DIR = VERIF_DIR / "build"
TB = VERIF_DIR / "tb_tpu.sv"

# Synthesizable sources in compile order (the package first). tpu_top.v is the
# block-design wrapper; it needs the display modules, so it is linted but not simulated.
SOURCES = ("tpu_pkg.sv", "ram_sdp.sv", "PE.sv", "systolic.sv", "weight_loader.sv",
           "matmul_unit.sv", "bias_child.sv", "bias_parent.sv", "relu_child.sv",
           "relu_parent.sv", "activate.sv", "dma_sink.sv", "sequencer.sv", "tpu.sv",
           "tpu_axi.sv")
COUNTERS = ("cycles_total", "cycles_active", "cycles_wstall", "cycles_dmawait",
            "cycles_wload", "ddr_bytes")
LINT_FLAGS = ("-Wall", "-Wno-DECLFILENAME", "-Wno-PINCONNECTEMPTY")


class RtlSimError(RuntimeError):
    pass


def _sources() -> list[Path]:
    return [RTL_SRC / s for s in SOURCES]


def lint() -> str:
    """verilator --lint-only -Wall on the synthesizable sources. Returns the warnings ('' = clean)."""
    r = subprocess.run(["verilator", "--lint-only", *LINT_FLAGS, "--top-module", "tpu_axi",
                        *map(str, _sources())], capture_output=True, text=True)
    return "\n".join(line for line in (r.stdout + r.stderr).splitlines()
                     if line.startswith("%"))


def build(trace: bool = False, force: bool = False, verbose: bool = False) -> Path:
    """Compile the testbench with Verilator (only when a source is newer). Returns the binary."""
    if not available():
        raise RtlSimError("Verilator 5 or later not found (the testbench needs --binary --timing)")
    obj = BUILD_DIR / ("obj_trace" if trace else "obj")
    exe = obj / "tb_tpu"
    srcs = _sources() + [TB]
    if not force and exe.exists() and all(exe.stat().st_mtime > s.stat().st_mtime for s in srcs):
        return exe
    obj.mkdir(parents=True, exist_ok=True)
    # --x-initial unique: registers and RAMs without a reset start with random
    # contents (seeded per run), so nothing can pass by relying on zeros.
    # INITIALDLY is an error: it means '<=' runs as '=', which hangs the testbench.
    cmd = ["verilator", "--binary", "--timing", "-Wno-fatal", "-Werror-INITIALDLY",
           "-j", "0", "-O2",
           "--x-initial", "unique", "--x-assign", "unique",
           "--top-module", "tb_tpu", "-Mdir", str(obj), "-o", "tb_tpu"]
    if trace:
        cmd.append("--trace")
    cmd += [str(s) for s in srcs]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not exe.exists():
        raise RtlSimError(f"verilator build failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    if verbose:
        print(f"[rtlsim] built {exe}")
    return exe


def verilator_version() -> tuple[int, int] | None:
    """(major, minor) of the installed Verilator, or None."""
    if shutil.which("verilator") is None:
        return None
    out = subprocess.run(["verilator", "--version"], capture_output=True, text=True).stdout
    try:
        major, minor = out.split()[1].split(".")[:2]
        return int(major), int(minor)
    except (IndexError, ValueError):
        return None


def available() -> bool:
    """True if a Verilator new enough for the testbench (5.x) is installed."""
    v = verilator_version()
    return v is not None and v[0] >= 5


def _parse(log: str, out_words: int, n_batches: int) -> tuple[np.ndarray, dict]:
    runs: dict[str, dict] = {}
    out = np.zeros((n_batches, out_words, C.WORD_BYTES), np.int8)
    seen = np.zeros((n_batches, out_words), bool)
    verdict = None
    for line in log.splitlines():
        f = line.split()
        if not f:
            continue
        if f[0] == "RUN":
            runs[f[1]] = {k: int(v) for k, v in (kv.split("=") for kv in f[2:])}
        elif f[0] == "OUT":
            b, w = int(f[1]), int(f[2])
            out[b, w] = layout.word_to_int8(int(f[3], 16))
            seen[b, w] = True
        elif f[0] in ("PASS", "FAIL"):
            verdict = verdict or line
    if verdict != "PASS" or not seen.all():
        raise RtlSimError(f"testbench did not pass: {verdict or 'no verdict'}\n{log[-2000:]}")
    stats = {"preload": runs["PRELOAD"],
             "batches": [runs[f"INFER{b}"] for b in range(n_batches)]}
    return out, stats


def run_raw(prog: Sequence[int], pc_infer: int, pre_stream: bytes,
            inf_streams: Sequence[bytes], out_words: int, throttle: int = 1, stall: int = 0,
            work: Path | None = None, vcd: Path | None = None,
            timeout_s: float = 600.0, seed: int = C.SEED) -> tuple[np.ndarray, dict]:
    """Run any program pair on the RTL.

    prog holds the first program at PC 0 and the second at pc_infer. The first
    runs once with pre_stream; the second runs once per entry of inf_streams
    (all the same length). Returns the first out_words OUT words after each of
    those runs, int8 [n, out_words, 8], and the counters.
    """
    exe = build(trace=vcd is not None)
    if len({len(s) for s in inf_streams}) > 1:
        raise ValueError("every INFER stream must have the same length")
    inf_words = len(inf_streams[0]) // C.WORD_BYTES if inf_streams else 0

    tmp = None
    if work is None:
        BUILD_DIR.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=BUILD_DIR, prefix="case_")
        work = Path(tmp.name)
    work.mkdir(parents=True, exist_ok=True)
    try:
        layout.write_mem(work / "prog.mem", list(prog))
        layout.write_mem(work / "pre.mem", layout.to_words(pre_stream) if pre_stream else [0])
        layout.write_mem(work / "inf.mem",
                         layout.to_words(b"".join(inf_streams)) if inf_words else [0])
        args = [f"+prog={work / 'prog.mem'}", f"+nprog={len(prog)}", f"+pc_infer={pc_infer}",
                f"+pre={work / 'pre.mem'}", f"+pre_words={len(pre_stream) // C.WORD_BYTES}",
                f"+inf={work / 'inf.mem'}", f"+inf_words={inf_words}",
                f"+nbatch={len(inf_streams)}", f"+out_words={out_words}",
                f"+throttle={throttle}", f"+stall={stall}"]
        if vcd is not None:
            args.append(f"+vcd={vcd}")
        (work / "args.f").write_text("\n".join(args) + "\n")
        r = subprocess.run([str(exe), *args, "+verilator+rand+reset+2",
                            f"+verilator+seed+{1 + seed % (2**31 - 2)}"],
                           capture_output=True, text=True, timeout=timeout_s)
        log = r.stdout + r.stderr
        (work / "sim.log").write_text(log)
        out, stats = _parse(log, out_words, len(inf_streams))
    finally:
        if tmp is not None:
            tmp.cleanup()
    stats.update(n_batches=len(inf_streams), throttle=throttle,
                 stream_preload_bytes=len(pre_stream),
                 stream_infer_bytes=len(inf_streams[0]) if inf_streams else 0)
    return out, stats


def run(preload: Sequence[int], infer: Sequence[int], blob: bytes,
        batches: Iterable[np.ndarray | bytes], throttle: int = 1, stall: int = 0,
        work: Path | None = None, vcd: Path | None = None,
        timeout_s: float = 600.0, seed: int = C.SEED) -> tuple[np.ndarray, dict]:
    """Run PRELOAD once, then INFER once per batch, on the RTL.

    batches: int8 arrays [B, 784] or packed X bytes, as for isasim.run.
    throttle: THROTTLE register. stall: percent of cycles the host withholds
    stream data (results must not change; cycle counts do). seed: randomizes the
    stall pattern and the power-up contents of unreset registers and RAMs.
    Returns logits int8 [N, 16] and stats {"preload": counters, "batches": [counters]}.
    """
    B = isasim._batch_size(infer)
    xs = [xb if isinstance(xb, (bytes, bytearray)) else layout.pack_batch(np.atleast_2d(xb), B)
          for xb in batches]
    seg_pre = compiler.stream_segments(preload)
    seg_inf = compiler.stream_segments(infer)
    pre = compiler.stream_bytes(seg_pre, {C.BASE_W: blob, C.BASE_X: b""})
    inf = [compiler.stream_bytes(seg_inf, {C.BASE_W: blob, C.BASE_X: bytes(x)}) for x in xs]
    out, stats = run_raw(list(preload) + list(infer), len(preload), pre, inf,
                         C.N2_TILES * B, throttle, stall, work, vcd, timeout_s, seed)
    logits = np.concatenate([layout.unpack_out(o, B) for o in out]) \
        if len(out) else np.zeros((0, C.N_OUT_PAD), np.int8)
    stats["B"] = B
    return logits, stats


def csv_row(cfg: C.SweepConfig, throttle: int, stats: dict, logits: np.ndarray,
            ref: np.ndarray, labels: np.ndarray) -> dict:
    """One harness CSV row (config.CSV_COLUMNS) from an RTL run."""
    from . import golden

    n = len(logits)
    row = {"cfg_id": cfg.id, "P": cfg.P, "prefetch": int(cfg.prefetch), "B": cfg.B,
           "throttle": throttle, "n_images": n,
           "correct": int((golden.predict(logits) == labels[:n]).sum()),
           "bitexact_fail": int((logits != ref[:n]).any(axis=1).sum())}
    for k in COUNTERS:
        row[k] = sum(b[k] for b in stats["batches"])
    return row


def main(argv: list[str] | None = None) -> int:
    from . import data, golden, harness, perfmodel

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=C.DEMO_ID,
                    help="config id (see `python -m MNIST.harness configs`) or 'all'")
    ap.add_argument("--images", type=int, default=None,
                    help="images to run (default 16 for one config, one batch each for 'all')")
    ap.add_argument("--throttle", type=int, default=1)
    ap.add_argument("--stall", type=int, default=0, help="percent of cycles the host stalls")
    ap.add_argument("--vcd", type=Path, default=None, help="write a waveform (slow)")
    ap.add_argument("--keep", type=Path, default=None,
                    help="directory to keep the case files in (prog/pre/inf .mem, args.f)")
    ap.add_argument("--csv", type=Path, default=None,
                    help="also write the runs as a harness CSV")
    ap.add_argument("--lint", action="store_true", help="only lint RTL/src")
    a = ap.parse_args(argv)

    if a.lint:
        w = lint()
        print(w or "[rtlsim] lint clean")
        return 1 if w else 0

    q = golden.QModel.load()
    blob = layout.pack_blob(q)
    px, y = data.load_mnist(train=False)
    cfgs = harness.configs()
    if a.config != "all":
        cfgs = [c for c in cfgs if c.id == a.config]
        if not cfgs:
            ap.error(f"unknown config {a.config!r}")
    build(trace=a.vcd is not None, verbose=True)
    rows, ok = [], True
    for cfg in cfgs:
        n = a.images if a.images is not None else (cfg.B if a.config == "all" else 16)
        n -= n % cfg.B
        x = data.to_hw(px[:n])
        ref = golden.mlp(x, q)[3]
        c = compiler.compile(cfg.P, cfg.prefetch, cfg.B, q)
        logits, st = run(c.preload, c.infer, blob, layout.batches(x, cfg.B),
                         throttle=a.throttle, stall=a.stall, work=a.keep, vcd=a.vcd)
        row = csv_row(cfg, a.throttle, st, logits, ref, y)
        rows.append(row)
        one = st["batches"][0]
        pred = perfmodel.predict_cycles(c.infer, a.throttle)
        exact = row["bitexact_fail"] == 0
        ok &= exact
        print(f"{cfg.id:14s} N={a.throttle:<2d} {n:4d} images  "
              f"{'bit-exact' if exact else 'MISMATCH ' + str(row['bitexact_fail'])}  "
              f"cycles/batch {one['cycles_total']:6d} (model {pred['cycles_total']:6d})  "
              f"active {one['cycles_active']:5d}  wstall {one['cycles_wstall']:5d}  "
              f"dmawait {one['cycles_dmawait']:6d}  ddr {one['ddr_bytes']:6d} B")
    if a.csv:
        harness.write_csv(rows, a.csv)
        print(f"[rtlsim] {len(rows)} rows -> {a.csv}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
