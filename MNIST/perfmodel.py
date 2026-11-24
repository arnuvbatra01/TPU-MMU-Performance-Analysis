"""Predicted hardware counters per configuration, cycle-exact against the RTL.

The model walks a compiled program and replays the sequencer's interlocks
(RTL/src/sequencer.sv) with the RTL_* timings from config.py. It assumes the
host always has stream data waiting, which is how the firmware should run
(start the DMA transfer before START). pytest compares it with the Verilator
counters, so the figures drawn from it before the board works show what the
RTL does, not a guess.

Each instruction is presented in cycle p and accepted in cycle g >= p; the
next one is presented in g + 1. Cycle 0 is the START.

  DMA_LOAD  g: weight loader free. Its beats follow the previous DMA's, one
            every `throttle` cycles; done one cycle after the last beat.
  WAIT      g: that DMA done.
  LOAD_W    g: weight loader free and RTL_SWAP_HOLD after the last swap.
  MATMUL    g: the previous MATMUL's rows all fed. Rows are fed in g+1 .. g+rows.
  ACTIVATE  starts once the array has drained; takes RTL_ACTIVATE_CYCLES + rows.
  HALT      g: array drained and weight loader idle. cycles_total = g.

Counter definitions (same as the RTL):
  cycles_active   a row is being fed into the array
  cycles_dmawait  array not being fed, sequencer stalled in WAIT
  cycles_wstall   array not being fed, current instruction is LOAD_W or MATMUL
  cycles_wload    weight loader reading WMEM (overlaps the others)
"""
from __future__ import annotations

import math
from typing import Sequence

from . import config as C
from . import isa

NEVER = -10**9


def _overlap(lo: int, hi: int, feed: tuple[int, int]) -> int:
    """Cycles of [lo, hi] (inclusive) that fall inside the feeding interval."""
    return max(0, min(hi, feed[1]) - max(lo, feed[0]) + 1)


def predict_cycles(prog: Sequence[int], throttle: int = 1) -> dict:
    """Counters for ONE run of a program (PRELOAD or INFER) at DDR throttle N."""
    n = max(1, throttle)
    p = C.RTL_FIRST_FETCH        # cycle the current instruction is presented
    loader_ready = 0             # a LOAD_W or DMA_LOAD may be accepted from here
    loader_idle = 0              # the loader has finished reading
    shadow_free = 0              # a LOAD_W may be accepted from here
    mm_ready = 0                 # a MATMUL may be accepted from here
    mm_idle = 0                  # array drained, ACC settled
    feed = (NEVER, NEVER)        # cycles the latest MATMUL feeds rows, inclusive
    last_beat = NEVER            # cycle of the DMA sink's latest beat
    done_at: dict[int, int] = {} # tag -> first cycle done[tag] reads 1
    c = {"cycles_total": 0, "cycles_active": 0, "cycles_wstall": 0, "cycles_dmawait": 0,
         "cycles_wload": 0, "ddr_bytes": 0}

    for w in prog:
        d = isa.decode(w)
        op = d["op"]
        g = p
        if op == "DMA_LOAD":
            g = max(p, loader_ready)
            beats = d["len64"] * C.DDR_ALIGN // C.BEAT_BYTES
            first = max(g + C.RTL_DMA_START, last_beat + n)
            last_beat = first + (beats - 1) * n
            done_at[d["tag"]] = last_beat + 1
            c["ddr_bytes"] += beats * C.BEAT_BYTES
        elif op == "WAIT":
            g = max(p, done_at.pop(d["tag"]))
            c["cycles_dmawait"] += (g - p) - _overlap(p, g - 1, feed)
        elif op == "LOAD_W":
            g = max(p, loader_ready, shadow_free)
            c["cycles_wstall"] += (g - p + 1) - _overlap(p, g, feed)
            loader_ready = g + C.RTL_LOADW_CYCLES
            loader_idle = loader_ready + 1
            c["cycles_wload"] += C.RTL_LOADW_CYCLES
        elif op == "MATMUL":
            g = max(p, mm_ready)
            c["cycles_wstall"] += (g - p + 1) - _overlap(p, g, feed)
            rows = d["rows"]
            feed = (g + 1, g + rows)
            mm_ready = g + rows
            mm_idle = g + rows + C.RTL_DRAIN_CYCLES
            if d["swap"]:
                shadow_free = g + C.RTL_SWAP_HOLD
            c["cycles_active"] += rows
        elif op == "ACTIVATE":
            g = max(p, mm_idle) + C.RTL_ACTIVATE_CYCLES + d["rows"]
        elif op == "HALT":
            g = max(p, mm_idle, loader_idle)
            c["cycles_total"] = g
            return c
        p = g + 1
    raise ValueError("program does not end in HALT")


def predict_config(infer: Sequence[int], throttle: int, n_batches: int) -> dict:
    """Counters summed over n_batches runs (the harness CSV convention)."""
    one = predict_cycles(infer, throttle)
    return {k: v * n_batches for k, v in one.items()}


def inferences_per_s(cycles_total: int, n_images: int, f_clk: float = C.F_CLK_HZ) -> float:
    return n_images * f_clk / cycles_total if cycles_total else math.nan
