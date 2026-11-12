"""(Stretch) Predicted cycles per configuration.

A timing model that walks the compiled INFER program with the hardware
interlocks from the guide and a serial DMA engine:
  DMA_LOAD  waits for the weight loader to be idle; transfers are serial,
            each costing PERF_DMA_LATENCY + beats * throttle cycles.
  WAIT      stalls until that DMA completes            -> cycles_dmawait
  LOAD_W    waits for loader idle + empty shadow; the loader then takes
            PERF_LOADW_CYCLES (overlaps the running MATMUL) -> cycles_wload
  MATMUL    waits for array idle + full shadow          -> cycles_wstall
            then streams B rows                         -> cycles_active
  ACTIVATE  waits for the array to drain, writes B rows
It exists so the report figures can be drawn before the board works and to
sanity-check measured counters; the RTL counters are the ground truth.
"""
from __future__ import annotations

import math
from typing import Sequence

from . import config as C
from . import isa


def predict_cycles(infer: Sequence[int], throttle: int = 1) -> dict:
    """Predicted counters for ONE run of an INFER program at DDR throttle N."""
    t = 0                 # sequencer time
    dma_free = 0          # DMA engine busy until
    loader_free = 0       # weight loader busy until
    shadow_full_at = None # when the in-flight LOAD_W finishes (None = empty)
    array_free = 0
    done_at: dict[int, int] = {}
    c = {"cycles_active": 0, "cycles_wstall": 0, "cycles_dmawait": 0, "cycles_wload": 0}
    for w in infer:
        d = isa.decode(w)
        op = d["op"]
        if op == "DMA_LOAD":
            t = max(t, loader_free)
            beats = d["len64"] * C.DDR_ALIGN // C.BEAT_BYTES
            start = max(t, dma_free)
            dma_free = start + C.PERF_DMA_LATENCY + beats * throttle
            done_at[d["tag"]] = dma_free
            t += C.PERF_ISSUE_CYCLES
        elif op == "WAIT":
            ready = done_at.pop(d["tag"])
            c["cycles_dmawait"] += max(0, ready - t)
            t = max(t, ready) + C.PERF_ISSUE_CYCLES
        elif op == "LOAD_W":
            # shadow is empty once the previous MATMUL swapped it in
            t0 = max(t, loader_free)
            loader_free = shadow_full_at = t0 + C.PERF_LOADW_CYCLES
            c["cycles_wload"] += C.PERF_LOADW_CYCLES
            t = t0 + C.PERF_ISSUE_CYCLES
        elif op == "MATMUL":
            t_ready = max(t, array_free)
            c["cycles_wstall"] += max(0, shadow_full_at - t_ready)
            t0 = max(t_ready, shadow_full_at)
            shadow_full_at = None
            array_free = t0 + d["rows"]
            c["cycles_active"] += d["rows"]
            t = t0 + C.PERF_ISSUE_CYCLES
        elif op == "ACTIVATE":
            t = max(t, array_free + C.PERF_DRAIN_CYCLES) + d["rows"]
        elif op == "HALT":
            t = max(t, array_free) + C.PERF_ISSUE_CYCLES
    c["cycles_total"] = t
    return c


def predict_config(infer: Sequence[int], throttle: int, n_batches: int) -> dict:
    """Counters summed over n_batches runs (the harness CSV convention)."""
    one = predict_cycles(infer, throttle)
    return {k: v * n_batches for k, v in one.items()}


def inferences_per_s(cycles_total: int, n_images: int, f_clk: float = C.F_CLK_HZ) -> float:
    return n_images * f_clk / cycles_total if cycles_total else math.nan
