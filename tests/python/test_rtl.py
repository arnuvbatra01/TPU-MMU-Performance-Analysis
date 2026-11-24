"""RTL checks: the Verilator simulation of RTL/src against golden.py and isasim.py.

The simulation tests are skipped when Verilator 5 is not installed; the two
checks at the top need only Python.
"""
from __future__ import annotations

import numpy as np
import pytest

from MNIST import config as C
from MNIST import compiler, golden, harness, isa, isasim, layout, perfmodel, rtlgen, rtlsim

needs_verilator = pytest.mark.skipif(not rtlsim.available(),
                                     reason="Verilator 5 or later not installed")
COUNTERS = rtlsim.COUNTERS


# --------------------------------------------------------------------------
# No simulator needed
# --------------------------------------------------------------------------
def test_tpu_pkg_matches_config():
    """RTL/src/tpu_pkg.sv is checked in; it must equal what config.py generates."""
    assert rtlgen.PKG_PATH.read_text() == rtlgen.pkg_text(), \
        "run `python -m MNIST.rtlgen` and commit RTL/src/tpu_pkg.sv"


def test_host_stream_order_is_checked(q, x64, blob):
    """isasim models the pushed stream: data must arrive in DMA_LOAD issue order."""
    c = compiler.compile(300, True, 8, q)
    segs = c.stats["stream_infer"]
    assert segs == [compiler.Segment(C.BASE_X, 0, 6272),
                    compiler.Segment(C.BASE_W, 64 * 300, 64 * 500)]
    assert c.stats["stream_preload"] == [compiler.Segment(C.BASE_W, 0, 64 * 300),
                                         compiler.Segment(C.BASE_W, C.BLOB_BIAS1_OFF, 320)]
    # every config needs at most two transfers per program, and they cover the DDR bytes
    for cfg in harness.configs():
        st = compiler.compile(cfg.P, cfg.prefetch, cfg.B, q).stats
        assert 1 <= len(st["stream_preload"]) <= 2 and 1 <= len(st["stream_infer"]) <= 2
        assert sum(s.nbytes for s in st["stream_infer"]) == st["ddr_bytes_per_batch"]
        assert sum(s.nbytes for s in st["stream_preload"]) == st["ddr_bytes_preload"]

    def infer_with(stream):
        m = isasim.Machine(blob)
        m.execute(c.preload, "PRELOAD", C.PRELOAD_TAGS, c.stats["stream_preload"])
        m.set_x(layout.pack_batch(x64[:8], 8))
        m.execute(c.infer, "INFER", C.INFER_TAGS, stream)

    infer_with(segs)
    with pytest.raises(isasim.HazardError, match="host stream"):
        infer_with(segs[::-1])                       # weights pushed before the inputs
    with pytest.raises(isasim.HazardError, match="host stream"):
        infer_with(segs[:1])                         # stream ends early
    with pytest.raises(isasim.HazardError, match="unread"):
        infer_with(segs + [compiler.Segment(C.BASE_W, 0, 64)])   # extra data pushed


# --------------------------------------------------------------------------
# Verilator
# --------------------------------------------------------------------------
@needs_verilator
def test_rtl_lint_clean():
    assert rtlsim.lint() == ""


def _check(q, x, blob, P, prefetch, B, throttle=1, stall=0, n=None, seed=C.SEED):
    """Run one configuration on the RTL; assert logits, DDR bytes and (unstalled) cycles."""
    n = (2 * B if n is None else n)
    x = x[:n - n % B]
    ref = golden.mlp(x, q)[3]
    c = compiler.compile(P, prefetch, B, q)
    logits, st = rtlsim.run(c.preload, c.infer, blob, layout.batches(x, B),
                            throttle=throttle, stall=stall, seed=seed)
    what = f"P={P} prefetch={prefetch} B={B} N={throttle} stall={stall}"
    assert (logits == ref).all(), f"RTL != golden: {what}"
    assert st["preload"]["ddr_bytes"] == c.stats["ddr_bytes_preload"], what
    assert all(b["ddr_bytes"] == c.stats["ddr_bytes_per_batch"] for b in st["batches"]), what
    if stall == 0:
        # the hardware counters are data-independent and perfmodel predicts them exactly
        assert st["preload"] == perfmodel.predict_cycles(c.preload, throttle), what
        want = perfmodel.predict_cycles(c.infer, throttle)
        for b in st["batches"]:
            assert b == want, what
    return st


@needs_verilator
def test_rtl_equals_golden_every_config(q, x64, blob):
    """All 19 configs: logits bit-exact, DDR bytes and every cycle counter as predicted."""
    for cfg in harness.configs():
        _check(q, x64, blob, cfg.P, cfg.prefetch, cfg.B, n=16)


@needs_verilator
def test_rtl_demo_all_golden_images(q, x64, blob):
    _check(q, x64, blob, C.DEMO_P, C.DEMO_PREFETCH, C.DEMO_B, n=C.N_GOLDEN_IMAGES)
    _check(q, x64, blob, 0, True, 8, n=C.N_GOLDEN_IMAGES)


@needs_verilator
@pytest.mark.parametrize("P,prefetch,B,throttle,stall", [
    (0, True, 1, 1, 0), (0, False, 1, 3, 0), (333, True, 3, 1, 0), (517, False, 5, 2, 0),
    (790, True, 7, 5, 0), (768, True, 8, 1, 0), (769, False, 6, 4, 0), (1, False, 2, 1, 0),
    (799, True, 8, 16, 0), (32, True, 8, 64, 0),
    # the host withholds data at random: results must not change
    (0, True, 8, 1, 37), (0, False, 8, 3, 50), (400, True, 4, 1, 80), (800, True, 1, 7, 91),
])
def test_rtl_batch_sizes_throttles_and_stalls(q, x64, blob, P, prefetch, B, throttle, stall):
    _check(q, x64, blob, P, prefetch, B, throttle, stall, seed=C.SEED + P + stall)


@needs_verilator
def test_rtl_throttle_slows_streaming_only(q, x64, blob):
    """Sanity on the experiment's knobs, measured on the RTL."""
    def total(P, pf, thr):
        return _check(q, x64, blob, P, pf, 8, thr, n=8)["batches"][0]["cycles_total"]

    assert total(0, True, 4) > total(0, True, 1)          # throttling hurts when streaming
    assert total(0, False, 1) > total(0, True, 1)         # prefetch helps
    assert total(0, True, 1) > total(800, True, 1)        # pinning helps
    # with everything pinned, the 8x8 array never idles between tiles: 800 tiles x 8 rows
    pinned = _check(q, x64, blob, 800, True, 8, 1, n=8)["batches"][0]
    assert pinned["cycles_active"] == C.N_TILES * 8
    assert pinned["cycles_wstall"] < 0.01 * pinned["cycles_total"]


# --------------------------------------------------------------------------
# Random programs: RTL == isasim on things MNIST never exercises
# --------------------------------------------------------------------------
HB, X2 = C.HBUF, 896          # AMEM regions used by the random programs
N_BIAS_BLOCKS = N_BLOCKS = C.N1_TILES + C.N2_TILES


def _random_blob(rng, small: bool) -> bytes:
    """Random weights and biases: full int8 range and large biases, or tiny values
    (so that shifts near 0 give results that are not saturated)."""
    n_bias = C.N_HID + C.N_OUT_PAD
    if small:
        tiles = rng.integers(-1, 2, C.BLOB_TILE_BYTES, dtype=np.int64).astype(np.int8)
        bias = rng.integers(-60, 61, n_bias).astype("<i4")
    else:
        tiles = rng.integers(-128, 128, C.BLOB_TILE_BYTES, dtype=np.int64).astype(np.int8)
        scale = rng.choice([2**8, 2**16, 2**24, 2**29], n_bias)
        bias = (rng.uniform(-1, 1, n_bias) * scale).astype("<i4")
    return tiles.tobytes() + bias.tobytes()


def _random_program(rng, small: bool, rows1: int | None = None, fixed_shift: int | None = None):
    """A legal program with rows up to 16, any shift, and a DMA racing ACTIVATE."""
    e = isa.encode
    L1 = int(rng.integers(2, 13))           # lines (64 B) of X1 -> AMEM[0 : 8*L1]
    L2 = int(rng.integers(2, 17))           # lines of X2 -> AMEM[896 : 896 + 8*L2]
    R1 = int(rng.integers(1, C.MAX_ROWS + 1)) if rows1 is None else rows1

    def shift() -> int:
        if fixed_shift is not None:
            return fixed_shift
        if small:
            return int(rng.integers(0, 5))
        return int(rng.integers(6, 15)) if rng.random() < 0.6 else int(rng.integers(0, 32))

    def bias() -> int:
        return C.BIAS1 + C.BIAS_BLOCK_WORDS * int(rng.integers(0, N_BIAS_BLOCKS))

    def block(rows: int, sources: list[tuple[int, int]]) -> list[int]:
        out = []
        for k in range(int(rng.integers(1, 6))):
            lo, words = sources[int(rng.integers(0, len(sources)))]
            out.append(e("LOAD_W", waddr=C.TILE_WORDS * int(rng.integers(0, C.N_TILES))))
            out.append(e("MATMUL", swap=1, accum=int(k > 0), rows=rows,
                         xaddr=lo + int(rng.integers(0, words - rows + 1))))
        return out

    prog = [e("DMA_LOAD", tag=2, dst=C.DST_AMEM, base=C.BASE_X, addr=C.XBUF, len64=L1, ddr_off=0),
            e("WAIT", tag=2)]
    prog += block(R1, [(C.XBUF, 8 * L1)])
    # this DMA writes AMEM while the ACTIVATE below writes AMEM: the sink must give way
    prog.append(e("DMA_LOAD", tag=3, dst=C.DST_AMEM, base=C.BASE_X, addr=X2, len64=L2,
                  ddr_off=C.DDR_ALIGN * L1))
    prog.append(e("ACTIVATE", relu=int(rng.integers(0, 2)), out=0, rows=R1, dst=HB,
                  bias=bias(), shift=shift()))
    prog.append(e("WAIT", tag=3))
    ra = int(rng.integers(1, C.OUT_WORDS + 1))
    for rows, dst in ((ra, 0), (C.OUT_WORDS - ra, ra)):
        if rows == 0:
            continue
        sources = [(C.XBUF, 8 * L1), (X2, 8 * L2)] + ([(HB, R1)] if R1 >= rows else [])
        prog += block(rows, sources)
        prog.append(e("ACTIVATE", relu=int(rng.integers(0, 2)), out=1, rows=rows, dst=dst,
                      bias=bias(), shift=shift()))
    prog.append(e("HALT"))
    return prog, C.DDR_ALIGN * (L1 + L2)


@needs_verilator
def test_rtl_equals_isasim_on_random_programs():
    """Negative inputs, -128 weights, 16 rows, shifts 0..31, saturation, OUT and AMEM writes."""
    rng = np.random.default_rng(C.SEED)
    preload = compiler.gen_preload(C.N_TILES)
    seen_shifts, seen_rows = set(), set()
    # (small values, rows of the first block, shift for every ACTIVATE); None = random
    corners = [(True, C.MAX_ROWS, 0), (True, 1, None), (False, None, C.SHIFT_MAX),
               (False, C.MAX_ROWS, None)]
    for case in range(30):
        small, rows1, fixed_shift = corners[case] if case < len(corners) else (case % 4 == 0,
                                                                               None, None)
        blob = _random_blob(rng, small)
        infer, x_bytes = _random_program(rng, small, rows1, fixed_shift)
        for d in map(isa.decode, infer):
            if d["op"] == "ACTIVATE":
                seen_shifts.add(d["shift"])
                seen_rows.add(d["rows"])
        segs = compiler.stream_segments(infer)
        m = isasim.Machine(blob)
        m.execute(preload, "PRELOAD", C.PRELOAD_TAGS, compiler.stream_segments(preload))
        want, streams, unsat = [], [], 0
        for _ in range(2):
            lo, hi = (-3, 4) if small else (-128, 128)
            x = rng.integers(lo, hi, x_bytes, dtype=np.int64).astype(np.int8).tobytes()
            m.set_x(x)
            m.execute(infer, "INFER", C.INFER_TAGS, segs)
            want.append(m.mem["OUT"].copy())
            unsat += int(((want[-1] > C.ACT_MIN) & (want[-1] < C.ACT_MAX) & (want[-1] != 0)).sum())
            streams.append(compiler.stream_bytes(segs, {C.BASE_W: blob, C.BASE_X: x}))
        pre = compiler.stream_bytes(compiler.stream_segments(preload), {C.BASE_W: blob})
        got, _ = rtlsim.run_raw(preload + infer, len(preload), pre, streams, C.OUT_WORDS,
                                throttle=int(rng.integers(1, 6)),
                                stall=int(rng.choice([0, 0, 30, 70])), seed=C.SEED + case)
        assert (got == np.stack(want)).all(), f"case {case}: RTL != isasim\n{isa.disasm(infer)}"
        if case == 0:
            assert unsat > 50, "the shift = 0 case must produce unsaturated outputs"
    assert {0, C.SHIFT_MAX} <= seen_shifts and {1, C.MAX_ROWS} <= seen_rows


@needs_verilator
def test_rtl_stops_on_unknown_opcode():
    with pytest.raises(rtlsim.RtlSimError, match="bad opcode at pc 1"):
        rtlsim.run_raw([isa.encode("NOP"), 0x7 << 60, isa.encode("HALT")], 0, b"", [], 0)
