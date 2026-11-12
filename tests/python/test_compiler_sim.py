"""Acceptance tests 7-10: static checks, isasim == golden, hazards, DDR bytes."""
from __future__ import annotations

import pytest

from MNIST import compiler, golden, harness, isa, isasim, layout
from MNIST import config as C

CONFIGS = harness.configs()
ALL_PROGRAMS = sorted({(c.P, c.prefetch, B) for c in CONFIGS for B in (1, 8)})


def _ops(prog):
    return [isa.decode(w)["op"] for w in prog]


# ---------------------------------------------------------------- test 7
def test_7_nineteen_configs():
    assert len(CONFIGS) == 19
    assert CONFIGS[-1] == C.DEMO_CONFIG and C.DEMO_CONFIG.P == 800 and C.DEMO_CONFIG.B == 1


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: c.id)
def test_7_static_checks_pass(cfg, q):
    c = compiler.compile(cfg.P, cfg.prefetch, cfg.B, q)
    assert compiler.check_compiled(c) == []
    assert c.stats["n_total"] <= C.IMEM_INSTRS
    mi = c.stats["mix_infer"]
    assert mi["LOAD_W"] == mi["MATMUL"] == 800 and mi["ACTIVATE"] == 10 and mi["HALT"] == 1
    assert mi["DMA_LOAD"] == mi["WAIT"] == 1 + c.stats["n_chunks"]
    assert 1600 < c.stats["n_infer"] < 1700
    assert _ops(c.preload)[-1] == "HALT" and _ops(c.infer)[-1] == "HALT"


def test_preload_matches_guide(q):
    pre = compiler.compile(300, True, 8, q).preload
    assert isa.disasm(pre).split("\n")[0].startswith(
        "DMA_LOAD tag=0 dst=WMEM base=W addr=0 len64=300 ddr_off=0")
    assert _ops(pre) == ["DMA_LOAD", "DMA_LOAD", "WAIT", "WAIT", "HALT"]
    assert _ops(compiler.compile(0, True, 8, q).preload) == ["DMA_LOAD", "WAIT", "HALT"]


def test_infer_structure(q):
    c = compiler.compile(0, True, 8, q)
    d = [isa.decode(w) for w in c.infer]
    assert d[0] == {"op": "DMA_LOAD", "tag": 2, "dst": 1, "base": 1, "addr": 0, "len64": 98,
                    "ddr_off": 0}
    assert d[1]["op"] == "DMA_LOAD" and d[1]["tag"] == 3 and d[1]["addr"] == C.STAGE0
    assert d[2] == {"op": "WAIT", "tag": 2}
    acts = [x for x in d if x["op"] == "ACTIVATE"]
    assert [a["dst"] for a in acts] == [784 + 8 * n for n in range(8)] + [0, 8]
    assert [a["bias"] for a in acts] == [848 + 4 * n for n in range(8)] + [880, 884]
    assert [a["relu"] for a in acts] == [1] * 8 + [0] * 2
    assert {a["shift"] for a in acts[:8]} == {q.s1} and {a["shift"] for a in acts[8:]} == {q.s2}
    # prefetch: chunk c in STAGE[c % 2]
    dmas = [x for x in d if x["op"] == "DMA_LOAD"][1:]
    assert [x["addr"] for x in dmas[:4]] == [C.STAGE0, C.STAGE1, C.STAGE0, C.STAGE1]
    assert all(x["addr"] == C.STAGE0 for x in
               [isa.decode(w) for w in compiler.compile(0, False, 8, q).infer]
               if x["op"] == "DMA_LOAD" and x["dst"] == C.DST_WMEM)
    tags = [x["tag"] for x in d if x["op"] == "DMA_LOAD"]
    assert all(2 <= t <= 15 for t in tags) and tags[:15] == list(range(2, 16)) + [2]


def test_check_detects_violations(q):
    good = compiler.compile(100, True, 8, q).infer
    e = isa.encode
    # obligation 4: two LOAD_W in a row
    i = _ops(good).index("LOAD_W")
    assert compiler.check(good[:i + 1] + good[i:])
    # obligation 4: swap = 0
    j = _ops(good).index("MATMUL")
    bad = list(good)
    bad[j] = e("MATMUL", swap=0, accum=0, rows=8, xaddr=0)
    assert any("swap = 0" in v for v in compiler.check(bad))
    # obligation 5: first MATMUL of a block with accum = 1
    bad = list(good)
    bad[j] = e("MATMUL", swap=1, accum=1, rows=8, xaddr=0)
    assert any("obligation 5" in v for v in compiler.check(bad))
    # obligation 6: missing HALT, misaligned / empty DMA
    assert compiler.check(good[:-1])
    bad = [e("DMA_LOAD", tag=2, dst=1, base=1, addr=0, len64=1, ddr_off=8),
           e("WAIT", tag=2), e("HALT")]
    assert any("aligned" in v for v in compiler.check(bad))
    bad = [e("DMA_LOAD", tag=2, dst=1, base=1, addr=0, len64=0, ddr_off=0),
           e("WAIT", tag=2), e("HALT")]
    assert any("len64" in v for v in compiler.check(bad))
    # obligation 3: tag reissued before WAIT; PRELOAD-only tag in INFER
    bad = [e("DMA_LOAD", tag=2, dst=1, base=1, addr=0, len64=1, ddr_off=0),
           e("DMA_LOAD", tag=2, dst=1, base=1, addr=8, len64=1, ddr_off=0),
           e("WAIT", tag=2), e("HALT")]
    assert any("reissued" in v for v in compiler.check(bad))
    assert compiler.check([e("DMA_LOAD", tag=0, dst=1, base=1, addr=0, len64=1, ddr_off=0),
                           e("WAIT", tag=0), e("HALT")], C.INFER_TAGS)


# ---------------------------------------------------------------- test 8 + 10
@pytest.mark.parametrize("P,prefetch,B", ALL_PROGRAMS,
                         ids=lambda v: str(v))
def test_8_10_isasim_equals_golden(P, prefetch, B, q, blob, x64):
    c = compiler.compile(P, prefetch, B, q)
    _, h_ref, _, ref = golden.mlp(x64, q)
    logits, st = isasim.run(c.preload, c.infer, blob, layout.batches(x64, B))
    assert logits.shape == (len(x64), C.N_OUT_PAD)
    assert (logits == ref).all()
    assert (st["h"] == h_ref).all()
    # test 10: simulator DDR bytes == compiler prediction
    assert st["ddr_bytes_preload"] == c.stats["ddr_bytes_preload"]
    assert st["ddr_bytes_per_batch"] == [c.stats["ddr_bytes_per_batch"]] * (len(x64) // B)
    assert c.stats["ddr_bytes_per_batch"] == 64 * (800 - P) + 64 * -(-784 * B // 64)
    assert st["mix_infer"] == c.stats["mix_infer"] and st["mix_preload"] == c.stats["mix_preload"]


def test_sim_accepts_packed_bytes(q, blob, x64):
    c = compiler.compile(400, True, 8, q)
    packed = [layout.pack_batch(b, 8) for b in layout.batches(x64[:16], 8)]
    a, _ = isasim.run(c.preload, c.infer, blob, packed)
    assert (a == golden.mlp(x64[:16], q)[3]).all()


# ---------------------------------------------------------------- test 9
HAZARD_CONFIGS = [(0, True, 8), (0, False, 8), (400, True, 8), (700, False, 8),
                  (800, True, 8), (800, True, 1), (16, True, 1)]


def _run_one(pre, inf, blob, x, B):
    isasim.run(pre, inf, blob, layout.batches(x[:B], B))


@pytest.mark.parametrize("P,prefetch,B", HAZARD_CONFIGS, ids=lambda v: str(v))
def test_9_deleting_any_wait_is_caught(P, prefetch, B, q, blob, x64):
    c = compiler.compile(P, prefetch, B, q)
    for name in ("preload", "infer"):
        prog = getattr(c, name)
        waits = [i for i, op in enumerate(_ops(prog)) if op == "WAIT"]
        assert waits
        for i in waits:
            mutated = prog[:i] + prog[i + 1:]
            pre, inf = (mutated, c.infer) if name == "preload" else (c.preload, mutated)
            with pytest.raises(isasim.HazardError):
                _run_one(pre, inf, blob, x64, B)
            assert compiler.check(mutated), f"static check missed deleted WAIT at {name}[{i}]"


def _staging_moves(c):
    """Yield INFER variants with one staging DMA_LOAD moved just before the last
    LOAD_W that reads the same slot's previous contents."""
    d = [isa.decode(w) for w in c.infer]
    for i, x in enumerate(d):
        if x["op"] != "DMA_LOAD" or x["dst"] != C.DST_WMEM:
            continue
        slot = x["addr"]
        last = max((j for j in range(i) if d[j]["op"] == "LOAD_W"
                    and slot <= d[j]["waddr"] < slot + C.STAGE_WORDS), default=None)
        if last is None:
            continue  # slot had no previous contents
        prog = list(c.infer)
        w = prog.pop(i)
        prog.insert(last, w)
        yield i, prog


@pytest.mark.parametrize("P,prefetch", [(0, True), (0, False), (500, True), (600, False)])
def test_9_early_staging_dma_is_caught(P, prefetch, q, blob, x64):
    c = compiler.compile(P, prefetch, 8, q)
    moves = list(_staging_moves(c))
    assert moves
    for i, prog in moves:
        with pytest.raises(isasim.HazardError):
            _run_one(c.preload, prog, blob, x64, 8)
        assert compiler.check(prog), f"static check missed early DMA at infer[{i}]"


def test_sim_rejects_other_violations(q, blob, x64):
    c = compiler.compile(800, True, 8, q)
    ops = _ops(c.infer)
    j = ops.index("MATMUL")
    # MATMUL without its LOAD_W
    with pytest.raises(isasim.HazardError):
        _run_one(c.preload, c.infer[:j - 1] + c.infer[j:], blob, x64, 8)
    # ACTIVATE removed -> next block's accum = 0 would discard it
    a = ops.index("ACTIVATE")
    with pytest.raises(isasim.HazardError):
        _run_one(c.preload, c.infer[:a] + c.infer[a + 1:], blob, x64, 8)
    # INFER without PRELOAD reads never-written pinned weights
    with pytest.raises(isasim.HazardError):
        _run_one([isa.encode("HALT")], c.infer, blob, x64, 8)
    # Program larger than IMEM
    with pytest.raises(isasim.HazardError):
        _run_one(c.preload, [isa.encode("NOP")] * C.IMEM_INSTRS + c.infer, blob, x64, 8)
