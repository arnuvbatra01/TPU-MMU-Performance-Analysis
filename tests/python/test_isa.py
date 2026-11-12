"""Acceptance test 6: encode/decode round trip and range checks."""
from __future__ import annotations

import pytest

from MNIST import config as C
from MNIST import isa


def _random_fields(op, rng):
    f = {}
    for name, hi, lo in C.FIELDS[op]:
        off = C.FIELD_OFFSET.get(name, 0)
        f[name] = int(rng.integers(0, 1 << (hi - lo + 1))) + off
    return f


@pytest.mark.parametrize("op", list(C.OPCODES))
def test_6_round_trip_random(op, rng):
    for _ in range(500):
        f = _random_fields(op, rng)
        w = isa.encode(op, **f)
        assert 0 <= w < 2**64 and w >> 60 == C.OPCODES[op]
        d = isa.decode(w)
        assert d.pop("op") == op and d == f
    # extremes
    lo = {n: C.FIELD_OFFSET.get(n, 0) for n, _, _ in C.FIELDS[op]}
    hi = {n: C.FIELD_OFFSET.get(n, 0) + (1 << (h - l + 1)) - 1 for n, h, l in C.FIELDS[op]}
    for f in (lo, hi):
        assert isa.fields_of(isa.decode(isa.encode(op, **f))) == f


@pytest.mark.parametrize("op", [o for o in C.OPCODES if C.FIELDS[o]])
def test_6_out_of_range_raises(op):
    base = {n: C.FIELD_OFFSET.get(n, 0) for n, _, _ in C.FIELDS[op]}
    for name, hi, lo in C.FIELDS[op]:
        off = C.FIELD_OFFSET.get(name, 0)
        for bad in (off - 1, off + (1 << (hi - lo + 1))):
            with pytest.raises(isa.IsaError):
                isa.encode(op, **{**base, name: bad})


def test_missing_and_unknown_fields_raise():
    with pytest.raises(isa.IsaError):
        isa.encode("WAIT")
    with pytest.raises(isa.IsaError):
        isa.encode("WAIT", tag=1, foo=2)
    with pytest.raises(isa.IsaError):
        isa.encode("BOGUS")


def test_decode_rejects_unused_bits_and_bad_opcode():
    with pytest.raises(isa.IsaError):
        isa.decode(isa.encode("WAIT", tag=3) | 1)          # unused bit 0
    with pytest.raises(isa.IsaError):
        isa.decode(0xF000000000000001)                      # HALT with junk
    with pytest.raises(isa.IsaError):
        isa.decode(0x6 << 60)                               # undefined opcode


def test_known_encodings():
    assert isa.encode("HALT") == 0xF000000000000000
    assert isa.encode("NOP") == 0
    assert isa.encode("WAIT", tag=0xA) == 0x2A00000000000000
    assert isa.encode("LOAD_W", waddr=0x1A00) == 0x3000000000001A00
    # rows stored as rows-1: rows=8 -> 7 in [57:54]
    assert isa.encode("MATMUL", swap=1, accum=0, rows=8, xaddr=0) == (0x4 << 60) | (1 << 59) | (7 << 54)
    w = isa.encode("DMA_LOAD", tag=1, dst=1, base=0, addr=848, len64=5, ddr_off=51200)
    assert w == (1 << 60) | (1 << 56) | (1 << 55) | (848 << 41) | (5 << 29) | 51200
    w = isa.encode("ACTIVATE", relu=1, out=0, rows=1, dst=784, bias=848, shift=11)
    assert w == (5 << 60) | (1 << 59) | (784 << 44) | (848 << 34) | (11 << 29)


def test_asm_disasm_round_trip(rng):
    prog = [isa.encode(op, **_random_fields(op, rng)) for op in C.OPCODES for _ in range(20)]
    text = isa.disasm(prog)
    assert isa.asm(text) == prog


def test_asm_symbols_and_comments():
    prog = isa.asm("""
        ; preload
        DMA_LOAD tag=0 dst=WMEM base=W addr=0 len64=800 ddr_off=0   ; pins
        wait tag=0x0
        HALT
    """)
    assert isa.decode(prog[0])["len64"] == 800 and isa.decode(prog[0])["dst"] == C.DST_WMEM
    assert [isa.decode(w)["op"] for w in prog] == ["DMA_LOAD", "WAIT", "HALT"]
    with pytest.raises(isa.IsaError):
        isa.asm("WAIT tag=16")
    with pytest.raises(isa.IsaError):
        isa.asm("WAIT 3")
