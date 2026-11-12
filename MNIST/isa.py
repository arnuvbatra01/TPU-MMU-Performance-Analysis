"""64-bit instruction encoding: encode, decode, disassemble and a text assembler.

Opcode in bits [63:60]; field positions come from config.FIELDS; unused bits
are always 0. Fields are semantic values: `rows` is the row count (1..16) and
is stored as rows-1. Every field is range-checked; overflow raises IsaError.

Assembly syntax (one instruction per line, `;` starts a comment):
    DMA_LOAD tag=0 dst=WMEM base=W addr=0 len64=800 ddr_off=0
    WAIT tag=0
    LOAD_W waddr=0x1a00
    MATMUL swap=1 accum=0 rows=8 xaddr=0
    ACTIVATE relu=1 out=0 rows=8 dst=784 bias=848 shift=11
    HALT
"""
from __future__ import annotations

from typing import Iterable

from . import config as C


class IsaError(ValueError):
    """Bad opcode, missing/unknown field, out-of-range value or nonzero unused bits."""


def _field_range(name: str, hi: int, lo: int) -> tuple[int, int]:
    off = C.FIELD_OFFSET.get(name, 0)
    return off, off + (1 << (hi - lo + 1)) - 1


def _opname(op: str | int) -> str:
    if isinstance(op, str):
        name = op.upper()
        if name not in C.OPCODES:
            raise IsaError(f"unknown opcode {op!r}")
        return name
    if op not in C.OPNAMES:
        raise IsaError(f"unknown opcode 0x{op:x}")
    return C.OPNAMES[op]


def encode(op: str | int, **fields: int) -> int:
    """Encode one instruction. All fields of the opcode are required."""
    name = _opname(op)
    spec = C.FIELDS[name]
    expected = {f for f, _, _ in spec}
    if set(fields) != expected:
        missing, extra = expected - set(fields), set(fields) - expected
        raise IsaError(f"{name}: missing {sorted(missing)} unknown {sorted(extra)}")
    word = C.OPCODES[name] << C.OPCODE_LO
    for f, hi, lo in spec:
        v = fields[f]
        if isinstance(v, bool):
            v = int(v)
        if not isinstance(v, int):
            try:
                v = int(v)  # numpy ints
            except (TypeError, ValueError) as e:
                raise IsaError(f"{name}.{f}: not an integer: {v!r}") from e
        vmin, vmax = _field_range(f, hi, lo)
        if not (vmin <= v <= vmax):
            raise IsaError(f"{name}.{f} = {v} outside [{vmin}, {vmax}]")
        word |= (v - C.FIELD_OFFSET.get(f, 0)) << lo
    return word


def used_mask(name: str) -> int:
    mask = ((1 << (C.OPCODE_HI - C.OPCODE_LO + 1)) - 1) << C.OPCODE_LO
    for _, hi, lo in C.FIELDS[name]:
        mask |= ((1 << (hi - lo + 1)) - 1) << lo
    return mask


def decode(word: int) -> dict:
    """Decode one instruction -> {'op': name, field: value, ...}."""
    word = int(word)
    if not (0 <= word < (1 << C.INSTR_BITS)):
        raise IsaError(f"0x{word:x} is not a 64-bit word")
    name = _opname(word >> C.OPCODE_LO)
    if word & ~used_mask(name) & ((1 << C.INSTR_BITS) - 1):
        raise IsaError(f"{name}: unused bits set in 0x{word:016x}")
    d = {"op": name}
    for f, hi, lo in C.FIELDS[name]:
        d[f] = ((word >> lo) & ((1 << (hi - lo + 1)) - 1)) + C.FIELD_OFFSET.get(f, 0)
    return d


def fields_of(d: dict) -> dict:
    return {k: v for k, v in d.items() if k != "op"}


def _fmt_field(f: str, v: int) -> str:
    sym = C.FIELD_SYMBOLS.get(f)
    if sym:
        for s, val in sym.items():
            if val == v:
                return f"{f}={s}"
    return f"{f}={v}"


def disasm_one(word: int) -> str:
    d = decode(word)
    parts = [d["op"]] + [_fmt_field(f, v) for f, v in fields_of(d).items()]
    return " ".join(parts)


def disasm(prog: Iterable[int], start_pc: int = 0) -> str:
    """Program -> assembly text (one line per instruction, PC as a comment)."""
    lines = []
    for i, w in enumerate(prog):
        lines.append(f"{disasm_one(w):<64} ; pc {start_pc + i}")
    return "\n".join(lines) + ("\n" if lines else "")


def _parse_value(f: str, s: str, lineno: int) -> int:
    sym = C.FIELD_SYMBOLS.get(f, {})
    if s.upper() in sym:
        return sym[s.upper()]
    try:
        return int(s, 0)
    except ValueError:
        raise IsaError(f"line {lineno}: bad value {s!r} for {f}") from None


def asm(text: str) -> list[int]:
    """Assembly text -> list of 64-bit words. Inverse of disasm()."""
    prog = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.split(";")[0].strip()
        if not line:
            continue
        op, *args = line.split()
        fields = {}
        for a in args:
            if "=" not in a:
                raise IsaError(f"line {lineno}: expected field=value, got {a!r}")
            f, v = a.split("=", 1)
            f = f.lower()
            if f in fields:
                raise IsaError(f"line {lineno}: duplicate field {f}")
            fields[f] = _parse_value(f, v, lineno)
        try:
            prog.append(encode(op, **fields))
        except IsaError as e:
            raise IsaError(f"line {lineno}: {e}") from None
    return prog
