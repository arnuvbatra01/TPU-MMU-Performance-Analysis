"""PRELOAD / INFER program generation and static compiler-obligation checks.

compile(P, prefetch, B, q) -> Compiled(preload, infer, memmap, stats)
check(prog) -> list of violation strings (empty = clean)

Tiles 0..P-1 are pinned in WMEM by PRELOAD; tiles P..799 stream through two
32-tile staging slots, in stream order, chunk c in STAGE[c % 2] (prefetch on)
or always STAGE0 (prefetch off).

Host-pushed DMA (spec 1.1.0): the ARM sends the DDR data over one AXI-Stream
and the hardware hands it to the DMA_LOADs in issue order. stream_segments(prog)
lists what to send for one run of a program, in order.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, NamedTuple

from . import config as C
from . import isa, layout
from .golden import QModel


class Compiled(NamedTuple):
    preload: list[int]
    infer: list[int]
    memmap: dict
    stats: dict


def memmap(P: int, B: int) -> dict:
    """Word-address map for one configuration: {region: (memory, first, last_exclusive)}."""
    return {
        "PIN": ("WMEM", 0, C.TILE_WORDS * P),
        "STAGE0": ("WMEM", C.STAGE0, C.STAGE0 + C.STAGE_WORDS),
        "STAGE1": ("WMEM", C.STAGE1, C.STAGE1 + C.STAGE_WORDS),
        "XBUF": ("AMEM", C.XBUF, C.XBUF + C.K1_TILES * B),
        "HBUF": ("AMEM", C.HBUF, C.HBUF + C.N1_TILES * B),
        "BIAS1": ("AMEM", C.BIAS1, C.BIAS2),
        "BIAS2": ("AMEM", C.BIAS2, C.BIAS_END),
        "OUT": ("OUT", 0, C.N2_TILES * B),
    }


def input_len64(B: int) -> int:
    return math.ceil(C.N_IN * B / C.DDR_ALIGN)


def predicted_ddr_bytes(P: int, B: int) -> int:
    """DDR bytes read per INFER batch: streamed weights + the input batch."""
    return C.TILE_BYTES * (C.N_TILES - P) + C.DDR_ALIGN * input_len64(B)


def predicted_preload_bytes(P: int) -> int:
    return C.TILE_BYTES * P + C.BIAS_DMA_BYTES


def _validate(P: int, B: int) -> None:
    if not (0 <= P <= C.N_TILES):
        raise ValueError(f"P = {P} outside [0, {C.N_TILES}]")
    if not (1 <= B <= C.MAX_B):
        raise ValueError(f"B = {B} outside [1, {C.MAX_B}]")
    if C.TILE_WORDS * P > C.STAGE0:
        raise ValueError(f"P = {P} pinned tiles overlap the staging slots")


def gen_preload(P: int) -> list[int]:
    e = isa.encode
    prog = []
    if P > 0:
        prog.append(e("DMA_LOAD", tag=C.TAG_PRELOAD_PIN, dst=C.DST_WMEM, base=C.BASE_W,
                      addr=0, len64=P, ddr_off=0))
    prog.append(e("DMA_LOAD", tag=C.TAG_PRELOAD_BIAS, dst=C.DST_AMEM, base=C.BASE_W,
                  addr=C.BIAS1, len64=C.BIAS_DMA_BYTES // C.DDR_ALIGN,
                  ddr_off=C.BLOB_BIAS1_OFF))
    if P > 0:
        prog.append(e("WAIT", tag=C.TAG_PRELOAD_PIN))
    prog.append(e("WAIT", tag=C.TAG_PRELOAD_BIAS))
    prog.append(e("HALT"))
    return prog


def gen_infer(P: int, prefetch: bool, B: int, s1: int, s2: int) -> list[int]:
    e = isa.encode
    prog: list[int] = []
    tag_seq = iter(C.INFER_TAGS[i % len(C.INFER_TAGS)] for i in range(10**6))

    n_stream = C.N_TILES - P
    n_chunks = math.ceil(n_stream / C.CHUNK)

    def chunk_range(c: int) -> tuple[int, int]:
        first = P + C.CHUNK * c
        return first, min(first + C.CHUNK, C.N_TILES)

    def slot(c: int) -> int:
        return C.STAGES[c % 2] if prefetch else C.STAGE0

    def dma_chunk(c: int, tag: int) -> int:
        first, end = chunk_range(c)
        return e("DMA_LOAD", tag=tag, dst=C.DST_WMEM, base=C.BASE_W, addr=slot(c),
                 len64=end - first, ddr_off=C.TILE_BYTES * first)

    x_tag = next(tag_seq)
    prog.append(e("DMA_LOAD", tag=x_tag, dst=C.DST_AMEM, base=C.BASE_X, addr=C.XBUF,
                  len64=input_len64(B), ddr_off=0))
    chunk_tags: dict[int, int] = {}
    if n_chunks and prefetch:
        chunk_tags[0] = next(tag_seq)
        prog.append(dma_chunk(0, chunk_tags[0]))
    prog.append(e("WAIT", tag=x_tag))

    for t in range(C.N_TILES):
        lyr, n, k = layout.tile_coords(t)
        if t < P:
            waddr = C.TILE_WORDS * t
        else:
            c, i = divmod(t - P, C.CHUNK)
            if i == 0:  # first tile of chunk c
                if prefetch:
                    prog.append(e("WAIT", tag=chunk_tags.pop(c)))
                    if c + 1 < n_chunks:
                        chunk_tags[c + 1] = next(tag_seq)
                        prog.append(dma_chunk(c + 1, chunk_tags[c + 1]))
                else:
                    tag = next(tag_seq)
                    prog.append(dma_chunk(c, tag))
                    prog.append(e("WAIT", tag=tag))
            waddr = slot(c) + C.TILE_WORDS * i
        prog.append(e("LOAD_W", waddr=waddr))
        xaddr = (C.XBUF + k * B) if lyr == 1 else (C.HBUF + k * B)
        prog.append(e("MATMUL", swap=1, accum=int(k > 0), rows=B, xaddr=xaddr))
        last_k = (C.K1_TILES if lyr == 1 else C.K2_TILES) - 1
        if k == last_k:
            if lyr == 1:
                prog.append(e("ACTIVATE", relu=1, out=0, rows=B, dst=C.HBUF + n * B,
                              bias=C.BIAS1 + C.BIAS_BLOCK_WORDS * n, shift=s1))
            else:
                prog.append(e("ACTIVATE", relu=0, out=1, rows=B, dst=n * B,
                              bias=C.BIAS2 + C.BIAS_BLOCK_WORDS * n, shift=s2))
    assert not chunk_tags
    prog.append(e("HALT"))
    return prog


class Segment(NamedTuple):
    """A contiguous run of DDR bytes the ARM pushes: `nbytes` from buffer `base` at `off`."""
    base: int      # C.BASE_W (weight blob) or C.BASE_X (input batch)
    off: int
    nbytes: int


def stream_segments(prog: Iterable[int]) -> list[Segment]:
    """The data one run of `prog` consumes from the host stream, in order.

    One entry per DMA_LOAD, in issue order, with neighbours merged when they
    are contiguous in the same DDR buffer. The hardware counts beats and
    ignores TLAST, so the ARM may send each segment as its own transfer or
    copy them back to back into one buffer and send that as one transfer.
    """
    segs: list[Segment] = []
    for w in prog:
        d = isa.decode(w)
        if d["op"] != "DMA_LOAD":
            continue
        n = d["len64"] * C.DDR_ALIGN
        if segs and segs[-1].base == d["base"] and segs[-1].off + segs[-1].nbytes == d["ddr_off"]:
            segs[-1] = segs[-1]._replace(nbytes=segs[-1].nbytes + n)
        else:
            segs.append(Segment(d["base"], d["ddr_off"], n))
    return segs


def stream_bytes(segments: Iterable[Segment], ddr: dict[int, bytes]) -> bytes:
    """Concatenate the segments' bytes; ddr maps base -> that DDR buffer."""
    out = bytearray()
    for s in segments:
        src = ddr[s.base]
        if s.off + s.nbytes > len(src):
            raise ValueError(f"segment {s} runs past its {len(src)}-byte buffer")
        out += src[s.off:s.off + s.nbytes]
    return bytes(out)


def mix(prog: Iterable[int]) -> dict[str, int]:
    cnt = Counter(isa.decode(w)["op"] for w in prog)
    return {op: cnt.get(op, 0) for op in C.OPCODES}


def compile(P: int, prefetch: bool, B: int, q: QModel) -> Compiled:  # noqa: A001
    """Generate PRELOAD and INFER for pinned count P, prefetch on/off, batch B."""
    _validate(P, B)
    preload = gen_preload(P)
    infer = gen_infer(P, prefetch, B, q.s1, q.s2)
    stats = {
        "P": P, "prefetch": bool(prefetch), "B": B,
        "n_chunks": math.ceil((C.N_TILES - P) / C.CHUNK),
        "n_preload": len(preload), "n_infer": len(infer),
        "n_total": len(preload) + len(infer), "pc_infer": len(preload),
        "mix_preload": mix(preload), "mix_infer": mix(infer),
        "ddr_bytes_preload": predicted_preload_bytes(P),
        "ddr_bytes_per_batch": predicted_ddr_bytes(P, B),
        "weight_bytes_per_batch": C.TILE_BYTES * (C.N_TILES - P),
        "input_bytes_per_batch": C.DDR_ALIGN * input_len64(B),
        "stream_preload": stream_segments(preload),
        "stream_infer": stream_segments(infer),
    }
    return Compiled(preload, infer, memmap(P, B), stats)


# --------------------------------------------------------------------------
# Static checks (compiler obligations 1-6). Data-free: tracks only which word
# ranges have a DMA in flight, the shadow-register state and block structure.
# --------------------------------------------------------------------------
MEM_SIZE = {"WMEM": C.WMEM_WORDS, "AMEM": C.AMEM_WORDS, "OUT": C.OUT_WORDS}
DDR_SIZE = {C.BASE_W: C.BLOB_BYTES, C.BASE_X: layout.batch_bytes(C.MAX_B)}


@dataclass
class _State:
    pending: dict = field(default_factory=dict)   # tag -> (mem, lo, hi)
    shadow_full: bool = False
    block_open: bool = False
    block_rows: int = 0
    halted: bool = False


def dma_guard_range(mem: str, lo: int, hi: int) -> tuple[int, int]:
    """Words treated as in flight while a DMA into [lo, hi) is pending.

    Obligation 2 is per staging slot: a DMA into a slot conflicts with every
    LOAD_W of that slot's previous contents, even words a short final chunk
    does not overwrite. So a DMA touching a slot guards the whole slot.
    """
    if mem == "WMEM":
        for s in C.STAGES:
            if lo < s + C.STAGE_WORDS and s < hi:
                lo, hi = min(lo, s), max(hi, s + C.STAGE_WORDS)
    return lo, hi


def _overlap(st: _State, mem: str, lo: int, hi: int) -> list[int]:
    return [t for t, (m, a, b) in st.pending.items() if m == mem and a < hi and lo < b]


def check(prog: list[int], tags: Iterable[int] | None = None) -> list[str]:
    """Return every compiler-obligation violation in one program (empty = OK)."""
    allowed = set(range(C.N_TAGS) if tags is None else tags)
    v: list[str] = []
    st = _State()

    def bad(pc: int, msg: str) -> None:
        v.append(f"pc {pc}: {msg}")

    def read(pc: int, mem: str, lo: int, n: int, what: str) -> None:
        if lo < 0 or lo + n > MEM_SIZE[mem]:
            bad(pc, f"{what} reads {mem}[{lo}:{lo + n}] out of range")
        for t in _overlap(st, mem, lo, lo + n):
            bad(pc, f"{what} reads {mem}[{lo}:{lo + n}] before WAIT on tag {t} (obligations 1/2)")

    for pc, word in enumerate(prog):
        if st.halted:
            bad(pc, "instruction after HALT")
            break
        try:
            d = isa.decode(word)
        except isa.IsaError as ex:
            bad(pc, f"undecodable: {ex} (obligation 6)")
            continue
        op = d["op"]
        if op == "DMA_LOAD":
            mem = "WMEM" if d["dst"] == C.DST_WMEM else "AMEM"
            lo, n = d["addr"], d["len64"] * C.TILE_WORDS
            if d["len64"] < 1:
                bad(pc, "len64 = 0 (obligation 6)")
            if d["ddr_off"] % C.DDR_ALIGN:
                bad(pc, f"ddr_off {d['ddr_off']} not 64-byte aligned (obligation 6)")
            if d["ddr_off"] + d["len64"] * C.DDR_ALIGN > DDR_SIZE[d["base"]]:
                bad(pc, "DMA reads past the end of its DDR buffer")
            if lo + n > MEM_SIZE[mem]:
                bad(pc, f"DMA writes {mem}[{lo}:{lo + n}] out of range")
            if d["tag"] not in allowed:
                bad(pc, f"tag {d['tag']} not allowed in this program (obligation 3)")
            if d["tag"] in st.pending:
                bad(pc, f"tag {d['tag']} reissued before WAIT (obligation 3)")
            g_lo, g_hi = dma_guard_range(mem, lo, lo + n)
            for t in _overlap(st, mem, g_lo, g_hi):
                bad(pc, f"DMA overlaps in-flight DMA tag {t}")
            st.pending[d["tag"]] = (mem, g_lo, g_hi)
        elif op == "WAIT":
            if d["tag"] not in st.pending:
                bad(pc, f"WAIT on tag {d['tag']} with no DMA in flight")
            st.pending.pop(d["tag"], None)
        elif op == "LOAD_W":
            read(pc, "WMEM", d["waddr"], C.TILE_WORDS, "LOAD_W")
            if st.shadow_full:
                bad(pc, "second LOAD_W without a MATMUL (obligation 4)")
            st.shadow_full = True
        elif op == "MATMUL":
            if not d["swap"]:
                bad(pc, "MATMUL with swap = 0 (obligation 4)")
            if not st.shadow_full:
                bad(pc, "MATMUL without a preceding LOAD_W (obligation 4)")
            st.shadow_full = False
            read(pc, "AMEM", d["xaddr"], d["rows"], "MATMUL")
            if d["accum"]:
                if not st.block_open:
                    bad(pc, "first MATMUL of a block has accum = 1 (obligation 5)")
                elif d["rows"] != st.block_rows:
                    bad(pc, "MATMUL rows differ within a block")
            elif st.block_open:
                bad(pc, "accum = 0 discards a block that was never ACTIVATEd (obligation 5)")
            st.block_open, st.block_rows = True, d["rows"]
        elif op == "ACTIVATE":
            if not st.block_open:
                bad(pc, "ACTIVATE without a MATMUL block (obligation 5)")
            elif d["rows"] > st.block_rows:
                bad(pc, "ACTIVATE rows exceed the block's MATMUL rows")
            read(pc, "AMEM", d["bias"], C.BIAS_BLOCK_WORDS, "ACTIVATE bias")
            mem = "OUT" if d["out"] else "AMEM"
            if d["dst"] + d["rows"] > MEM_SIZE[mem]:
                bad(pc, f"ACTIVATE writes {mem}[{d['dst']}:{d['dst'] + d['rows']}] out of range")
            for t in _overlap(st, mem, d["dst"], d["dst"] + d["rows"]):
                bad(pc, f"ACTIVATE writes a region with DMA tag {t} in flight")
            st.block_open = False
        elif op == "HALT":
            st.halted = True
            if st.pending:
                bad(pc, f"HALT with DMA tags {sorted(st.pending)} never WAITed")
            if st.shadow_full:
                bad(pc, "HALT with a LOAD_W never consumed by a MATMUL (obligation 4)")
            if st.block_open:
                bad(pc, "HALT with a MATMUL block never ACTIVATEd (obligation 5)")
    if not st.halted:
        v.append("program does not end in HALT (obligation 6)")
    return v


def check_compiled(c: Compiled) -> list[str]:
    """Check both programs of a configuration, their tag policy and IMEM fit."""
    v = [f"PRELOAD {m}" for m in check(c.preload, C.PRELOAD_TAGS)]
    v += [f"INFER {m}" for m in check(c.infer, C.INFER_TAGS)]
    if len(c.preload) + len(c.infer) > C.IMEM_INSTRS:
        v.append(f"PRELOAD + INFER = {len(c.preload) + len(c.infer)} > {C.IMEM_INSTRS} "
                 "instructions (obligation 6)")
    return v
