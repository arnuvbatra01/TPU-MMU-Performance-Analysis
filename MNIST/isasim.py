"""ISA simulator with hazard detection.

Executes programs exactly as the instruction semantics define and fails loudly
(HazardError) on any compiler-obligation violation. Its logits must equal
golden.py bit for bit: compiler bugs show up as sim != golden, RTL bugs as
RTL != sim.

DMA model: DMA_LOAD captures its source bytes, poisons the destination words
(the whole staging slot for a staging DMA, per obligation 2) and clears
done[tag]; WAIT delivers the data, clears the poison and sets done[tag]. Any
read of a poisoned (or never-written) word raises HazardError.

Host-pushed stream (spec 1.1.0): the hardware gives each DMA_LOAD the next
bytes the ARM sends, whatever its ddr_off says. So when execute() is given the
segments the host will push, every DMA_LOAD must ask for exactly the next
bytes of that stream and HALT must leave none unread.

API: run(preload, infer, blob, batches) -> (logits int8 [N, 16], stats)
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from . import config as C
from . import golden, isa, layout
from .compiler import Segment, dma_guard_range, stream_segments


class HazardError(RuntimeError):
    """A compiler-obligation violation detected while executing."""

    def __init__(self, program: str, pc: int, msg: str) -> None:
        super().__init__(f"{program} pc {pc}: {msg}")
        self.program, self.pc, self.msg = program, pc, msg


@dataclass
class _Dma:
    mem: str
    addr: int
    data: np.ndarray  # int8 [words, 8]
    guard: tuple[int, int]  # poisoned word range (whole staging slot if any)


class Machine:
    """Architectural state of the accelerator."""

    def __init__(self, blob: bytes) -> None:
        if len(blob) != C.BLOB_BYTES:
            raise ValueError(f"blob is {len(blob)} B, expected {C.BLOB_BYTES}")
        self.ddr = {C.BASE_W: bytes(blob), C.BASE_X: b""}
        self.mem = {
            "WMEM": np.zeros((C.WMEM_WORDS, C.WORD_BYTES), np.int8),
            "AMEM": np.zeros((C.AMEM_WORDS, C.WORD_BYTES), np.int8),
            "OUT": np.zeros((C.OUT_WORDS, C.WORD_BYTES), np.int8),
        }
        self.poison = {m: np.zeros(len(a), bool) for m, a in self.mem.items()}
        self.written = {m: np.zeros(len(a), bool) for m, a in self.mem.items()}
        self.acc = np.zeros((C.ACC_ROWS, C.ARRAY_DIM), np.int64)
        self.shadow = np.zeros((C.ARRAY_DIM, C.ARRAY_DIM), np.int8)
        self.active = np.zeros((C.ARRAY_DIM, C.ARRAY_DIM), np.int8)
        self.shadow_full = False
        self.done = [True] * C.N_TAGS
        self.pending: dict[int, _Dma] = {}
        self.ddr_bytes = 0
        self.block_open = False
        self.block_rows = 0
        self.stream: list[Segment] | None = None   # what the host has left to push

    # ------------------------------------------------------------------
    def set_x(self, x_bytes: bytes) -> None:
        self.ddr[C.BASE_X] = bytes(x_bytes)

    def _read(self, prog: str, pc: int, mem: str, lo: int, n: int, what: str) -> np.ndarray:
        if lo < 0 or lo + n > len(self.mem[mem]):
            raise HazardError(prog, pc, f"{what} reads {mem}[{lo}:{lo + n}] out of range")
        if self.poison[mem][lo:lo + n].any():
            tags = [t for t, d in self.pending.items()
                    if d.mem == mem and d.guard[0] < lo + n and lo < d.guard[1]]
            raise HazardError(prog, pc, f"{what} reads poisoned {mem}[{lo}:{lo + n}] "
                                        f"(DMA tag {tags} not yet WAITed)")
        if not self.written[mem][lo:lo + n].all():
            raise HazardError(prog, pc, f"{what} reads never-written {mem}[{lo}:{lo + n}]")
        return self.mem[mem][lo:lo + n]

    def _write(self, prog: str, pc: int, mem: str, lo: int, rows: np.ndarray) -> None:
        n = len(rows)
        if lo < 0 or lo + n > len(self.mem[mem]):
            raise HazardError(prog, pc, f"write {mem}[{lo}:{lo + n}] out of range")
        if self.poison[mem][lo:lo + n].any():
            raise HazardError(prog, pc, f"write to {mem}[{lo}:{lo + n}] with a DMA in flight")
        self.mem[mem][lo:lo + n] = rows
        self.written[mem][lo:lo + n] = True

    # ------------------------------------------------------------------
    def execute(self, prog: Sequence[int], name: str, tags: Iterable[int] | None = None,
                stream: Iterable[Segment] | None = None) -> Counter:
        """Run one program to HALT. Returns the dynamic instruction mix.

        stream: the segments the host pushes for this run, in order (None = do
        not model the stream; each DMA_LOAD then reads DDR at its own ddr_off).
        """
        allowed = set(range(C.N_TAGS) if tags is None else tags)
        self.stream = None if stream is None else list(stream)
        counts: Counter = Counter()
        decoded = []
        for pc, w in enumerate(prog):
            try:
                decoded.append(isa.decode(w))
            except isa.IsaError as e:
                raise HazardError(name, pc, f"undecodable instruction: {e}") from None
        pc = 0
        while True:
            if pc >= len(decoded):
                raise HazardError(name, pc, "ran off the end of the program (no HALT)")
            if pc >= C.IMEM_INSTRS:
                raise HazardError(name, pc, "PC beyond IMEM")
            d = decoded[pc]
            op = d["op"]
            counts[op] += 1
            if op == "NOP":
                pass
            elif op == "DMA_LOAD":
                self._dma_load(name, pc, d, allowed)
            elif op == "WAIT":
                self._wait(name, pc, d["tag"])
            elif op == "LOAD_W":
                if self.shadow_full:
                    raise HazardError(name, pc, "LOAD_W with shadow already full "
                                                "(missing MATMUL, obligation 4)")
                self.shadow = self._read(name, pc, "WMEM", d["waddr"], C.TILE_WORDS,
                                         "LOAD_W").copy()
                self.shadow_full = True
            elif op == "MATMUL":
                self._matmul(name, pc, d)
            elif op == "ACTIVATE":
                self._activate(name, pc, d)
            elif op == "HALT":
                if self.pending:
                    raise HazardError(name, pc, f"HALT with DMA tags {sorted(self.pending)} "
                                                "never WAITed")
                if self.shadow_full:
                    raise HazardError(name, pc, "HALT with an unconsumed LOAD_W (obligation 4)")
                if self.block_open:
                    raise HazardError(name, pc, "HALT with an un-ACTIVATEd block (obligation 5)")
                if pc != len(decoded) - 1:
                    raise HazardError(name, pc, "HALT is not the last instruction")
                if self.stream:
                    left = sum(s.nbytes for s in self.stream)
                    raise HazardError(name, pc, f"HALT with {left} host stream bytes unread")
                return counts
            pc += 1

    def _dma_load(self, name: str, pc: int, d: dict, allowed: set) -> None:
        tag = d["tag"]
        if tag not in allowed:
            raise HazardError(name, pc, f"tag {tag} not allowed in {name} (obligation 3)")
        if tag in self.pending:
            raise HazardError(name, pc, f"tag {tag} reissued while pending (obligation 3)")
        if d["len64"] < 1:
            raise HazardError(name, pc, "len64 = 0 (obligation 6)")
        if d["ddr_off"] % C.DDR_ALIGN:
            raise HazardError(name, pc, f"ddr_off {d['ddr_off']} not 64-byte aligned")
        src = self.ddr[d["base"]]
        nbytes = d["len64"] * C.DDR_ALIGN
        if d["ddr_off"] + nbytes > len(src):
            raise HazardError(name, pc, f"DMA reads DDR[{d['ddr_off']}:{d['ddr_off'] + nbytes}] "
                                        f"past the {len(src)}-byte buffer")
        mem = "WMEM" if d["dst"] == C.DST_WMEM else "AMEM"
        nwords = nbytes // C.WORD_BYTES
        lo = d["addr"]
        if lo + nwords > len(self.mem[mem]):
            raise HazardError(name, pc, f"DMA writes {mem}[{lo}:{lo + nwords}] out of range")
        g_lo, g_hi = dma_guard_range(mem, lo, lo + nwords)
        if self.poison[mem][g_lo:g_hi].any():
            raise HazardError(name, pc, f"DMA into {mem}[{lo}:{lo + nwords}] overlaps a "
                                        "DMA in flight")
        self._take_stream(name, pc, d["base"], d["ddr_off"], nbytes)
        raw = src[d["ddr_off"]:d["ddr_off"] + nbytes]
        data = np.frombuffer(raw, dtype=np.int8).reshape(nwords, C.WORD_BYTES).copy()
        self.pending[tag] = _Dma(mem, lo, data, (g_lo, g_hi))
        self.poison[mem][g_lo:g_hi] = True
        self.done[tag] = False
        self.ddr_bytes += nbytes

    def _take_stream(self, name: str, pc: int, base: int, off: int, nbytes: int) -> None:
        """The DMA_LOAD at pc must consume exactly the next bytes the host pushes."""
        if self.stream is None:
            return
        if not self.stream:
            raise HazardError(name, pc, "DMA_LOAD issued but the host stream is exhausted")
        seg = self.stream[0]
        if (seg.base, seg.off) != (base, off) or seg.nbytes < nbytes:
            raise HazardError(name, pc, f"DMA_LOAD wants {nbytes} B of buffer {base} at offset "
                                        f"{off}, but the host stream is at buffer {seg.base} "
                                        f"offset {seg.off} with {seg.nbytes} B left")
        if seg.nbytes == nbytes:
            self.stream.pop(0)
        else:
            self.stream[0] = Segment(seg.base, seg.off + nbytes, seg.nbytes - nbytes)

    def _wait(self, name: str, pc: int, tag: int) -> None:
        dma = self.pending.pop(tag, None)
        if dma is None:
            raise HazardError(name, pc, f"WAIT on tag {tag} with no DMA issued")
        n = len(dma.data)
        self.mem[dma.mem][dma.addr:dma.addr + n] = dma.data
        self.poison[dma.mem][dma.guard[0]:dma.guard[1]] = False
        self.written[dma.mem][dma.addr:dma.addr + n] = True
        self.done[tag] = True

    def _matmul(self, name: str, pc: int, d: dict) -> None:
        if not d["swap"]:
            raise HazardError(name, pc, "MATMUL with swap = 0 (obligation 4)")
        if not self.shadow_full:
            raise HazardError(name, pc, "MATMUL with swap and an empty shadow (obligation 4)")
        self.active, self.shadow_full = self.shadow, False
        rows = d["rows"]
        if rows > C.ACC_ROWS:
            raise HazardError(name, pc, f"rows {rows} > {C.ACC_ROWS}")
        x = self._read(name, pc, "AMEM", d["xaddr"], rows, "MATMUL").astype(np.int64)
        prod = x @ self.active.astype(np.int64)    # [rows, 8]: sum_r x[i, r] * W[r, c]
        if d["accum"]:
            if not self.block_open:
                raise HazardError(name, pc, "accum = 1 on the first MATMUL of a block "
                                            "(obligation 5)")
            if rows != self.block_rows:
                raise HazardError(name, pc, "MATMUL rows change within a block")
            self.acc[:rows] += prod
        else:
            if self.block_open:
                raise HazardError(name, pc, "accum = 0 discards an un-ACTIVATEd block "
                                            "(obligation 5)")
            self.acc[:rows] = prod
        if np.abs(self.acc[:rows]).max(initial=0) > C.INT32_MAX:
            raise HazardError(name, pc, "accumulator overflowed int32")
        self.block_open, self.block_rows = True, rows

    def _activate(self, name: str, pc: int, d: dict) -> None:
        if not self.block_open:
            raise HazardError(name, pc, "ACTIVATE without a MATMUL block (obligation 5)")
        rows = d["rows"]
        if rows > self.block_rows:
            raise HazardError(name, pc, "ACTIVATE rows exceed the block's MATMUL rows")
        bias_words = self._read(name, pc, "AMEM", d["bias"], C.BIAS_BLOCK_WORDS, "ACTIVATE bias")
        bias = np.frombuffer(bias_words.tobytes(), dtype="<i4").astype(np.int64)  # [8]
        y = golden.round_shift(self.acc[:rows] + bias[None, :], d["shift"])
        if d["relu"]:
            y = np.maximum(y, 0).astype(np.int8)
        self._write(name, pc, "OUT" if d["out"] else "AMEM", d["dst"], y)
        self.block_open = False


def _batch_size(infer: Sequence[int]) -> int:
    """B = rows of the ACTIVATE instructions that write OUT."""
    rows = {d["rows"] for d in map(isa.decode, infer) if d["op"] == "ACTIVATE" and d["out"]}
    if len(rows) != 1:
        raise ValueError(f"cannot infer batch size from INFER (out rows = {rows})")
    return rows.pop()


def run(preload: Sequence[int], infer: Sequence[int], blob: bytes,
        batches: Iterable[np.ndarray | bytes]) -> tuple[np.ndarray, dict]:
    """Run PRELOAD once, then INFER once per batch with that batch as the X image.

    batches: int8 arrays [B, 784] (packed here) or already-packed X bytes.
    Returns logits int8 [N, 16] and stats (DDR bytes, instruction mix, hidden h).
    """
    if len(preload) + len(infer) > C.IMEM_INSTRS:
        raise HazardError("IMEM", 0, f"{len(preload) + len(infer)} instructions > "
                                     f"{C.IMEM_INSTRS}")
    B = _batch_size(infer)
    m = Machine(blob)
    mix_pre = m.execute(preload, "PRELOAD", C.PRELOAD_TAGS, stream_segments(preload))
    seg_infer = stream_segments(infer)
    pre_bytes = m.ddr_bytes
    logits, hidden, per_batch = [], [], []
    mix_inf: Counter = Counter()
    for xb in batches:
        if not isinstance(xb, (bytes, bytearray)):
            xb = np.atleast_2d(xb)
            if xb.shape[0] != B:
                raise ValueError(f"batch of {xb.shape[0]} images but program B = {B}")
            xb = layout.pack_batch(xb, B)
        m.set_x(xb)
        m.written["OUT"][:] = False  # OUT must be rewritten by every batch
        before = m.ddr_bytes
        mix_inf = m.execute(infer, "INFER", C.INFER_TAGS, seg_infer)
        per_batch.append(m.ddr_bytes - before)
        out = m._read("INFER", len(infer) - 1, "OUT", 0, C.N2_TILES * B, "result readback")
        logits.append(layout.unpack_out(out, B))
        hidden.append(layout.unpack_rows(m.mem["AMEM"][C.HBUF:C.HBUF + C.N1_TILES * B], B))
    stats = {
        "B": B,
        "n_batches": len(per_batch),
        "ddr_bytes_preload": pre_bytes,
        "ddr_bytes_per_batch": per_batch,
        "mix_preload": {op: mix_pre.get(op, 0) for op in C.OPCODES},
        "mix_infer": {op: mix_inf.get(op, 0) for op in C.OPCODES},
        "h": np.concatenate(hidden) if hidden else np.zeros((0, C.N_HID), np.int8),
    }
    empty = np.zeros((0, C.N_OUT_PAD), np.int8)
    return (np.concatenate(logits) if logits else empty), stats
