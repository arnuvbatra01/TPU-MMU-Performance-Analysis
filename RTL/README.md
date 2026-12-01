# RTL: INT8 TPU on the Blackboard

An 8x8 weight-stationary systolic array with a sequencer, three on-chip
memories and a DMA sink. It runs the programs `MNIST/compiler.py` generates and
matches `MNIST/golden.py` bit for bit in simulation.

Status: working on the Blackboard at 90.909 MHz. All 95 rows of the board sweep
(19 configs x 5 DDR throttles) are bit-exact with golden. Compared with the
Verilator counters, the active, weight-stall and weight-load cycles and the DDR
bytes are identical, and total cycles are within 0.017 %. Check 3 of
`reproduce.py` repeats that comparison, and the results are in
`analysis/README.md`.

```sh
python -m MNIST.rtlsim                 # demo config on the RTL, compared with golden
python -m MNIST.rtlsim --config all    # all 19 configs
python -m MNIST.rtlsim --lint          # verilator -Wall on RTL/src
pytest tests/python/test_rtl.py        # the full RTL test set (about 10 s)
```

Needs Verilator 5 or later, g++ and make. The Docker image (see the top-level
README) has them. The testbench changes its inputs just after the clock edge
(`#1 x = ...`) instead of with `<=`. `rtlsim` turns Verilator's INITIALDLY
warning into an error, because it means `<=` runs as `=`, which hangs the
testbench.

Constants shared with Python live in
`src/tpu_pkg.sv`, which is generated from `MNIST/config.py`
(`python -m MNIST.rtlgen`); do not edit it by hand.

## Files

| File | Role | From tiny-tpu? |
| --- | --- | --- |
| `src/tpu_pkg.sv` | Sizes, opcodes, instruction fields and register offsets (generated) | New |
| `src/PE.sv` | Processing element: int8 x int8 multiply-accumulate, shadow and active weight | Adapted: integer math, direct shadow write, no `pe_enabled` or overflow flag |
| `src/systolic.sv` | 8x8 array of PEs | Rewritten with generate loops; same wiring pattern as the 2x2 |
| `src/bias_child.sv`, `bias_parent.sv` | ACTIVATE stage 1: accumulator + int32 bias | Adapted: integer add, 8 columns |
| `src/relu_child.sv`, `relu_parent.sv` | ACTIVATE stage 2: round, shift, clip to int8, optional ReLU | Adapted from `leaky_relu_*`: no leak multiply; the requantization is new |
| `src/activate.sv` | ACTIVATE control: fetch bias, walk the rows, write AMEM or OUT | New |
| `src/matmul_unit.sv` | MATMUL: read AMEM rows, skew them into the array, deskew, accumulate into ACC | New (tiny-tpu has no accumulator) |
| `src/weight_loader.sv` | LOAD_W: copy one tile from WMEM into the shadow weights | New |
| `src/dma_sink.sv` | DMA_LOAD: write the incoming AXI-Stream into WMEM or AMEM; throttle; `done[tag]` | New |
| `src/sequencer.sv` | Fetch, decode, interlocks, cycle counters | New |
| `src/ram_sdp.sv` | Block RAM template | New |
| `src/tpu.sv` | Core: the units, IMEM/WMEM/AMEM/OUT, host registers | Replaces tiny-tpu's `tpu.sv` |
| `src/tpu_axi.sv` | AXI4-Lite slave in front of the core | New |
| `src/tpu_top.v` | Verilog wrapper for the Vivado block design, with the seven-segment display | New |
| `verif/tb_tpu.sv` | Testbench: plays the firmware over AXI4-Lite and AXI-Stream | New |
| `tiny_tpu_ref/` | The tiny-tpu files exactly as imported, for diffing. Not part of the build | |

Not used from tiny-tpu: `unified_buffer.sv`, `leaky_relu_derivative_*.sv` and
the original `tpu.sv`. They are the training path of a 2x2, 16-bit fixed-point
design. The missing `fxp_mul`, `fxp_add`, `vpu` and `gradient_descent` modules
are not needed.

## How a tile runs

```
        AMEM row (8 int8)                WMEM tile (8 words)
              |                                 |
        matmul_unit                       weight_loader
     skew: row r waits r cycles      one word per cycle -> shadow row r
              |                                 |
              v                                 v
        +---------------------------------------------+
        |  systolic 8x8: inputs move east,            |
        |  partial sums move south, the swap          |
        |  spreads from the top-left corner           |
        +---------------------------------------------+
              |
        deskew, then ACC[row] += 8 column sums       (int32, 16 rows x 8 columns)
              |
        activate: + bias -> round, shift, clip -> ReLU -> AMEM or OUT
```

Array row r takes input feature r and column c produces output c, so word r of
a tile is row r and byte c of that word is column c, as the interface contract
says.

The weight path is double buffered. With `LOAD_W` accepted in cycle L and the
`MATMUL` that swaps it in accepted in cycle A:

| Cycle | Event |
| --- | --- |
| L+1 .. L+8 | Loader reads WMEM words 0..7 |
| L+2 .. L+9 | Word r is written to shadow row r |
| A+1 .. A+rows | AMEM rows are read (the array counts as active) |
| A+2 | The swap enters PE(0,0); it reaches PE(r,c) at A+2+r+c |
| A+3 | Row 0 of the first sample enters the array, one cycle behind the swap |
| A+18+i | Sample i's eight column sums are added into ACC[i] |
| A+7 | Earliest cycle the next `LOAD_W` is accepted |

The load runs one row ahead of the swap wave and the next load follows one
diagonal behind it, so a tile takes 8 cycles and `MATMUL`s run back to back. At
8 rows per tile the array never idles: 800 tiles x 8 rows = 6,400 active cycles
out of 7,548 per batch with everything pinned (the rest is the input batch
arriving and ten `ACTIVATE`s). At one row per tile (the demo) a tile still
takes 8 cycles, so 7 of every 8 are weight-load time.

`ACTIVATE` takes 8 + rows cycles after the array has drained (18 cycles after
the last row was fed).

## Interlocks

The sequencer stalls on these and nothing else. Everything in the guide's
"Compiler obligations" is still the compiler's job.

| Instruction | Waits for |
| --- | --- |
| `DMA_LOAD` | Weight loader not reading; room in the 4-entry descriptor queue |
| `WAIT` | `done[tag]` |
| `LOAD_W` | Weight loader free; previous swap far enough through the array |
| `MATMUL` | Previous `MATMUL`'s rows all read; with swap, a loaded shadow |
| `ACTIVATE` | Array drained; then it blocks until its rows are written |
| `HALT` | Array drained, loader and `ACTIVATE` finished |

An unknown opcode stops the program with STATUS.ERROR set and the PC left on
that instruction.

## DMA: the ARM pushes, the PL gates

Changed from the guide (spec 1.1.0). There is no DataMover. The ARM starts
AXI DMA transfers and `dma_sink` decides when to take the data:

- Each `DMA_LOAD` queues {dst, addr, len64, tag} and clears `done[tag]`.
- `s_axis_tready` is low while the queue is empty, so the DMA simply waits.
- The descriptor at the head takes the next `len64 * 8` beats. Its last beat
  sets `done[tag]`.
- TLAST is ignored and `ddr_off` is not used by the hardware. The data must
  arrive in the order the `DMA_LOAD`s issue.

`program.h` lists what to send for each program (`preload_xfers`,
`infer_xfers`): at most two entries, for example for P = 100, B = 8:

| Program | Transfers, in order |
| --- | --- |
| PRELOAD | `W_BLOB[0 : 6400]`, then `W_BLOB[51200 : 51520]` |
| INFER | the X batch (6,272 B), then `W_BLOB[6400 : 51200]` |

THROTTLE = N makes the sink take at most one beat every N cycles, which is the
experiment's DDR-bandwidth knob.

## Registers (AXI4-Lite, 32-bit, offsets in bytes)

Generated into `MNIST/artifacts/tpu_regs.h` for the firmware.

| Offset | Name | Access | Meaning |
| --- | --- | --- | --- |
| 0x00 | CTRL | W | bit 0 START (run from PC), bit 1 SOFT_RESET (sequencer and units; memories keep their contents) |
| 0x04 | STATUS | R | bit 0 RUNNING, bit 1 DONE, bit 2 ERROR, bits 27:16 current PC |
| 0x08 | PC | RW | PC the next START begins at |
| 0x0C | THROTTLE | RW | N; 0 and 1 both mean unthrottled |
| 0x10 | IMEM_ADDR | RW | Instruction index for the next IMEM write |
| 0x14 | IMEM_LO | RW | Low half of the instruction |
| 0x18 | IMEM_HI | W | High half; writes the instruction and increments IMEM_ADDR |
| 0x1C | DISPLAY | RW | Digit shown on the seven-segment display |
| 0x20 .. 0x34 | CYC_TOTAL, CYC_ACTIVE, CYC_WSTALL, CYC_DMAWAIT, CYC_WLOAD, DDR_BYTES | R | Counters for the last run, cleared by START |
| 0x38, 0x3C | ID, VERSION | R | 0x54505538 ("TPU8"), 0x00010100 |
| 0x80 + 8w | OUT word w | R | Low half; the high half is 4 bytes later (w = 0..15) |

Counters: `total` counts every cycle from START to HALT. Each cycle is also at
most one of `active` (a row is being fed), `dmawait` (not feeding, stalled in
`WAIT`) or `wstall` (not feeding, current instruction is `LOAD_W` or `MATMUL`);
what is left is fetch, `ACTIVATE` and drain. `wload` counts loader cycles and
overlaps the others. `MNIST/perfmodel.py` predicts all six exactly in
simulation. On the board only `dmawait`, and so `total`, differs, by at most
1.3 cycles per run.

## Firmware sequence

This is what `board/firmware/src/tpu_demo.c` does, without its error checks.
The names come from `program.h` and `tpu_regs.h`.

```c
const tpu_config_t *cfg = &TPU_CONFIGS[i];

/* once per config */
wr(TPU_REG_IMEM_ADDR, 0);
for (k = 0; k < cfg->len; k++) {
    wr(TPU_REG_IMEM_LO, (uint32_t)cfg->prog[k]);
    wr(TPU_REG_IMEM_HI, (uint32_t)(cfg->prog[k] >> 32));
}
run(cfg->preload_xfers, cfg->n_preload_xfers, 0);            /* PRELOAD at PC 0 */

/* once per sweep row */
wr(TPU_REG_THROTTLE, N);

/* once per batch */
run(cfg->infer_xfers, cfg->n_infer_xfers, cfg->pc_infer);
for (w = 0; w < 2 * cfg->B; w++)                             /* image b: words b and B + b */
    out[w] = rd(TPU_REG_OUT_LO(w)) | (uint64_t)rd(TPU_REG_OUT_HI(w)) << 32;
total += rd(TPU_REG_CYC_TOTAL);  /* and the other counters */

/* run(): copy the transfers back to back into one 64-byte-aligned buffer,
 * flush the cache for it, start ONE MM2S transfer of the whole buffer, then
 * wr(PC, pc); wr(CTRL, TPU_CTRL_START); poll STATUS until TPU_STATUS_DONE.
 * The firmware then waits for the DMA to finish and checks DDR_BYTES. */
```

Start the DMA transfer before START and send a program's data as one buffer.
Then no software runs between the pieces and the counters measure only the
hardware. One transfer per entry also works, but the gap while the ARM starts
the second transfer is counted as DMA wait.

## Vivado

`board/vivado/build.tcl` builds the whole design. `board/README.md` has the
block design, the address map and the full timing table.

- The sources are `src/*.sv`, `src/tpu_top.v` and the display files from
  `examples/counter` (`display_num.sv`, `mx4_decoder.sv`,
  `single_decoder.sv`). `tpu_top` goes into the block design as a module, as
  with `dma_display`.
- AXI DMA: MM2S only, scatter-gather off, 64-bit stream, 23-bit length
  register. The largest stream is 57,472 bytes, so the default 14 bits is too
  small.
- `s_axi` connects to the PS master through the interconnect, with a 4 KB
  address range. `s_axis` connects to the DMA's `M_AXIS_MM2S`.
- At 90.909 MHz the block design meets timing with 0.139 ns to spare. It uses
  8,762 LUTs (61 %), 5,592 flip-flops, 26 of the 50 block RAM tiles and no
  DSP48s.
- Vivado builds the 64 multipliers from LUTs. In a 100 MHz build,
  `(* use_dsp = "yes" *)` on `pe` moved them to DSP48s (64 of 66) and cut the
  LUTs from 8,786 to 3,876 (27 %). The committed RTL does not use it.
- At 100 MHz the design misses timing by 0.418 ns (0.385 ns with the DSPs).
  Every failing path in the committed design is in ACTIVATE's requantize stage
  (`relu_child`).

## What the tests cover

`tests/python/test_rtl.py`, all through the same two ports the firmware uses:

- All 19 configs: logits equal golden, DDR bytes equal the compiler's
  prediction, and all six counters equal `perfmodel.py`.
- Batch sizes 1 to 8, throttles up to 64, and a host that withholds stream
  data at random (results must not change).
- 30 random programs against `isasim.py`: negative inputs, -128 weights, 16
  rows, shifts 0 to 31, saturation, and a DMA writing AMEM while `ACTIVATE`
  does.
- Registers and RAMs without a reset start with random contents.
- Lint clean under `verilator -Wall`; `tpu_pkg.sv` matches `config.py`.

Not covered by pytest: `MATMUL` with swap = 0 (the compiler never emits it) and
SOFT_RESET. The firmware uses SOFT_RESET only to recover from a failed run, and
the recorded sweep had none. Timing and the real AXI DMA can only be tested on
the board.
