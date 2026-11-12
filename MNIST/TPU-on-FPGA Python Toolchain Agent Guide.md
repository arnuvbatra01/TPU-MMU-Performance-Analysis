# TPU-on-FPGA Python Toolchain: Agent Guide

Nov 10, 2026 · @Arnuv Batra

## Purpose and scope

You own the Python side of an ESE 6800 project: an INT8 TPU-style accelerator on a Real Digital Blackboard (Zynq XC7Z007S), built to study a TPUv4i-style on-chip scratchpad (CMEM). Your outputs feed the RTL testbenches, the ARM firmware, the report figures and a live demo.

You build:

1. A trained, quantized MNIST MLP and a bit-exact integer golden model.
2. Exports of weights, inputs and test vectors in the exact layouts the hardware expects.
3. An assembler and "compiler" that generate the accelerator's instruction programs.
4. An ISA simulator that runs those programs and checks hazards.
5. A sweep harness that captures board results over UART and draws the report figures.
6. A drawing app for the demo.

Out of scope: RTL, Vivado and the ARM C firmware. You must still match their interfaces, which this guide defines.

Rules:

- The Interface contract and Instruction set sections are the source of truth. Never change an encoding, layout or rounding rule on your own; raise it as an open question.
- Golden-model and simulator math is integer only (numpy int32/int64). No floats after quantization.
- One home for constants, `MNIST/config.py`; no magic numbers elsewhere.
- Everything regenerates from one command, `python -m MNIST.build_all`, with fixed seeds, on CPU, and runs in a Kaggle notebook (needed for the reproducibility bonus).
- Target OS is openSUSE Linux. Use pathlib and POSIX tools only. System packages come from zypper; Python packages from pip inside a venv (Python 3.11 or later; on Leap, install python311 first). Serial ports appear as /dev/ttyUSB\* or /dev/ttyACM\*; add the user to the port's group (check with ls -l /dev/ttyUSB0, normally dialout). tkinter needs the tk package for that Python (for example python311-tk); gcc is assumed present for the header compile test.

## System context

The accelerator is an 8×8 INT8 weight-stationary systolic array in the Blackboard's FPGA; Python produces everything it runs except the RTL and firmware, and checks everything it returns.

- Weights live in DDR3 and reach the array through an AXI DataMover DMA into WMEM, a 56 KB on-chip scratchpad that plays the role of TPUv4i's CMEM. Inputs, hidden activations and biases live in AMEM (8 KB).
- A sequencer executes 64-bit instructions from IMEM. The compiler decides which weight tiles stay pinned in WMEM and which stream through two staging slots.
- The experiment sweeps pinned capacity P (0–800 tiles), prefetch on or off, and a DDR bandwidth throttle, all on one bitstream: only the compiler's programs and one register change between runs.

&#91;embedded content: Python toolchain and its consumers · 6 modules, 3 consumers\]

Every arrow out of the toolchain carries a file this guide defines; the only data coming back is the UART CSV for the harness and the reply frames for the demo.

## MLP requirements

The model is a 784→64→10 MLP with one ReLU, trained in float and quantized to INT8 with power-of-two scales.

| Item | Requirement |
| --- | --- |
| Input | 28×28 MNIST flattened row-major to 784; hardware value x = pixel >> 1 (0–127) |
| Layer 1 | Linear 784→64 with bias, then ReLU |
| Layer 2 | Linear 64→10 with bias, no activation; padded to 16 outputs in hardware (columns 10–15 have zero weights and zero bias) |
| Prediction | argmax of the int8 logits over classes 0–9; ties go to the lowest index |
| Not allowed | BatchNorm, LayerNorm, softmax at inference, mean/std input normalization, extra layers |

Why these sizes: every dimension is a multiple of 8 (the array is 8×8) except the output, which is padded. The weights total 800 tiles = 51,200 B, small enough to pin entirely in the 56 KB WMEM, so the capacity sweep runs from 0% to 100%.

### Training

- PyTorch on CPU. Train on exactly what the hardware sees: x\_float = (pixel >> 1) / 128. No torchvision Normalize.
- Cross-entropy loss, Adam at lr 1e-3, batch 128, 10–15 epochs, weight decay 1e-4, fixed seed.
- Augment for demo robustness: random affine with ±10° rotation, ±2 px shift, scale 0.9–1.1. Evaluate on the clean test set.
- Save `artifacts/model_fp32.pt`.

### Quantization

Post-training, one power-of-two scale per tensor: a value v with exponent f is stored as round(v·2^f).

- Input: fx = 7.
- Weights, per layer: fw = floor(log2(127 / max|W|)); W\_int = clip(round(W·2^fw), −127, 127).
- Bias: b\_int = round(b·2^(fin + fw)) as int32, where fin is the layer input's exponent (fx for layer 1, fh for layer 2).
- Output exponents fh (hidden) and fo (logits): floor(log2(127 / p)), with p the 99.99th percentile of |activation| over 10,000 training images.
- Shift per layer: s = fin + fw − fout. Assert 0 ≤ s ≤ 31.

The hardware computes each output exactly as below (s = 0 means no rounding term). golden.py must reproduce it bit for bit, then apply ReLU, max(0, y), on layer 1 only.

```latex
y_n = \mathrm{clip}\left(\left\lfloor \frac{\sum_k x_k W_{k,n} + b_n + 2^{s-1}}{2^{s}} \right\rfloor,\ -128,\ 127\right)
```

The floor is an arithmetic right shift (numpy `>>` on int32 does this). Rounding with np.round is fine offline for W and b; only the runtime shift must match the hardware. Overflow cannot happen: |acc| ≤ 784·128·128 + |b| ≈ 1.3×10^7 < 2^31, but assert it anyway on the full test set.

### Accuracy targets

- Float: ≥ 97.0% on the 10,000-image MNIST test set.
- Integer golden: ≥ float − 0.5 points.
- Logit saturation (values at 127 or −128): < 0.1%. Report the hidden-layer rate too.
- If the integer model falls short: try fh and fo ± 1, then a lower percentile, then 2–3 epochs of quantization-aware training with straight-through rounding.
- Write every exponent, shift, accuracy and saturation rate to `artifacts/qparams.json`.

## Interface contract

Everything in this section must match the RTL and the ARM firmware byte for byte; a mismatch here is the most likely integration bug.

**Words and byte order.** A word is 64 bits = 8 int8 values. Byte i sits in bits \[8i+7 : 8i\] (little-endian). In `.mem` files each word is one line of 16 hex digits, most significant first: `int.from_bytes(b8, "little")` formatted with `%016x`.

**Weight tiles.** Let W = linear.weight.T, shape \[K, N\] (layer 2 padded to N = 16).

- Tile (k, n) = W\[8k : 8k+8, 8n : 8n+8\].
- Stored as 8 words: word r is row r of the tile, and byte c of that word is W\[8k+r, 8n+c\].
- Meaning: array row r receives input feature 8k+r; array column c produces output 8n+c.

**Tile stream order.** Global tile index t runs 0–799: layer 1 with n outer (0–7) and k inner (0–97), then layer 2 with n outer (0–1) and k inner (0–7). So t = 98n + k for layer 1 and t = 784 + 8n + k for layer 2.

**DDR weight blob** (at W\_BASE, 64-byte aligned, 51,520 B total):

| Offset (B) | Size (B) | Contents |
| --- | --- | --- |
| 0 | 51,200 | 800 tiles; tile t at 64·t |
| 51,200 | 256 | Layer-1 bias, 64 × int32 little-endian |
| 51,456 | 64 | Layer-2 bias, 16 × int32 little-endian (entries 10–15 zero) |

**Bias blocks.** For output block n: 8 int32 = 32 B = 4 words; word j holds bias\[8n+2j\] in its low half and bias\[8n+2j+1\] in its high half.

**Input batch** (at X\_BASE; B images, B ≤ 8). Word (k·B + b) = x\[b, 8k : 8k+8\] for k = 0–97. The size is 784·B bytes, padded up to a multiple of 64 (B = 1: 832 B; B = 8: 6,272 B). For B = 1 this is simply the raw 784 pixels in row-major order.

**Hidden activations** (written by ACTIVATE). Word (n·B + b) = h\[b, 8n : 8n+8\] for n = 0–7. This is exactly the input layout layer 2 reads.

**Output buffer** (OUT, 16 words, read by the ARM over AXI-Lite). Word (n·B + b) = logits\[b, 8n : 8n+8\] for n = 0–1. Image b's classes 0–7 are in word b and classes 8–15 in word B + b.

**Memory map** (word addresses; CHUNK = 32 tiles is a compiler parameter and the staging addresses move with it):

| Memory | Region | Words | Holds |
| --- | --- | --- | --- |
| WMEM (7,168 words, 56 KB) | PIN | 0 – 8P−1 | Tiles 0 to P−1, loaded by PRELOAD |
| WMEM | STAGE0 | 6,656 – 6,911 | One 32-tile staging slot |
| WMEM | STAGE1 | 6,912 – 7,167 | The other staging slot |
| AMEM (1,024 words, 8 KB) | XBUF | 0 – 783 | Input batch, sized for B = 8 |
| AMEM | HBUF | 784 – 847 | Hidden activations |
| AMEM | BIAS1 | 848 – 879 | 8 blocks × 4 words |
| AMEM | BIAS2 | 880 – 887 | 2 blocks × 4 words |

P = 800 always fits: 8·800 = 6,400 < 6,656. Both bias regions sit back to back, so one 320-byte DMA from blob offset 51,200 fills them.

## Instruction set

Instructions are 64-bit words with the opcode in bits \[63:60\]; unused bits must be 0. The sequencer runs them in order from IMEM, which holds 4,096 instructions.

```
NOP      0x0 |
DMA_LOAD 0x1 | tag[59:56] dst[55] base[54] addr[53:41] len64[40:29] ddr_off[28:0]
WAIT     0x2 | tag[59:56]
LOAD_W   0x3 | waddr[12:0]
MATMUL   0x4 | swap[59] accum[58] rows-1[57:54] xaddr[53:44]
ACTIVATE 0x5 | relu[59] out[58] rows-1[57:54] dst[53:44] bias[43:34] shift[33:29]
HALT     0xF |
```

| Instruction | Effect |
| --- | --- |
| DMA\_LOAD | Queue a copy of len64 × 64 B from DDR (base 0 = W\_BASE, 1 = X\_BASE, plus ddr\_off, a multiple of 64) into dst (0 = WMEM, 1 = AMEM) at word address addr. Does not wait. Clears done\[tag\]; completion sets it. |
| WAIT | Stall until done\[tag\] is set. |
| LOAD\_W | Copy WMEM\[waddr … waddr+7\] into the array's shadow weights. |
| MATMUL | If swap, shadow becomes active. Then for each row i < rows and column c: acc\[i\]\[c\] = (accum ? acc\[i\]\[c\] : 0) + Σr AMEM\[xaddr+i\].byte\[r\] × active\[r\]\[c\]. |
| ACTIVATE | For each row i < rows and column c: y = clip(round\_shift(acc\[i\]\[c\] + bias\[c\], shift), −128, 127), then ReLU if relu. Pack and write to AMEM\[dst+i\], or OUT\[dst+i\] if out. The bias block is 4 words at AMEM\[bias\]. |
| HALT | Set DONE and stop. |

### Hardware interlocks

The RTL stalls on these, and only these:

- LOAD\_W waits until the weight loader is idle and the shadow is empty.
- MATMUL waits until the array is idle; with swap it also waits for the shadow to be full.
- DMA\_LOAD waits until the weight loader is idle.
- ACTIVATE waits for the array to drain and blocks until all its rows are written.

### Compiler obligations

The hardware does not check these; the static checks and the simulator must.

1. A region written by DMA\_LOAD is read (by LOAD\_W, MATMUL or ACTIVATE) only after the WAIT on that DMA's tag.
2. A DMA\_LOAD into a staging slot comes only after every LOAD\_W from that slot's previous contents.
3. A tag is not reissued until it has been WAITed. Tags 0–1 belong to PRELOAD; INFER uses 2–15 round-robin.
4. Every MATMUL has swap = 1 and exactly one LOAD\_W before it since the previous MATMUL: LOAD\_W, MATMUL, LOAD\_W, MATMUL, …
5. The first MATMUL of each output block has accum = 0; ACTIVATE follows that block's last MATMUL.
6. Every field is in range, len64 ≥ 1, ddr\_off is 64-byte aligned, each program ends in HALT, and PRELOAD + INFER together fit in 4,096 instructions.

### The two programs

PRELOAD runs once per boot; INFER runs once per batch with X\_BASE pointing at that batch.

```
; PRELOAD for pinned count P
DMA_LOAD dst=WMEM base=W addr=0   off=0     len64=P tag=0   ; omit when P = 0
DMA_LOAD dst=AMEM base=W addr=848 off=51200 len64=5 tag=1   ; both bias regions
WAIT 0
WAIT 1
HALT

; INFER for batch size B
DMA_LOAD dst=AMEM base=X addr=0 off=0 len64=ceil(784*B/64) tag=2
DMA_LOAD dst=WMEM base=W addr=STAGE0 off=64*P len64=min(32, 800-P) tag=3   ; chunk 0, if P < 800 and prefetch on
WAIT 2
for each tile t in stream order (layer, n, k):
    LOAD_W  pinned: 8*t | streamed: STAGE[c % 2] + 8*i   (chunk c, position i)
    MATMUL  swap=1 accum=(k > 0) rows=B xaddr=(layer 1: k*B | layer 2: 784 + k*B)
    after the last k of block n:
        ACTIVATE relu=(layer 1) out=(layer 2) rows=B
                 dst=(layer 1: 784 + n*B | layer 2: n*B)
                 bias=(848 | 880) + 4*n shift=(s1 | s2)
HALT
```

Streamed tiles P…799 split into chunks of 32 in stream order, and chunk c lives in STAGE\[c % 2\].

- **Prefetch on:** at the first tile of chunk c, WAIT on its tag, then DMA\_LOAD chunk c+1 into the other slot.
- **Prefetch off:** at the first tile of chunk c, DMA\_LOAD it into STAGE0 and WAIT immediately.

Expected size: 800 LOAD\_W + 800 MATMUL + 10 ACTIVATE + about 55 DMA\_LOAD and WAIT, so roughly 1,670 instructions.

## Modules to build

The toolchain fits the repo as it stands: the Python package is `MNIST/`, the demo is `draw/`, and the tests live in `tests/python/`. Run every command from `ESE_6800/` (`python -m MNIST.build_all`, `python -m draw.draw_app`, `pytest tests/python`); paths such as `artifacts/` below are relative to `MNIST/`. Each module has one job and no I/O unless named below.

```
ESE_6800/                run every command from here
  MNIST/                 Python toolchain package (this guide)
    __init__.py
    config.py      constants, memory map, opcodes, SPEC_VERSION
    data.py        MNIST loading, pixel >> 1, augmentation
    train.py       float training -> artifacts/model_fp32.pt
    quantize.py    exponents, int tensors, accuracy, saturation -> qparams.json
    golden.py      integer reference: layer(), mlp()
    layout.py      tiling, blob packing, batch packing, word and .mem helpers
    isa.py         encode, decode, disassemble, text assembler
    compiler.py    memory map, PRELOAD and INFER generation, static checks
    isasim.py      ISA simulator with hazard detection
    export.py      C headers, .mem files, golden vectors
    perfmodel.py   (stretch) predicted cycles per config
    harness.py     configs, UART capture, CSV, figures
    build_all.py   runs everything end to end
    data/          downloaded MNIST dataset (gitignored)
    artifacts/     generated outputs (gitignored)
  draw/                  demo app package
    __init__.py
    draw_app.py    drawing UI, preprocessing, board link
    protocol.py    serial frame encode and decode
    samples/       saved drawings, used as regression tests
  tests/python/          pytest suite for MNIST/ and draw/
  RTL/src/, RTL/verif/   not yours; export mirrors .mem and vector files into RTL/verif/vectors/
  examples/              Verilator examples, not yours (obj_dir/ gitignored)
```

| Module | Key functions | Notes |
| --- | --- | --- |
| golden.py | `layer(x, W, b, shift, relu)`, `mlp(x_int, q)` returning h\_acc, h, logit\_acc, logits | Used by every other module; owns the one rounding helper |
| layout.py | `tiles(W)`, `pack_blob(q)`, `pack_batch(x, B)`, `to_words(bytes)`, `write_mem(path, words)` | Inverse functions too, for round-trip tests |
| isa.py | `encode(op, **fields)`, `decode(word)`, `disasm(prog)`, `asm(text)` | Range-checks every field; raises on overflow |
| compiler.py | `compile(P, prefetch, B, q)` returning preload, infer, memmap, stats; `check(prog)` returning violations | stats = instruction mix and predicted DDR bytes per batch |
| export.py | `export_all(configs)` | Writes the files in the next table |

Predicted DDR bytes per batch = 64·(800 − P) for weights + 64·ceil(784·B / 64) for inputs.

Files written to `artifacts/` (all carry SPEC\_VERSION):

| File | Consumer | Contents |
| --- | --- | --- |
| weights.h | ARM firmware | `W_BLOB_BYTES 51520`; `const uint8_t W_BLOB[] __attribute__((aligned(64)))` |
| inputs.h | ARM firmware | First 1,000 test images packed as 125 batches of B = 8 (6,272 B each), `labels[]`, `golden_logits[1000][16]` as int8 |
| program.h | ARM firmware | Per config: `const uint64_t PROG_<id>[]` (PRELOAD then INFER), length, PC\_INFER, P, prefetch, B, predicted DDR bytes; includes the demo config (P = 800, B = 1) |
| wblob.mem, xbatch0.mem, prog\_\<id>.mem | cocotb | 64-bit words, `%016x` per line |
| golden\_vectors.npz | cocotb | 64 images: x, h\_acc, h, logit\_acc, logits, plus qparams; the same arrays as .mem files under golden/ so a Verilator C++ testbench can read them too |
| qparams.json | Everyone | Exponents, shifts, float and integer accuracy, saturation rates |

If inputs.h compiles too slowly, also emit inputs.bin and offer an `.incbin` assembly stub; ask the firmware owner which they prefer.

## ISA simulator

isasim.py executes a program exactly as the instruction semantics define and fails loudly on any compiler-obligation violation; its logits must equal golden.py for every config. It is what lets compiler bugs be caught before any RTL exists: compiler bugs show up as simulator ≠ golden, RTL bugs as RTL ≠ simulator.

State: the DDR image (weight blob plus the current X batch), WMEM int8\[7168, 8\], AMEM int8\[1024, 8\], OUT int8\[16, 8\], ACC int32\[16, 8\], shadow and active int8\[8, 8\], a shadow\_full flag, done\[16\], and a list of pending DMAs.

Rules:

- **DMA\_LOAD:** range-check the fields, mark the destination words poisoned, record the pending copy and clear done\[tag\]. Error if that tag is still pending (obligation 3).
- **WAIT:** deliver that DMA's data, clear the poison and set done\[tag\]. Error if no DMA with that tag was issued.
- **Any read of a poisoned word** (LOAD\_W, MATMUL input rows, ACTIVATE bias) raises HazardError with the instruction index. This one rule catches obligations 1 and 2.
- **LOAD\_W** with shadow\_full already set is an error (a MATMUL is missing). **MATMUL** with swap and an empty shadow is an error.
- **ACTIVATE** calls golden.py's rounding helper rather than re-implementing it.
- **Counters:** DDR bytes read and instruction mix per program. They must equal the compiler's stats now and the hardware's byte counter later.

API: `run(preload, infer, blob, batches)` returns logits int8\[N, 16\] and stats. PRELOAD runs once, then INFER once per batch with the X image swapped in.

## Experiment harness

harness.py generates the sweep configs, captures the board's results over UART and draws the four report figures.

**Configs.** P ∈ {0, 100, …, 800} × prefetch ∈ {on, off} gives 18 configs at B = 8, plus the demo config. The DDR throttle is a register the firmware sets, not a compiler option: N ∈ {1, 2, 4, 8, 16}, one 8-byte beat per N cycles (1 = unthrottled). The firmware loops throttles × configs in one boot.

**Capture.** pyserial reads lines starting with `CSV,` until a line `DONE`. Save `results/results.csv` and the raw log beside it. The port is a CLI argument (default /dev/ttyUSB0).

| Column | Meaning |
| --- | --- |
| cfg\_id, P, prefetch, B, throttle | The configuration |
| n\_images, correct | Accuracy |
| bitexact\_fail | Images whose logits differ from golden\_logits |
| cycles\_total, cycles\_active, cycles\_wstall, cycles\_dmawait, cycles\_wload | Hardware counters summed over all batches |
| ddr\_bytes | Hardware DDR byte counter |

**Figures** (matplotlib, PNG and PDF for the ACM report; f\_clk is a CLI parameter):

1. Throughput (inferences/s) vs pinned fraction P/800: one line per throttle, solid for prefetch on and dashed for off. This is the analogue of TPUv4i's Fig. 13.
2. Stacked cycle breakdown (active, weight stall, DMA wait, other) for P ∈ {0, 400, 800} at one throttle: the analogue of TPUv1's Table 3.
3. Roofline: x = ops per DDR byte, y = achieved GOPS, ceilings at 128 ops/cycle × f\_clk and (8/N) B/cycle × f\_clk. Ops per image = 2 × 51,200 executed MACs; the caption must say padded columns are included.
4. Measured vs predicted DDR bytes. They must match exactly; any mismatch is a bug.

Rows with bitexact\_fail > 0 are excluded from figures 1–3 and listed in a warning. Before the board works, generate a fake CSV (from perfmodel.py, or random) so every figure is ready early.

## Demo: draw a digit, see it on the seven-segment display

Someone draws a digit on the Linux laptop; the board classifies it and shows the answer on the Blackboard's seven-segment display, while the app shows the board's answer beside the golden model's.

1. The user draws on the laptop.
2. The app preprocesses the drawing into a 28×28 MNIST-style image and int8 values.
3. The app sends 784 bytes over the board's USB serial port.
4. The ARM copies them into the X buffer, flushes the D-cache, runs the B = 1 INFER program (all 800 tiles pinned at boot) and takes the argmax.
5. The FPGA display module outputs the digits to the 7 segment

### draw\_app.py

- tkinter with numpy, Pillow and pyserial only (on openSUSE, install the tk package for your Python, for example python311-tk).
- 280×280 black canvas with a white round brush of about 10 px radius; Clear and Predict buttons; predict on mouse release after a 300 ms debounce.
- A Board/Offline toggle and a serial port field (default /dev/ttyUSB0) with baud rate.
- Draw each stroke into a Pillow image as well as the canvas; never screenshot the window.
- Show the preprocessed 28×28 image enlarged to 140×140 next to the canvas. This is the main debugging aid.
- Offline mode runs golden.py only, so the demo works without the board.
- Pressing a digit key saves the drawing to `draw/samples/<label>_<n>.npz`; these become regression tests.

### Preprocessing

It must mimic how MNIST was made, or accuracy collapses: an MLP has no tolerance for shifted or oversized digits.

1. Empty canvas: do nothing.
2. Crop to the bounding box of nonzero pixels.
3. Resize so the longer side is 20 px, keeping the aspect ratio (LANCZOS).
4. Paste centered into a 28×28 black image.
5. Shift so the center of mass sits at (14, 14), as an integer shift with zero fill.
6. Optionally blur with σ 0.5–1, tuned by eye against real MNIST digits.
7. x\_int = pixel >> 1.

Target: at least 90% correct on 20 hand-drawn samples per digit from the team.

### Serial protocol

Binary frames at 115,200 baud 8N1 by default (configurable):

| Direction | Frame |
| --- | --- |
| Laptop → board | 0xA5 0x5A, 'I', 784 bytes of x\_int in row-major order, checksum = sum of the 784 bytes mod 256 |
| Board → laptop | 0xA5 0x5A, 'R', digit (u8), 16 int8 logits, cycles (u32 little-endian), checksum = sum of the 21 payload bytes mod 256 |
| Board → laptop, error | 0xA5 0x5A, 'E', error code (u8) |

The laptop resyncs on the 0xA5 0x5A header and ignores everything else, so debug prints cannot break it. Timeout 2 s with one retry. A frame takes about 70 ms at 115,200 baud.

### Board side

Not your code; written down so both ends agree.

- At boot: run PRELOAD for the demo config (P = 800), then wait for frames.
- Per frame: copy into an 832-byte, 64-byte-aligned X buffer (zero padded), flush the D-cache, set X\_BASE, run INFER (B = 1), take the argmax over classes 0–9, write the seven-segment display, reply.
- Seven-segment: an AXI GPIO (or one AXI-Lite register) drives the segment and digit-enable pins. Lighting a single digit needs no multiplexing. Pin names and active-low polarity come from the Blackboard master XDC.

## Acceptance tests

`pytest` must pass before any artifact goes to the RTL or firmware owner.

1. Float accuracy ≥ 97.0% on the MNIST test set.
2. Integer golden accuracy ≥ float − 0.5 points; logit saturation < 0.1%.
3. No int32 overflow on the full test set (compute in int64 and assert the range).
4. golden.py equals a deliberately naive loop implementation on 16 images.
5. Layout round-trip: unpacking the blob reproduces W1, W2, b1 and b2 exactly; pack\_batch with B = 1 equals the raw pixels.
6. ISA round-trip: decode(encode(f)) == f for random valid fields; out-of-range fields raise.
7. Compiler static checks pass for all 19 configs, each within 4,096 instructions.
8. isasim equals golden bit for bit for every config, B ∈ {1, 8}, on 64 images.
9. Hazards are caught: deleting any single WAIT, or moving a staging DMA\_LOAD before the last LOAD\_W of its slot, raises HazardError.
10. Simulator DDR bytes equal the compiler's prediction for every config.
11. Exported headers compile with `gcc -std=c99 -Wall -c` (skip if gcc is missing); every .mem line is 16 hex digits.
12. Demo preprocessing: MNIST test digits upscaled to 280×280, thresholded and passed through preprocessing stay within 2 points of their original accuracy.
13. Protocol: frames round-trip, a bad checksum is rejected, and the reader resyncs after garbage bytes (test with a pty pair, not real hardware).

## Milestones and open questions

The Python side must be done by Nov 19 so it never blocks board integration (Nov 20–23); the report is due Dec 2.

1. **Nov 11:** config.py frozen; train, quantize and golden working; accuracy numbers in qparams.json.
2. **Nov 13:** layout, isa, compiler and isasim with tests 1–11 passing; golden\_vectors.npz and .mem files handed to the RTL owner.
3. **Nov 16:** harness producing all four figures from a fake CSV; perfmodel.py if time allows.
4. **Nov 19:** demo app working in offline mode; serial protocol agreed with the firmware owner.
5. **Nov 20 – Dec 2:** regenerate artifacts on any spec change, run the sweeps, produce the final figures.

**Conventions.** Python 3.11 or later in a venv on openSUSE; numpy, torch, torchvision, Pillow, pyserial, matplotlib and pytest only. Generated headers are build outputs (gitignored) that `python -m MNIST.build_all` recreates. Every artifact embeds SPEC\_VERSION; bump it on any contract change and tell both owners.

**Open questions for the RTL owner.** Do not guess: leave a TODO in config.py and ask.

- Does word r of a tile feed array row r (input feature 8k+r), with little-endian byte packing?
- Is rounding add-then-arithmetic-shift (round half up), with clipping before ReLU?
- Are WMEM 7,168 words, AMEM 1,024 words, IMEM 4,096 instructions, OUT 16 words and max rows 16 final?
- Is done\[tag\] cleared at DMA\_LOAD issue and set on the DataMover status for that tag?
- What are f\_clk and the exact meaning of the throttle register (one beat per N cycles)?
