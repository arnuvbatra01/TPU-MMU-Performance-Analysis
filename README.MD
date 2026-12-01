# TPU MMU Performance Analysis

An INT8 8x8 weight-stationary TPU on a RealDigital Blackboard (Zynq XC7Z007S).
It classifies MNIST digits, and we use it to measure when keeping weights
on-chip (a 56 KB scratchpad standing in for TPUv4i's CMEM) beats streaming them
from DDR. The measured results are in [analysis/](analysis/README.md).

## Reproduce the results

You need [Docker](https://docs.docker.com/get-docker/) on Windows, macOS or
Linux. You do not need the FPGA or any custom hardware. Instead, we simply use a Python model of the FFN
(called the golden model) to ensure MNIST classification, and then compare that golden model with the SystemVerilog RTL via Verilator (an open source simulator). We then run the same analysis sweeps that were performed and compare the results.

Finally, instead of retraining the golden model, we ship the trained weights in `MNIST/pretrained/`.

To complete the reproduction, run these from the repo's top folder:

```sh
docker build -t tpu .
docker run --rm tpu
```

The build needs internet access as it installs Verilator, numpy and matplotlib,
and downloads the MNIST test set (1.7 MB, checked by SHA-256). The run needs no
network and should end with:

```
Summary
      PASS  Golden model on the MNIST test set
      PASS  RTL simulation against the golden model
      PASS  RTL simulation against the board's sweep
      PASS  Tables and figures from the board's data
      Results are in /out

ALL CHECKS PASSED
```

The exit code is 0 only if no check failed. To keep the regenerated figures and
tables, run this instead (bash, zsh or PowerShell) and look in `reproduce_out/`:

```sh
docker run --rm -v "${PWD}/reproduce_out:/out" tpu
```

| Check           | What it shows                                                                                                                                                                                                                                                                                     |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1. Golden model | The bit-exact Python model gets 969 of the first 1,000 test images right, the same as the board, and 9,727 of all 10,000                                                                                                                                                                          |
| 2. RTL          | The SystemVerilog TPU, simulated in Verilator, gives the golden model's logits bit for bit (demo config, 16 images)                                                                                                                                                                               |
| 3. Sweep        | All 95 board measurements (19 configs x 5 DDR throttles), simulated again. Logits are bit-exact; DDR bytes, active, weight-stall and weight-load cycles equal the board's; total cycles are within 0.05 % (0.017 % at worst here). It prints the pinning and prefetch speedups, board next to RTL |
| 4. Analysis     | Redraws the figures and tables from the board's data. `summary.md` must equal [analysis/summary.md](analysis/summary.md)                                                                                                                                                                            |

### Without Docker

With Python 3.13:

```sh
pip install -r requirements.txt
python reproduce.py --no-rtl   # checks 1 and 4
python reproduce.py            # all four: also needs Verilator 5+, g++ and make
```

### Optional: tests, retraining, and the board

- **Tests and retraining** need torch: `pip install -r MNIST/requirements.txt`.
  Then run `pytest tests/python`, or `python -m MNIST.build_all --retrain` (about
  25 s on a desktop, plus the MNIST download). Retraining writes to
  `MNIST/artifacts/` and never changes `MNIST/pretrained/`. Another CPU, OS or
  torch version may give slightly different weights. `reproduce.py` always uses
  the shipped ones, but the other tools use `MNIST/artifacts/` when it exists.
- **The board:** [board/README.md](board/README.md) has the Vivado build, the
  firmware and how to rerun the sweep.

## Repo Overview

|                       Folder | Contents                                                                         |
| ---------------------------: | -------------------------------------------------------------------------------- |
|       [MNIST/](MNIST/README.md) | Training, quantization, golden model, compiler, simulators and performance model |
|           [RTL/](RTL/README.md) | The TPU (SystemVerilog) and its testbench                                        |
|       [board/](board/README.md) | Vivado project, firmware and the measurement sweep                               |
| [analysis/](analysis/README.md) | Board measurements, figures and findings                                         |
|         [draw/](draw/README.md) | App: draw a digit and classify it on the board                                   |
|                `examples/` | Earlier board examples, and the seven-segment display modules                    |
|                   `tests/` | Python and RTL tests                                                             |

The MNIST dataset is by Yann LeCun, Corinna Cortes and Christopher Burges.

## Project Details: TPU RTL

The TPU is written in SystemVerilog. It runs programs compiled by
`MNIST/compiler.py` and matches the golden model bit for bit, both in
simulation and on the board. The processing elements, bias stage and ReLU stage
are adapted from tiny-tpu, a 2x2, 16-bit fixed-point design, and the array is
rewritten as 8x8 with the same wiring pattern. The sequencer, accumulator, DMA
sink and AXI interface are new. The original tiny-tpu files are in
`RTL/tiny_tpu_ref/`. [RTL/README.md](RTL/README.md) has the cycle-by-cycle
timing, the register map and the role of each file.

### How a tile runs

Weights are split into 8x8 tiles of 64 bytes each.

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

Each processing element has an active weight and a shadow weight, so the next
tile loads while the current one is in use. Loading a tile takes 8 cycles. A
batch of 8 also uses each tile for 8 cycles, so the array can run tiles back to
back when their weights are ready. With every weight on-chip and full DDR
speed, a batch takes 7,548 cycles in simulation, and the array is active for
6,400 of them. Most of the rest is spent waiting for the input images. With one
image at a time (the demo), weight loading takes most of the time.

### Memories

| Memory | Size                     | Holds                                                                                |
| ------ | ------------------------ | ------------------------------------------------------------------------------------ |
| WMEM   | 7,168 x 64 bits (56 KB)  | Weights: the pinned tiles and two 32-tile staging slots. It plays the role of CMEM   |
| AMEM   | 1,024 x 64 bits (8 KB)   | Input batch, hidden activations and biases                                           |
| IMEM   | 4,096 x 64 bits (32 KB)  | The program                                                                          |
| OUT    | 16 x 64 bits (128 bytes) | Logits, which the ARM reads                                                          |

### Instructions

The sequencer runs 64-bit instructions in order and stalls only for the reasons
below. The compiler handles every other hazard. There is also a `NOP`.

| Instruction  | What it does                                                                      | Waits for                                                          |
| ------------ | --------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| `DMA_LOAD` | Queues a transfer from DDR into WMEM or AMEM                                      | Weight loader not reading; room in the 4-entry queue               |
| `WAIT`     | Waits for a transfer to finish                                                    | That transfer                                                      |
| `LOAD_W`   | Copies one tile from WMEM into the shadow weights                                 | Weight loader free; previous swap far enough through the array     |
| `MATMUL`   | Runs 1-16 input rows through the array into ACC, and can swap in the new weights | Previous `MATMUL`'s rows read; for a swap, a loaded shadow weight |
| `ACTIVATE` | Adds the bias, rounds, shifts, clips to int8, applies ReLU if set, and stores     | Array drained; then blocks until its rows are written              |
| `HALT`     | Ends the program                                                                  | Array drained; weight loader and `ACTIVATE` finished              |

### DDR and the host

- **Data:** the ARM sends weights, biases and images through an AXI DMA as a
  64-bit AXI-Stream. The TPU accepts data only for a queued `DMA_LOAD`, so the
  ARM must send it in the order the `DMA_LOAD`s run.
- **DDR speed:** a throttle register, N, limits the stream to one 8-byte beat
  every N cycles. The sweep uses N = 1 to 16, which is 727 to 45 MB/s.
- **Control:** the ARM loads and starts programs, then reads the results, over
  AXI4-Lite. Six counters measure each run: total, active, weight-stall,
  DMA-wait and weight-load cycles, plus DDR bytes.

### On the board

| Result (Vivado 2024.1, whole block design) | Value                                                        |
| ------------------------------------------ | ------------------------------------------------------------ |
| Clock                                      | 90.909 MHz, with 0.139 ns of slack. 100 MHz misses by 0.418 ns |
| LUTs                                       | 8,762 (61 %)                                                 |
| Flip-flops                                 | 5,592                                                        |
| Block RAM tiles                            | 26 of 50                                                     |
| DSP48s                                     | 0: Vivado builds the 64 multipliers from LUTs                |

At 100 MHz, every failing path is in `ACTIVATE`'s rounding, shifting and
clipping stage. [board/README.md](board/README.md) has the block design, and
how to build and run it.

### How it is tested

The RTL tests (`tests/python/test_rtl.py`) drive the same two ports as the
firmware. They cover:

- All 19 configs, compared with the golden model, the compiler's DDR byte count
  and the performance model's six counters.
- Batch sizes 1 to 8, throttles up to 64, and random gaps in the incoming data.
- 30 random programs, compared with the instruction simulator.

They do not cover `MATMUL` without a weight swap, which the compiler never
emits, or the soft reset. Timing and the real DMA are only tested on the board.

## Project Details: MNIST

[MNIST/](MNIST/README.md) is the Python side: it trains and quantizes the
model, compiles it into TPU programs, and checks every step against the golden
model. All shared constants are in `MNIST/config.py`, which also generates the
RTL's constants (`RTL/src/tpu_pkg.sv`).

### The model

- **Network:** 784 -> 64 (ReLU) -> 10. The output layer is padded to 16 columns
  to fit the 8x8 array. That makes 800 weight tiles (784 + 16), or 51,200
  bytes, so all of them fit in WMEM.
- **Input:** `x = pixel >> 1` (0 to 127), with no other normalization, so
  training uses the same inputs as the hardware.
- **Training:** 15 epochs of Adam in PyTorch on the CPU, with small random
  rotations, shifts and scaling, and a fixed seed (6800).
- **Quantization:** int8 weights and activations and int32 biases, with
  power-of-two scales. Rescaling is therefore just a shift:
  `y = clip((acc + bias + 2^(s-1)) >> s, -128, 127)`, followed by ReLU in the
  hidden layer. The activation scales come from the 99.99th percentile over
  10,000 training images.

| Shipped model (`MNIST/pretrained/`)     | Value                      |
| --------------------------------------- | -------------------------- |
| Float accuracy                          | 97.33 %                    |
| Integer (golden model) accuracy         | 97.27 % (9,727 of 10,000)  |
| First 1,000 test images, golden and board | 969 correct              |
| Saturated logits / hidden values        | 0 % / 0.0003 %             |
| Shifts                                  | s1 = 11, s2 = 8            |

If `MNIST/artifacts/` has a model, every tool except `reproduce.py` uses it
instead of the shipped one, including the firmware build. To go back, delete
that folder and run `python -m MNIST.build_all`. `--clean` would retrain the
model.

### From model to TPU program

The compiler takes three settings:

- **P** is how many weight tiles stay in WMEM (pinned). They are loaded once,
  by a program called PRELOAD. P = 0 is the normal TPU, and P = 800 is full
  CMEM.
- **Prefetch** matters when tiles are streamed. The other tiles come from DDR
  for every batch, up to 32 at a time. With prefetch on, the next group loads
  into one staging slot while the array uses the other. With prefetch off, the
  TPU waits for each group to load.
- **B** is the batch size, up to 8.

The sweep runs P = 0, 100, ..., 800 with prefetch on and off at B = 8. With the
demo (P = 800, B = 1), that makes 19 configs. Each one runs at 5 DDR speeds,
for 95 measurements. A program is 1,618 to 1,666 instructions, including
PRELOAD, and IMEM holds 4,096.

### How each step is checked

| Step                  | File                            | Checked against                                                                                                                                                      |
| --------------------- | ------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Golden model          | `golden.py`                   | Plain Python loops, and the accuracy targets                                                                                                                         |
| Compiler              | `compiler.py`                 | Its own rule checks; removing any `WAIT` must be caught in the configs tested                                                                                      |
| Instruction simulator | `isasim.py`                   | Golden model, bit for bit. It also stops on hazards, such as reading data before it arrives                                                                          |
| RTL in Verilator      | `rtlsim.py`                   | Golden model, bit for bit                                                                                                                                            |
| Performance model     | `perfmodel.py`                | All six RTL counters, exactly                                                                                                                                        |
| Board                 | `harness.py` (records the run) | Golden model, bit for bit, in all 95 measurements. DDR bytes match the compiler, and total cycles are within 0.017 % of the performance model                         |

[MNIST/README.md](MNIST/README.md) lists the setup, commands and generated
files.
