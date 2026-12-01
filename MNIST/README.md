# MNIST: TPU-on-FPGA Python toolchain

Python side of the INT8 accelerator: trained/quantized MLP, bit-exact golden
model, layouts, assembler/compiler, ISA simulator, exports and report figures.
The spec is `TPU-on-FPGA Python Toolchain Agent Guide.md`; every constant lives
in `config.py`. The RTL it drives is in `RTL/` (see `RTL/README.md`).

**Spec 1.1.0 differs from the guide in one place:** there is no DataMover. The
ARM pushes the DDR data through an AXI DMA and the hardware takes it in
`DMA_LOAD` issue order (`ddr_off` is informational). `program.h` lists the
transfers per program. Details are in `RTL/README.md`; the guide still
describes the old scheme.

## The shipped model

`pretrained/` holds the model the board ran: `model_fp32.pt` (float weights),
`qmodel.npz` (integer weights) and `qparams.json` (exponents, shifts and
accuracy). The logits the board printed for image 0
(`analysis/data/results_raw.log`) match it.

**A model in `artifacts/` is used instead of the shipped one** by everything
except `reproduce.py`, including the headers `build_all` writes for the
firmware. Another model gives other logits and another accuracy. To go back to
the shipped model, delete `MNIST/artifacts/` and run
`python -m MNIST.build_all`. Do not use `--clean` for this: it retrains.

## Setup

Python 3.11 or later, from the repo's top folder:

```sh
python3 -m venv .venv && . .venv/bin/activate
pip install -r MNIST/requirements.txt
```

On openSUSE, first run `sudo zypper install python311 python311-tk gcc`, and
use `python3.11` in the first command. The RTL simulation also needs Verilator
5 or later, g++ and make. Only checking the results needs less: use Docker, or
the top-level `requirements.txt` (see the top-level README).

## Commands (run from `ESE_6800/`)

| Command | What it does |
| --- | --- |
| `python reproduce.py` | Check the project's results with the shipped model (see the top-level README) |
| `python -m MNIST.build_all` | Take the float model from `artifacts/`, else `pretrained/`. Quantize it, compile + check all 19 configs, verify the simulator against golden, export everything, draw fake-CSV figures (~11 s) |
| `python -m MNIST.build_all --retrain` | Same, but train the float model first (~20 s more) |
| `python -m MNIST.build_all --clean` | Same as `--retrain`, from an empty `artifacts/` |
| `python -m MNIST.data` | Download the MNIST test set (1.7 MB, checked by SHA-256). It needs only numpy; training and `build_all` also need the training set, which torchvision loads |
| `pytest tests/python` | Acceptance tests 1-13 plus the RTL tests (~30 s). The RTL simulations skip without Verilator 5, the drawing-sample test skips until `draw/samples/` has samples, and the window test skips unless `DRAW_GUI_TEST=1` |
| `python -m MNIST.rtlsim --config all` | Run the RTL in Verilator against golden for every config |
| `python -m MNIST.rtlgen` | Regenerate `RTL/src/tpu_pkg.sv` after changing `config.py` |
| `python -m draw.draw_app` | The drawing demo; see `draw/README.md` |
| `python -m MNIST.harness capture` | Record the board sweep to `MNIST/results/` (the recorded sweep used `--out analysis/data`) |
| `python -m MNIST.harness figures --csv MNIST/results/results.csv` | The four report figures |

## Numbers for the shipped model (SPEC_VERSION 1.1.0, seed 6800)

| Metric | Value | Target or source |
| --- | --- | --- |
| Float accuracy | 97.33 % | >= 97.0 % |
| Integer golden accuracy | 97.27 % (9,727 of 10,000) | >= float - 0.5 points |
| First 1,000 test images | 969 correct | the same on the board |
| Logit saturation | 0 % | < 0.1 % |
| Hidden saturation | 0.0003 % | reported |
| Exponents | fx 7, fw1 7, fw2 6, fh 3, fo 1 | |
| Shifts | s1 = 11, s2 = 8 | 0..31 |
| INFER length | 1,613-1,663 instructions | |
| PRELOAD + INFER length | 1,618-1,666 instructions | <= 4,096 |
| Cycles per batch of 8, all pinned, N = 1 | 7,548 (6,400 active) | simulation; the board averaged 7,549 |
| Cycles per image, demo (B = 1), N = 1 | 6,728 | simulation; the same for image 0 on the board |

## Outputs (`MNIST/artifacts/`, gitignored)

`weights.h`, `inputs.h` (+ `inputs.bin`, `inputs_incbin.S`), `program.h`
(programs and the DMA transfers to push for each), `tpu_regs.h` (register map),
`wblob.mem`, `xbatch0.mem`, `prog_<id>.mem`, `golden_vectors.npz`,
`golden/*.mem` (layouts in `golden/README.txt`), `qparams.json`, `qmodel.npz`,
`manifest.json` (SPEC_VERSION + sha256 of every file). The `.mem` files, golden
vectors, qparams and manifest are mirrored to `RTL/verif/vectors/`.

`.mem` files hold only `%016x` lines (no comments) so any reader works; their
SPEC_VERSION is in `manifest.json`.

## Choices the guide left open

- Hidden-layer calibration uses post-ReLU |h| (what is stored); logits use |logits|.
- `h_acc` / `logit_acc` in the golden vectors are the raw accumulators
  (sum x*W) **without** bias, i.e. the ACC register contents before ACTIVATE.
- The simulator and static check treat a staging DMA as occupying its whole
  32-tile slot until WAITed (obligation 2 is per slot), and also reject: HALT
  with a DMA or LOAD_W outstanding, reads of never-written memory, MATMUL with
  swap = 0, and accum = 0 while a block is still un-ACTIVATEd.
- `perfmodel.py` replays the sequencer's interlocks with the RTL's timings
  (`RTL_*` in config.py). pytest checks that it equals the Verilator counters
  exactly, so the "fake" CSV and figures show what the RTL does. It assumes the
  ARM always has stream data waiting. That nearly holds on the board: total
  cycles are within 0.017 % of the model in all 95 rows (`analysis/README.md`).
- The simulator also checks the pushed stream: each `DMA_LOAD` must ask for
  exactly the next bytes the host sends.
- Rebuilds are byte-identical on one machine. Float training on a different
  CPU or torch build (e.g. Kaggle) may differ slightly; everything downstream is
  integer and regenerates consistently from whatever model is trained.
  Requantizing the shipped float model on macOS gave the shipped integer
  weights exactly.
