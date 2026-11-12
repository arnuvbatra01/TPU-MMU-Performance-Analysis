# MNIST: TPU-on-FPGA Python toolchain

Python side of the INT8 accelerator: trained/quantized MLP, bit-exact golden
model, layouts, assembler/compiler, ISA simulator, exports and report figures.
The spec is `TPU-on-FPGA Python Toolchain Agent Guide.md`; every constant lives
in `config.py` (open RTL questions are `TODO(rtl)` there).

## Setup (openSUSE)

```sh
sudo zypper install python311 python311-tk gcc
python3.11 -m venv .venv && . .venv/bin/activate
pip install -r MNIST/requirements.txt
```

## Commands (run from `ESE_6800/`)

| Command | What it does |
| --- | --- |
| `python -m MNIST.build_all` | Train (if no model yet), quantize, compile + check all 19 configs, verify the simulator against golden, export everything, draw fake-CSV figures (~25 s on CPU) |
| `python -m MNIST.build_all --clean` | Same, from an empty `artifacts/` (retrains) |
| `pytest tests/python` | Acceptance tests 1-13 (~17 s) |
| `python -m draw.draw_app` | The drawing demo; see `draw/README.md` |
| `python -m MNIST.harness capture --port /dev/ttyUSB0` | Record the board sweep to `results/results.csv` |
| `python -m MNIST.harness figures --csv MNIST/results/results.csv --fclk 100e6` | The four report figures |

## Current numbers (SPEC_VERSION 1.0.0, seed 6800)

| Metric | Value | Target |
| --- | --- | --- |
| Float accuracy | 97.34 % | >= 97.0 % |
| Integer golden accuracy | 97.35 % | >= float - 0.5 |
| Logit saturation | 0.003 % | < 0.1 % |
| Hidden saturation | 0.001 % | reported |
| Exponents | fx 7, fw1 7, fw2 6, fh 3, fo 2 | |
| Shifts | s1 = 11, s2 = 7 | 0..31 |
| INFER length | 1,618-1,666 instructions | <= 4,096 with PRELOAD |

## Outputs (`MNIST/artifacts/`, gitignored)

`weights.h`, `inputs.h` (+ `inputs.bin`, `inputs_incbin.S`), `program.h`,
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
- `perfmodel.py` is a simple interlock/DMA timing model (`PERF_*` in config.py)
  used only for the fake CSV; real counters come from the RTL.
- Rebuilds are byte-identical on one machine. Float training on a different
  CPU or torch build (e.g. Kaggle) may differ slightly; everything downstream is
  integer and regenerates consistently from whatever model is trained.
