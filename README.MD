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

| Check | What it shows |
| --- | --- |
| 1. Golden model | The bit-exact Python model gets 969 of the first 1,000 test images right, the same as the board, and 9,727 of all 10,000 |
| 2. RTL | The SystemVerilog TPU, simulated in Verilator, gives the golden model's logits bit for bit (demo config, 16 images) |
| 3. Sweep | All 95 board measurements (19 configs x 5 DDR throttles), simulated again. Logits are bit-exact; DDR bytes, active, weight-stall and weight-load cycles equal the board's; total cycles are within 0.05 % (0.017 % at worst here). It prints the pinning and prefetch speedups, board next to RTL |
| 4. Analysis | Redraws the figures and tables from the board's data. `summary.md` must equal [analysis/summary.md](analysis/summary.md) |


### Without Docker

With Python 3.13:

```sh
pip install -r requirements.txt
python reproduce.py --no-rtl   # checks 1 and 4
python reproduce.py            # all four: also needs Verilator 5+, g++ and make
```

### Optional: tests, retraining, and the board

- **Tests and retraining** need torch: `pip install -r MNIST/requirements.txt`.
  Then run `pytest tests/python`, or `python -m MNIST.build_all --retrain` (25 s
  on the desktop above, plus the MNIST download). Retraining writes to
  `MNIST/artifacts/` and never changes `MNIST/pretrained/`. Another CPU, OS or
  torch version may give slightly different weights. `reproduce.py` always uses
  the shipped ones, but the other tools use `MNIST/artifacts/` when it exists.
- **The board:** [board/README.md](board/README.md) has the Vivado build, the
  firmware and how to rerun the sweep.

## What is where

| Folder | Contents |
| --- | --- |
| [MNIST/](MNIST/README.md) | Training, quantization, golden model, compiler, simulators and performance model |
| [RTL/](RTL/README.md) | The TPU (SystemVerilog) and its testbench |
| [board/](board/README.md) | Vivado project, firmware and the measurement sweep |
| [analysis/](analysis/README.md) | Board measurements, figures and findings |
| [draw/](draw/README.md) | App: draw a digit and classify it on the board |
| `examples/` | Earlier board examples, and the seven-segment display modules |
| `tests/` | Python and RTL tests |

The MNIST dataset is by Yann LeCun, Corinna Cortes and Christopher Burges.
