# analysis: the CMEM sweep measured on the board

The sweep from `board/` (19 configs x 5 DDR throttles, all 1,000 test images
per row) measured on the Blackboard at 90.909 MHz on 2026-11-23, with the
figures and tables made from it. The tables behind the numbers below are in
`summary.md`.

```sh
# record (board plugged in): start the capture, then program and run
python -m MNIST.harness capture --out analysis/data
xsct board/firmware/run.tcl

# figures + summary.md from data/results.csv (about 3 s)
python -m analysis.plot_sweep
```

| Path | What it is |
| --- | --- |
| `data/results.csv` | The board's 95 rows (columns: `config.CSV_COLUMNS`). Measured, so keep it |
| `data/results_raw.log` | Everything the board printed during the capture, self-test included |
| `plot_sweep.py` | Reads the CSV, predicts every row with `MNIST/perfmodel.py`, draws the figures, writes `summary.md` |
| `figures/fig*.png`, `.pdf` | The figures (PDF for the report) |
| `summary.md` | Checks and the tables behind every figure (generated) |

The guide's four report figures, in the harness's own format, come from the
same CSV: `python -m MNIST.harness figures --csv analysis/data/results.csv
--out analysis/figures/harness`.

## Findings

**The board matches the model.** All 95 rows are bit-exact with the golden
model (969 of 1,000 correct in every row, the same as golden), DDR bytes equal
the compiler's prediction in every row, and total cycles are within 0.017 % of
`perfmodel.py`. Active, weight-stall and weight-load cycles are identical; the
only difference is up to 1.3 cycles of DMA wait per run. So the AXI DMA really
delivers one 8-byte beat per cycle from DDR at 90.9 MHz, and throttle N = 1 is
a true 8 B/cycle (727 MB/s).

![Board vs model](figures/fig5_board_vs_model.png)

**Pinning in CMEM pays off as bandwidth shrinks.** With prefetch on, pinning
all 800 tiles instead of none is worth 1.04x at N = 1, 1.77x at N = 2, 2.94x at
N = 4, 4.44x at N = 8 and 5.98x at N = 16. A 64-byte tile takes 8N cycles to
stream and the array uses it for 8 cycles per batch of 8. At N = 1 streaming
keeps up, so CMEM buys almost nothing. From N = 2 on, throughput follows the
bytes still streamed and climbs steeply as the last tiles are pinned. This is
TPUv4i's argument for CMEM (its Fig. 13).

![Throughput vs pinned capacity](figures/fig1_throughput_vs_pinned.png)

![Speedup from pinning](figures/fig2_pinning_speedup.png)

**Prefetch hides latency, CMEM hides bandwidth.** At full bandwidth with
nothing pinned, prefetch alone takes throughput from 52.0k to 92.7k
inferences/s (1.78x), within 4 % of everything pinned (96.3k). Without
prefetch every streamed tile waits on the DMA, and only pinning recovers it.
Prefetch matters less as bandwidth shrinks (1.43x at N = 2, 1.05x at N = 16),
because then the transfer itself is the bottleneck, not its latency.

![Cycle breakdown](figures/fig3_cycle_breakdown.png)

**The losses are DMA wait, not weight stalls.** Weight stall is under 10
cycles per image in every B = 8 row: the two staging slots keep the array fed
whenever data has arrived. Even fully pinned, a throttle still costs (37.7k
vs 96.3k inferences/s at N = 16), because the input images (6,272 bytes per
batch) still come from DDR.

![Roofline](figures/fig4_roofline.png)

**Batching is the other lever.** The demo config (P = 800, B = 1) runs 13.5k
inferences/s at N = 1 against 96.3k for B = 8: each weight tile takes 8
cycles to load for one row of work, so it spends 5,550 of its 6,728 cycles per
image in weight stall. That is TPUv1's batching argument, and separate from
CMEM.

## Notes

- Throughput is the accelerator's: images x f_clk / the TPU's own cycle
  counter (START to HALT). The ARM's copies and cache flushes between runs
  are not included.
- Rows that are not bit-exact are left out of figures 1-4 and listed as a
  warning (none in this run).
- Colours: throttle is ordinal (each step halves the bandwidth), so it is one
  blue ramp, darker = more bandwidth; the cycle categories use fixed
  categorical slots. Both were checked with the data-viz palette validator.
