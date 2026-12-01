# analysis: the CMEM sweep measured on the board

The sweep from `board/` (19 configs x 5 DDR throttles, all 1,000 test images
per row) measured on the Blackboard at 90.909 MHz on 2026-11-23, with the
figures and tables made from it. `summary.md` has the tables behind most of
the numbers below, but not the rooflines' GOPS and ops per DDR byte.

```sh
# record (board plugged in): start the capture, then program and run
python -m MNIST.harness capture --out analysis/data
xsct board/firmware/run.tcl

# figures + summary.md from data/results.csv (about 3 s)
python -m analysis.plot_sweep
```

`python reproduce.py`, with or without Docker, redraws all seven figures from
the same CSV into its output folder. It fails if `summary.md` comes out
different, but it does not compare the images (see the top-level README).

| Path | What it is |
| --- | --- |
| `data/results.csv` | The board's 95 rows (columns: `config.CSV_COLUMNS`). Measured, so keep it |
| `data/results_raw.log` | Everything the board printed during the capture, self-test included |
| `plot_sweep.py` | Reads the CSV, predicts every row with `MNIST/perfmodel.py`, draws the figures, writes `summary.md` |
| `figures/fig*.png`, `.pdf` | The figures (PDF for the report). 6 and 7 compare CMEM with normal, 1-4 show the whole sweep, and 5 checks the board against the model |
| `summary.md` | Checks, throughput, cycle and speedup tables (generated) |

The guide's four report figures, in the harness's own format, come from the
same CSV: `python -m MNIST.harness figures --csv analysis/data/results.csv
--out analysis/figures/harness`.

## CMEM vs normal

The headline comparison, with nothing else varied but the DDR bandwidth:

- **Normal** (`P = 0`): all 800 weight tiles are streamed from DDR for every
  batch, through two small on-chip staging buffers.
- **CMEM** (`P = 800`): all 800 weight tiles stay on-chip. They are loaded
  once, before the measurement, and that load is not counted.

![CMEM vs normal](figures/fig6_cmem_vs_normal.png)

| DDR bandwidth | Normal (k inf/s) | CMEM (k inf/s) | CMEM speedup |
| ---: | ---: | ---: | ---: |
| 727 MB/s (N = 1) | 92.7 | 96.3 | 1.04x |
| 364 MB/s (N = 2) | 49.3 | 87.3 | 1.77x |
| 182 MB/s (N = 4) | 25.0 | 73.5 | 2.94x |
| 91 MB/s (N = 8) | 12.6 | 55.8 | 4.44x |
| 45 MB/s (N = 16) | 6.3 | 37.7 | 5.98x |

Both columns are the prefetch-on rows at B = 8. Prefetch makes the normal TPU
faster, so this is the stronger baseline: against normal without prefetch,
CMEM would look better (1.85x at N = 1, 6.29x at N = 16). With everything
pinned the prefetch-on and prefetch-off programs are identical. The input
images come from DDR in both cases, so CMEM slows down with bandwidth too.

The same ten runs on a roofline:

![CMEM vs normal roofline](figures/fig7_roofline_cmem_vs_normal.png)

- **Normal is limited by DDR.** It does 14.3 ops per DDR byte and reaches
  92-99.7 % of its roof at every speed. At 727 MB/s that roof (10.4 GOPS) is
  already close to the compute peak (11.6), so CMEM has little left to gain.
- **CMEM needs 9.2x less DDR traffic** (784 bytes per image instead of 7,184),
  so it does 130.6 ops per DDR byte. Its roof is then the compute peak at every
  speed except 45 MB/s, where it is still DDR (5.9 GOPS).
- **CMEM stays below its roof** (49-85 % of it). The roofline assumes transfers
  and compute overlap, but the program waits for the whole input batch before
  its first MATMUL. That is 784 x N cycles per batch, and the measured DMA wait
  matches it within 15 cycles. At N = 1 to 8 this wait is 68-95 % of the gap.
  At N = 16 the input transfer sets the roof, and the gap is mostly the 6,400
  compute cycles per batch that do not overlap it.

The other figures look inside this comparison: partial pinning, prefetch, and
where the cycles go.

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
- Rows that are not bit-exact are left out of figures 1-4, 6 and 7 and listed as
  a warning (none in this run).
- Colours: throttle is ordinal (each step halves the bandwidth), so it is one
  blue ramp, darker = more bandwidth; the cycle categories use fixed
  categorical slots. Both were checked with the data-viz palette validator.
  Figures 6 and 7 reuse two of those slots: orange for normal, blue for CMEM.
