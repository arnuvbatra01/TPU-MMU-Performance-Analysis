# Board: the TPU on the Blackboard

Bitstream, platform and a bare-metal program for `RTL/` on the RealDigital
Blackboard (XC7Z007S). The weights, the programs and 1,000 test images are
compiled into the ELF. At boot it runs a self-test on those images, then the
CMEM sweep (every config at every DDR throttle, printed as CSV for the
harness, about 6 s), then serves the draw app (`draw/`): it waits on the UART
for a 28x28 image from the laptop, runs it through the TPU over the DMA with
the weights still pinned, and replies with the logits. The predicted digit
goes on the seven-segment display through the `DISPLAY` register.

```sh
# once per model: headers for the firmware (MNIST/artifacts/*.h)
python -m MNIST.build_all

# bitstream + XSA (about 6 min), then the ELF (about 2 min)
cd board/build && vivado -mode batch -source ../vivado/build.tcl && cd ../..
xsct board/firmware/build.tcl

# with the board plugged in: open the UART, then program and run over JTAG
python -m serial.tools.miniterm /dev/ttyUSB1 115200      # in another terminal
xsct board/firmware/run.tcl
```

`build_all` uses the model in `MNIST/artifacts/` if there is one, else the
shipped one in `MNIST/pretrained/`, which the recorded sweep ran. To make sure
you build the shipped model, delete `MNIST/artifacts/` first.

## Draw demo

After `run.tcl`, close miniterm (two programs reading one port split the
bytes between them), then on the same machine:

```sh
python -m draw.protocol check-board -n 100     # no window: 100 test images, compared with golden.py
python -m draw.draw_app --board                # draw a digit
```

Both default to `/dev/ttyUSB1` (`config.DEFAULT_PORT`). `check-board` sends
test images 1000 onwards, which the ELF does not hold, so every answer has
come over the link. The protocol is in `draw/README.md`. The board answers a
bad checksum with error 1, a frame that stops for 250 ms with error 2, and a
failed run with error 3 (timeout) or 4. After a failed run it soft-resets the
TPU and the DMA and keeps serving: SOFT_RESET keeps IMEM, WMEM and AMEM, so
the weights stay pinned.

Run `vivado` from `board/build/` (it drops `ps7_summary.html` in the working
directory). All output goes to `board/build/` (gitignored). Needs Vivado and
Vitis 2024.1 (`vivado`, `xsct` on the PATH).

## Files

| File | What it does |
| --- | --- |
| `vivado/build.tcl` | Block design, synthesis, implementation, `tpu_board.bit`, `tpu_board.xsa`, utilization and timing reports |
| `vivado/ps7_blackboard.tcl` | PS7 settings copied from `~/DMA_Test` (the design that already runs `dma_display`): DDR3L, UART1 on MIO 48/49, GP0 and HP0 |
| `vivado/tpu_board.xdc` | Display and switch pins (same as `examples/counter/display_num.xdc`) |
| `firmware/src/tpu_demo.c` | Self-test, then the board side of `draw/protocol.py` |
| `firmware/build.tcl` | xsct: platform from the XSA (stdout on `ps7_uart_1`), app, `tpu_demo.elf` |
| `firmware/run.tcl` | xsct: reset, program the FPGA, `ps7_init`, download, run (what Vitis's Run button does) |

## Block design

```
PS7 M_AXI_GP0 -> AXI Interconnect -> AXI DMA S_AXI_LITE   0x4040_0000
                                  -> tpu_0 s_axi          0x43C0_0000 (4 KB)
AXI DMA M_AXI_MM2S -> AXI Interconnect -> PS7 S_AXI_HP0 (DDR)
AXI DMA M_AXIS_MM2S (64-bit) -> tpu_0 s_axis
tpu_0 sw / seg / an -> board pins
```

Same shape as DMA_Test with `tpu_top` in place of `dma_display`. The DMA is
MM2S only, no scatter-gather, 64 bits on both sides (DMA_Test's was 32), with
a 23-bit length register.

## What the program checks

Each stage prints PASS or stops with FAIL, the reason, `STATUS` and
`DDR_BYTES`, and an `E` on the display.

| Stage | Checks | If it fails |
| --- | --- | --- |
| [1] AXI4-Lite | `ID` = 0x54505538, `VERSION` = 0x00010100, `DISPLAY` reads back; the display shows 8 | Wrong bitstream, wrong base address, or `ps7_post_config` not run (PL not reachable) |
| [2] IMEM | `IMEM_ADDR` ends at the program length (1,618 instructions for the demo) | Register writes are lost |
| [3] PRELOAD | The program halts and `DDR_BYTES` = 51,520 | Timed out in `WAIT` with `DDR_BYTES` short: the stream is not arriving (DMA config, cache flush, HP0) |
| [4] INFER, image 0 | The 16 logits equal `golden_logits[0]`; the display shows the predicted digit | Logits differ: datapath, timing or layout problem; the program prints both sets |
| [5] 1,000 images | Bit-exact count, TPU vs golden accuracy, cycles per run | |
| [6] Sweep | 19 configs x 5 throttles on all 1,000 images: one `CSV,` line each, then `DONE` | A row prints `FAIL <config> throttle <N>: <reason>` instead of CSV; the TPU is recovered and the sweep goes on |
| [7] Serve | Reloads the demo config, then waits for image frames from the draw app; one line per frame on the UART | Error frames, see Draw demo |

Demo config (`P = 800`, all weights pinned, `B = 1`). These are the Verilator
numbers. The recorded board run (`analysis/data/results_raw.log`) got exactly
the same for PRELOAD and for image 0:

| Run | total | active | wstall | dmawait | ddr_bytes |
| --- | --- | --- | --- | --- | --- |
| PRELOAD | 6,444 | 0 | 0 | 6,438 | 51,520 |
| INFER (one image) | 6,728 | 800 | 5,550 | 104 | 832 |

The simulation assumes the stream always has data waiting. The real DMA can
add a few cycles of `dmawait`: the 1,000 self-test images took 6,728 to 6,750
cycles each. A much larger `dmawait` means the DMA is not delivering one 8-byte
beat per cycle. The other counters should match exactly.

## Clock and timing

`FCLK_MHZ` picks the PL clock (default 90, which the PS makes as 1000 MHz / 11
= 90.9 MHz). Vivado 2024.1 results for the whole block design:

| FCLK | RTL | WNS | LUTs | FFs | BRAM tiles | DSP48 |
| --- | --- | --- | --- | --- | --- | --- |
| 100 MHz | as committed | -0.418 ns | 8,786 (61 %) | 5,592 | 26 / 50 | 0 |
| 100 MHz | `(* use_dsp = "yes" *)` on `module pe` | -0.385 ns | 3,876 (27 %) | | 26 / 50 | 64 / 66 |
| **90.9 MHz** | **as committed (the default)** | **+0.139 ns** | 8,762 (61 %) | 5,592 | 26 / 50 | 0 |

At 100 MHz every failing path is ACTIVATE's requantize stage (`relu_child`):
the rounding add, the 34-bit arithmetic shift and the clip in one cycle, 18
logic levels. Vivado also builds the 64 PE
multipliers from LUTs unless `pe` carries `use_dsp`. That attribute halves the
LUT count but does not fix the requantize path. Cycle counts do not depend on
the clock; `config.F_CLK_HZ` is 90.909 MHz, which the harness and `analysis/`
use to convert cycles to time.

`ps7_init` sets the PL clock, so always use the one from this design's XSA
(`run.tcl` does) and not DMA_Test's.

## The sweep

Every boot runs it; to record it, start the capture first:

```sh
python -m MNIST.harness capture --out analysis/data   # waits for the CSV lines, stops at DONE
xsct board/firmware/run.tcl                           # second terminal
python -m analysis.plot_sweep                         # figures and summary in analysis/
```

Config outer, throttle inner: each config's program is loaded and PRELOADed
once, then only `THROTTLE` changes between its five rows. The counters in a
row are summed over the INFER runs only (125 batches of 8, or 1,000 of 1 for
the demo config), as `harness.predicted_ddr_bytes` expects. The throttle
values come from `TPU_THROTTLES` in `program.h` (`config.THROTTLES`).

The recorded sweep (2026-11-23) has 95 rows, none failed, and took 5.9 s.
Keeping all the weights in CMEM was 1.04x faster than streaming them at full
DDR speed, and 5.98x faster at 1/16 speed (B = 8, prefetch on). See
`analysis/README.md`. Capturing again with `--out analysis/data` replaces this
recorded data.
