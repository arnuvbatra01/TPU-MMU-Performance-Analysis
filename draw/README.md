# draw: digit-drawing demo

Draw a digit on the laptop. The app shows what the board predicts next to the
golden model's prediction. The board also puts its digit on the seven-segment
display.

Install the packages with `pip install -r MNIST/requirements.txt`. On openSUSE,
tkinter comes from `sudo zypper install python311-tk`.

The golden model is the one in `MNIST/artifacts/` if there is one, else the
shipped one in `MNIST/pretrained/`, so you don't have to build anything first.
With a board, it must be the model the firmware was built with, or the logits
will not match (see `MNIST/README.md`).

```sh
python -m draw.draw_app                                  # Offline: golden.py only
python -m draw.draw_app --board --port /dev/ttyUSB1      # with the Blackboard
python -m draw.draw_app --zoom 2                         # window scale (default: fit the screen)
python -m draw.protocol fake-board                       # no board? a pty that answers like one
python -m draw.protocol check-board -n 100               # board check without the window
python -m draw.draw_app --screenshot draw/screenshot.png # picture of the window, no display needed
```

![The demo window after drawing a 3](screenshot.png)

The picture is rendered offscreen by `--screenshot`, with the board's answer
simulated from the golden model. The live window uses the system fonts, so
text looks slightly different.

| Input | Action |
| --- | --- |
| Mouse drag | Draw (white round brush, 10 px radius) |
| Release | Predict after 300 ms |
| Enter / Predict | Predict now |
| Esc / Clear | Clear the canvas |
| Ctrl + / Ctrl - / Ctrl + wheel | Zoom the window in 25 % steps (75-400 %); Ctrl 0 goes back to the starting size |
| 0-9 | Save the drawing as `draw/samples/<label>_<n>.npz` |
| Offline / Board switch, Port, Baud | Choose the backend. The serial port opens on first use and reopens if Port or Baud changes |
| Hover a logit row | Exact golden and board values for that class |

The window has three cards:

- **Draw**: the 280x280 canvas. It shows the same strokes that get preprocessed,
  redrawn at the zoom; the drawing itself stays 280x280 at any zoom.
- **Model input**: the preprocessed 28x28 input at 5x scale (the main debugging
  aid), with the ink bounding box and the centring shift.
- **Results**: the golden digit, the board's digit on a seven-segment display
  like the Blackboard's, a verdict line (bit-exact or not, cycle count and
  round-trip time), and the int8 logits as bars. Golden is always blue and the
  board always orange. The display shows `-` while waiting and `E` on an error.

The look lives in `ui.py`: `paint(scene, state)` draws the whole window from a
small state object, either onto the Tk canvas or into an offscreen image.
The layout is in logical pixels; `ui.set_zoom()` scales positions and fonts
and redraws the shapes at the new size, so the window stays sharp. At startup
the zoom fills at most 80 % of the screen width and 75 % of its height
(2.75 on a 3840x2160 monitor, 1.25 on 1920x1080).
Colours are the `UI_*` tokens in `MNIST/config.py`.

## Preprocessing (`preprocess()`, no tkinter needed)

Crop to the drawn pixels, resize so the longer side is 20 px (LANCZOS), paste
centred into 28x28, shift so the centre of mass sits at (14, 14), blur with
sigma 0.5, then x = pixel >> 1. Real MNIST digits also centre at (14.0, 14.0)
and their longer side is always 20 px. Sigma 0.5 scored best on training
images (`PRE_BLUR_SIGMA` in `MNIST/config.py`). Upscaled and thresholded MNIST
test digits keep 97.15 % accuracy with the shipped model, against 97.27 % for
the originals (test 12 allows a 2-point drop).

## Samples

Press a digit key after drawing to save a labelled sample. Commit the files:
`pytest` checks that preprocessing still gives the same result for every
sample, and once there are 20 or more it checks the >= 90 % accuracy target.
There are no samples in the repo yet, so that test is skipped.

## Serial protocol (`protocol.py`)

| Direction | Frame |
| --- | --- |
| Laptop -> board | `A5 5A 'I'`, 784 bytes of x, checksum = sum mod 256 (788 B, about 70 ms) |
| Board -> laptop | `A5 5A 'R'`, digit, 16 int8 logits, cycles u32 LE, checksum of those 21 bytes (25 B) |
| Board -> laptop | `A5 5A 'E'`, error code (4 B) |

The reader resyncs on `A5 5A`, so debug prints from the board are harmless.
Each request times out after 2 s and is retried once.

The guide doesn't define the error codes. The firmware
(`board/firmware/src/tpu_demo.c`) and `config.BOARD_ERRORS` use these:

| Code | Meaning |
| --- | --- |
| 1 | Bad checksum |
| 2 | Bad or truncated frame: no byte arrived for 250 ms |
| 3 | Accelerator timeout |
| 4 | Accelerator error |

After 3 or 4 the firmware soft-resets the TPU, resets the DMA and keeps
serving. The weights stay pinned.
