"""Draw a digit, classify it with golden.py and (optionally) the board.

    python -m draw.draw_app                       # Offline mode (golden.py only)
    python -m draw.draw_app --board --port /dev/ttyUSB1 --baud 115200
    python -m draw.draw_app --zoom 2              # window scale (default: fit the screen)
    python -m draw.draw_app --screenshot out.png  # offscreen picture of the window
    python -m draw.protocol fake-board            # a pty that answers like the board

Keys: 0-9 save the drawing as draw/samples/<label>_<n>.npz, Esc clears,
Enter predicts, Ctrl + / Ctrl - (or Ctrl + mouse wheel) zoom, Ctrl 0 goes back
to the starting size. Prediction also runs 300 ms after each mouse release.

Preprocessing (preprocess()) mimics how MNIST was made and has no tkinter
dependency, so tests and scripts can import it on machines without tk.
"""
from __future__ import annotations

import argparse
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from MNIST import config as C

MNIST_SIDE = C.IMG_H  # 28


# --------------------------------------------------------------------------
# Drawing model (Pillow image mirrors every stroke on the canvas)
# --------------------------------------------------------------------------
def new_drawing() -> Image.Image:
    return Image.new("L", (C.CANVAS_SIZE, C.CANVAS_SIZE), 0)


def draw_segment(img: Image.Image, p0: tuple[float, float], p1: tuple[float, float],
                 radius: float = C.BRUSH_RADIUS) -> None:
    """Round-brush segment p0 -> p1 (x, y) in white."""
    d = ImageDraw.Draw(img)
    (x0, y0), (x1, y1) = p0, p1
    if (x0, y0) != (x1, y1):
        d.line([(x0, y0), (x1, y1)], fill=255, width=int(round(2 * radius)))
    for x, y in (p0, p1):
        d.ellipse([x - radius, y - radius, x + radius, y + radius], fill=255)


def draw_strokes(strokes: list[list[tuple[float, float]]], radius: float = C.BRUSH_RADIUS,
                 img: Image.Image | None = None) -> Image.Image:
    img = new_drawing() if img is None else img
    for s in strokes:
        if len(s) == 1:
            draw_segment(img, s[0], s[0], radius)
        for p0, p1 in zip(s, s[1:]):
            draw_segment(img, p0, p1, radius)
    return img


# --------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------
@dataclass
class Preprocessed:
    img28: np.ndarray        # uint8 [28, 28], what MNIST would look like
    x_int: np.ndarray        # int8 [784] = pixel >> 1, what the hardware sees
    bbox: tuple[int, int, int, int]   # (top, left, bottom, right) in the drawing
    shift: tuple[int, int]   # (dy, dx) centre-of-mass shift applied


def shift_image(a: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Integer translation with zero fill."""
    out = np.zeros_like(a)
    h, w = a.shape
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    out[yd, xd] = a[ys, xs]
    return out


def center_of_mass(a: np.ndarray) -> tuple[float, float]:
    a = a.astype(np.float64)
    m = a.sum()
    ys, xs = np.arange(a.shape[0]), np.arange(a.shape[1])
    return float((a.sum(1) * ys).sum() / m), float((a.sum(0) * xs).sum() / m)


def preprocess(drawing: Image.Image | np.ndarray,
               blur_sigma: float = C.PRE_BLUR_SIGMA) -> Preprocessed | None:
    """Drawing (any size, white on black) -> MNIST-style 28x28 and int8 inputs.

    1. empty -> None  2. crop to the nonzero bounding box  3. resize so the longer
    side is 20 px (LANCZOS, aspect kept)  4. paste centred in 28x28
    5. integer shift so the centre of mass is at (14, 14)  6. optional blur
    7. x_int = pixel >> 1
    """
    a = np.asarray(drawing.convert("L") if isinstance(drawing, Image.Image) else drawing,
                   dtype=np.uint8)
    rows, cols = np.nonzero(a.any(axis=1))[0], np.nonzero(a.any(axis=0))[0]
    if rows.size == 0:
        return None
    top, bottom, left, right = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    crop = a[top:bottom, left:right]
    h, w = crop.shape
    scale = C.PRE_BOX / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    small = np.asarray(Image.fromarray(crop).resize((nw, nh), Image.LANCZOS), dtype=np.uint8)

    img = np.zeros((MNIST_SIDE, MNIST_SIDE), np.uint8)
    oy, ox = (MNIST_SIDE - nh) // 2, (MNIST_SIDE - nw) // 2
    img[oy:oy + nh, ox:ox + nw] = small
    if not img.any():
        return None
    cy, cx = center_of_mass(img)
    dy, dx = int(np.rint(C.PRE_COM_TARGET - cy)), int(np.rint(C.PRE_COM_TARGET - cx))
    img = shift_image(img, dy, dx)
    if blur_sigma > 0:
        img = np.asarray(Image.fromarray(img).filter(ImageFilter.GaussianBlur(blur_sigma)),
                         dtype=np.uint8)
    x_int = (img >> C.PIXEL_SHIFT).astype(np.int8).reshape(C.N_IN)
    return Preprocessed(img, x_int, (int(top), int(left), int(bottom), int(right)), (dy, dx))


def mnist_to_drawing(pixels28: np.ndarray, threshold: int = C.PRE_THRESHOLD) -> np.ndarray:
    """Acceptance test 12 helper: upscale a 28x28 digit to the canvas size and binarize."""
    up = Image.fromarray(np.asarray(pixels28, np.uint8)).resize(
        (C.CANVAS_SIZE, C.CANVAS_SIZE), Image.BILINEAR)
    return np.where(np.asarray(up) >= threshold, 255, 0).astype(np.uint8)


# --------------------------------------------------------------------------
# Samples
# --------------------------------------------------------------------------
def save_sample(drawing: Image.Image | np.ndarray, label: int,
                directory: Path = C.SAMPLES_DIR) -> Path:
    """Save as <label>_<n>.npz with the next free n."""
    if not 0 <= int(label) <= 9:
        raise ValueError(f"label {label} is not a digit")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    canvas = np.asarray(drawing.convert("L") if isinstance(drawing, Image.Image) else drawing,
                        dtype=np.uint8)
    n = 0
    while (directory / f"{label}_{n}.npz").exists():
        n += 1
    path = directory / f"{label}_{n}.npz"
    pre = preprocess(canvas)
    np.savez_compressed(
        path, canvas=canvas, label=np.int64(label), spec_version=C.SPEC_VERSION,
        blur_sigma=np.float64(C.PRE_BLUR_SIGMA), saved_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        x_int=pre.x_int if pre else np.zeros(C.N_IN, np.int8),
        img28=pre.img28 if pre else np.zeros((MNIST_SIDE, MNIST_SIDE), np.uint8))
    return path


def load_samples(directory: Path = C.SAMPLES_DIR) -> list[dict]:
    out = []
    for p in sorted(Path(directory).glob("[0-9]_*.npz")):
        z = np.load(p)
        out.append({"path": p, **{k: z[k] for k in z.files}})
    return out


# --------------------------------------------------------------------------
# Tk UI (looks live in draw/ui.py; this class holds behaviour only)
# --------------------------------------------------------------------------
PREVIEW_HINT = "Switch to Board to compare with the FPGA."


def preview_image(img28: np.ndarray) -> Image.Image:
    return Image.fromarray(img28).resize((C.PREVIEW_SIZE, C.PREVIEW_SIZE),
                                         Image.NEAREST).convert("RGB")


def count_samples(directory: Path = C.SAMPLES_DIR) -> int:
    return len(list(Path(directory).glob("[0-9]_*.npz")))


class DrawApp:
    """The demo window. Model and board work is in plain functions above and in
    draw.protocol; drawing of the window is ui.paint(scene, state)."""

    def __init__(self, root, q, port: str = C.DEFAULT_PORT, baud: int = C.DEFAULT_BAUD,
                 board: bool = False, link_factory=None, zoom: float = 1.0) -> None:
        import tkinter as tk

        from . import protocol, ui

        self.tk, self.root, self.q, self.ui = tk, root, q, ui
        self.link_factory = link_factory or protocol.BoardLink
        self.link = None
        self.drawing = new_drawing()      # 280 x 280: what gets preprocessed and saved
        self.strokes: list[list[tuple[float, float]]] = []   # in drawing pixels
        self.zoom0 = ui.set_zoom(zoom)    # Ctrl 0 comes back here
        self.last_pt: tuple[int, int] | None = None
        self.pending_after = None
        self.results: "queue.Queue" = queue.Queue()
        self.busy = False
        self.dirty = False
        self.last_x: np.ndarray | None = None
        self.st = ui.UiState(mode="board" if board else "offline", n_samples=count_samples())

        root.title("TPU digit demo")
        root.configure(bg=C.UI_PLANE)
        root.resizable(False, False)
        self.main = tk.Canvas(root, bg=C.UI_PLANE, highlightthickness=0, bd=0)
        self.main.pack()
        self.scene = ui.TkScene(self.main)

        # Drawing surface: the strokes of self.drawing, redrawn at the zoom (at
        # zoom 1 it is exactly the image that gets preprocessed). A Pillow
        # image, so it is antialiased on X11 too. _layout() sizes it.
        self.canvas = tk.Canvas(self.main, bg="black", highlightthickness=0, bd=0,
                                cursor="pencil")
        self._canvas_win = self.main.create_window(0, 0, anchor="nw", window=self.canvas)
        self._ink_item = self.canvas.create_image(0, 0, anchor="nw")
        self._hint = self.canvas.create_text(0, 0, text="Draw a digit here", fill=C.UI_MUTED)

        self.port_var = tk.StringVar(value=port)
        self.baud_var = tk.StringVar(value=str(baud))
        self._entries = [self._entry(self.port_var, ui.ENTRY_PORT),
                         self._entry(self.baud_var, ui.ENTRY_BAUD)]

        self.canvas.bind("<ButtonPress-1>", self._press)
        self.canvas.bind("<B1-Motion>", self._move)
        self.canvas.bind("<ButtonRelease-1>", self._release)
        self.main.bind("<Motion>", self._hover)
        self.main.bind("<Leave>", self._hover)
        self.main.bind("<ButtonPress-1>", self._main_press)
        self.main.bind("<ButtonRelease-1>", self._main_release)
        for seq, steps in (("<Control-plus>", 1), ("<Control-equal>", 1), ("<Control-KP_Add>", 1),
                           ("<Control-Button-4>", 1), ("<Control-minus>", -1),
                           ("<Control-KP_Subtract>", -1), ("<Control-Button-5>", -1)):
            root.bind(seq, lambda _e, n=steps: self._zoom_by(n))
        root.bind("<Control-MouseWheel>", lambda e: self._zoom_by(1 if e.delta > 0 else -1))
        root.bind("<Control-0>", lambda _e: (self.set_zoom(self.zoom0), "break")[1])
        root.bind("<Key>", self._key)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self._layout()
        self.repaint()
        root.after(50, self._poll)

    def _entry(self, var, rect) -> tuple:
        tk = self.tk
        frame = tk.Frame(self.main, bg=C.UI_RAISED, highlightthickness=1,
                         highlightbackground=C.UI_AXIS)
        e = tk.Entry(frame, textvariable=var, bg=C.UI_RAISED, fg=C.UI_TEXT,
                     insertbackground=C.UI_TEXT, relief="flat", bd=0, highlightthickness=0,
                     selectbackground=C.UI_AXIS, selectforeground=C.UI_TEXT)
        e.pack(fill="both", expand=True)
        e.bind("<FocusIn>", lambda _e: frame.configure(highlightbackground=C.UI_TEXT_2))
        e.bind("<FocusOut>", lambda _e: frame.configure(highlightbackground=C.UI_AXIS))
        for seq in ("<Return>", "<Escape>"):
            e.bind(seq, lambda _e: (self.main.focus_set(), "break")[1])
        item = self.main.create_window(0, 0, anchor="nw", window=frame)
        return e, item, rect

    def _layout(self) -> None:
        """Size and place the Tk widgets for the current zoom; ui.paint does the rest."""
        from PIL import ImageTk

        ui, z, root = self.ui, self.ui.z, self.root
        self.main.configure(width=z(ui.W), height=z(ui.H))
        side = z(C.CANVAS_SIZE)
        self.canvas.configure(width=side, height=side)
        self.main.coords(self._canvas_win, z(ui.CANVAS_XY[0]), z(ui.CANVAS_XY[1]))
        self.canvas.coords(self._hint, side // 2, side // 2)
        self.canvas.itemconfigure(self._hint, font=self.scene.font(z(14)))
        self._ink = ImageTk.PhotoImage("L", (side, side))
        self.canvas.itemconfigure(self._ink_item, image=self._ink)
        self._redraw_view()
        for entry, item, (x, y, w, h) in self._entries:
            self.main.coords(item, z(x), z(y))
            self.main.itemconfigure(item, width=z(w), height=z(h))
            entry.configure(font=self.scene.font(z(12), mono=True))
            entry.pack_configure(padx=z(8))
        root.update_idletasks()   # centre the fixed-size window on the screen
        root.geometry(f"+{max(0, (root.winfo_screenwidth() - z(ui.W)) // 2)}"
                      f"+{max(0, (root.winfo_screenheight() - z(ui.H)) // 3)}")

    def set_zoom(self, zoom: float) -> None:
        before = self.ui.ZOOM
        if self.ui.set_zoom(zoom) == before:
            return
        self._layout()
        self._status(f"Zoom {round(self.ui.ZOOM * 100)} % (Ctrl +, Ctrl -, Ctrl 0 resets)")
        self.repaint()

    def _zoom_by(self, steps: int) -> str:
        self.set_zoom(self.ui.ZOOM + steps * self.ui.ZOOM_STEP)
        return "break"

    def repaint(self) -> None:
        self.ui.paint(self.scene, self.st)

    def _status(self, text: str, kind: str = "info") -> None:
        self.st.status, self.st.status_kind = text, kind

    # ---- drawing -------------------------------------------------------
    def _show_ink(self) -> None:
        self._ink.paste(self.view.filter(ImageFilter.GaussianBlur(0.7 * self.ui.ZOOM)))

    def _redraw_view(self) -> None:
        """The on-screen copy of the strokes at the current zoom."""
        zm, side = self.ui.ZOOM, self.ui.z(C.CANVAS_SIZE)
        self.view = Image.new("L", (side, side), 0)
        draw_strokes([[(x * zm, y * zm) for x, y in s] for s in self.strokes],
                     C.BRUSH_RADIUS * zm, self.view)
        self._show_ink()

    def _ink_segment(self, p0: tuple[float, float], p1: tuple[float, float]) -> None:
        """One brush segment in drawing pixels: on the model image and on screen."""
        zm = self.ui.ZOOM
        draw_segment(self.drawing, p0, p1)
        draw_segment(self.view, (p0[0] * zm, p0[1] * zm), (p1[0] * zm, p1[1] * zm),
                     C.BRUSH_RADIUS * zm)
        self._show_ink()

    def _canvas_pt(self, e) -> tuple[float, float]:
        return e.x / self.ui.ZOOM, e.y / self.ui.ZOOM

    def _press(self, e) -> None:
        self.main.focus_set()
        if self.pending_after:
            self.root.after_cancel(self.pending_after)
            self.pending_after = None
        self.canvas.itemconfigure(self._hint, state="hidden")
        self.last_pt = self._canvas_pt(e)
        self.strokes.append([self.last_pt])
        self._ink_segment(self.last_pt, self.last_pt)

    def _move(self, e) -> None:
        if self.last_pt is not None:
            p = self._canvas_pt(e)
            self._ink_segment(self.last_pt, p)
            self.strokes[-1].append(p)
            self.last_pt = p

    def _release(self, _e) -> None:
        self.last_pt = None
        self.pending_after = self.root.after(C.DEBOUNCE_MS, self.predict)

    def clear(self) -> None:
        if self.pending_after:
            self.root.after_cancel(self.pending_after)
            self.pending_after = None
        self.drawing = new_drawing()
        self.strokes = []
        self._redraw_view()
        self.canvas.itemconfigure(self._hint, state="normal")
        self.last_x = None
        st = self.st
        st.golden = st.golden_digit = st.board = st.board_char = st.preview = None
        st.ink_box = st.com_shift = st.detail = ""
        st.verdict, st.hover_row = "idle", None
        self._status("Cleared. Draw a digit in the black square.")
        self.repaint()

    # ---- prediction ----------------------------------------------------
    def predict(self) -> None:
        from MNIST import golden

        self.pending_after = None
        st = self.st
        pre = preprocess(self.drawing)
        if pre is None:
            self._status("The canvas is empty: draw a digit first.")
            self.repaint()
            return
        top, left, bottom, right = pre.bbox
        st.preview = preview_image(pre.img28)
        st.ink_box = f"{right - left} x {bottom - top} px"
        st.com_shift = f"{pre.shift[1]:+d}, {pre.shift[0]:+d}"
        self.last_x = pre.x_int
        logits = golden.mlp(pre.x_int[None], self.q)[3][0]
        st.golden = tuple(int(v) for v in logits)
        st.golden_digit = int(golden.predict(logits[None])[0])
        st.board = None
        if st.mode == "board":
            st.board_char, st.verdict, st.detail = "-", "waiting", ""
            self._board_request()
        else:
            st.board_char, st.verdict, st.detail = None, "offline", PREVIEW_HINT
            self._status(f"Golden model says {st.golden_digit}.")
        self.repaint()

    def _board_failed(self, detail: str, status: str) -> None:
        st = self.st
        st.board, st.board_char, st.verdict, st.detail = None, "E", "error", detail
        self._status(status, "error")

    def _board_request(self) -> None:
        if self.busy:
            self.dirty = True  # resend the newest drawing when the current reply lands
            return
        port = self.port_var.get().strip()
        try:
            baud = int(self.baud_var.get())
        except ValueError:
            self._board_failed("Baud rate must be a whole number.", "Fix the baud rate.")
            return
        if self.link is None or (self.link.port, self.link.baud) != (port, baud):
            self._close_link()
            self.link = self.link_factory(port, baud)
        self.busy, self.dirty = True, False
        x, link = self.last_x.copy(), self.link
        self.st.detail = f"Sent {C.N_IN} bytes to {port} at {baud} baud"
        self._status(f"Waiting for the board on {port} ...", "busy")

        def work() -> None:
            t0 = time.monotonic()
            try:
                r = link.classify(x)
                self.results.put(("ok", x, r, time.monotonic() - t0))
            except Exception as e:  # noqa: BLE001 - reported in the UI
                self.results.put(("err", x, e, time.monotonic() - t0))

        threading.Thread(target=work, daemon=True).start()

    def _poll(self) -> None:
        changed = False
        try:
            while True:
                kind, x, payload, dt = self.results.get_nowait()
                self.busy, changed = False, True
                current = self.last_x is not None and np.array_equal(x, self.last_x)
                if self.st.mode != "board":
                    pass  # answer arrived after switching to Offline: ignore it
                elif kind == "err":
                    self._board_failed(f"{type(payload).__name__}: {payload}",
                                       "Check the port, the baud rate and the firmware.")
                    self._close_link()
                elif current:
                    self._show_board(payload, dt)
                if self.dirty and self.st.mode == "board" and self.last_x is not None:
                    self._board_request()
        except queue.Empty:
            pass
        if changed:
            self.repaint()
        self.root.after(50, self._poll)

    def _show_board(self, r, dt: float) -> None:
        from MNIST import golden

        st = self.st
        st.board = tuple(int(v) for v in r.logits)
        st.board_char = str(r.digit) if 0 <= r.digit <= 9 else "E"
        exact = st.board == st.golden
        st.verdict = "exact" if exact else "differ"
        st.detail = f"{r.cycles:,} cycles, {dt * 1e3:.0f} ms round trip"
        if int(golden.predict(np.array([r.logits]))[0]) != r.digit:
            st.detail += "; digit is not the argmax of its logits"
        if exact:
            self._status(f"Board answered {r.digit} on {self.port_var.get().strip()}.", "good")
        else:
            self._status(f"Board answered {r.digit}, but its logits differ from golden.",
                         "error")

    # ---- window chrome ---------------------------------------------------
    def set_mode(self, mode: str) -> None:
        if mode == self.st.mode:
            return
        self.st.mode = mode
        if mode == "offline":
            self._close_link()
        if self.last_x is not None:
            self.predict()
        else:
            self._status("Board mode: draw a digit to send it." if mode == "board"
                         else "Offline mode: golden model only.")
            self.repaint()

    def _action(self, name: str) -> None:
        {"clear": self.clear, "predict": self.predict,
         "mode_offline": lambda: self.set_mode("offline"),
         "mode_board": lambda: self.set_mode("board")}[name]()

    def _hover(self, e) -> None:
        inside = str(e.type) != "Leave" and e.type != self.tk.EventType.Leave
        h = self.ui.hit(e.x, e.y) if inside else None
        row = self.ui.chart_row(e.x, e.y) if inside and self.st.golden is not None else None
        if (h, row) != (self.st.hover, self.st.hover_row):
            self.st.hover, self.st.hover_row = h, row
            self.main.configure(cursor="hand2" if h else "")
            self.repaint()

    def _main_press(self, e) -> None:
        self.main.focus_set()
        self.st.pressed = self.ui.hit(e.x, e.y)
        if self.st.pressed:
            self.repaint()

    def _main_release(self, e) -> None:
        pressed, self.st.pressed = self.st.pressed, None
        if pressed and pressed == self.ui.hit(e.x, e.y):
            self._action(pressed)
        self.repaint()

    def _key(self, e) -> None:
        if isinstance(e.widget, self.tk.Entry) or getattr(e, "state", 0) & 0x4:
            return                       # typing in an entry, or a Ctrl shortcut
        if e.char and e.char in "0123456789":
            if preprocess(self.drawing) is None:
                self._status("Nothing to save: the canvas is empty.")
            else:
                path = save_sample(self.drawing, int(e.char))
                try:
                    shown = path.relative_to(C.REPO_ROOT)
                except ValueError:
                    shown = path
                self.st.n_samples = count_samples(path.parent)
                self._status(f"Saved {shown}", "good")
            self.repaint()
        elif e.keysym == "Escape":
            self.clear()
        elif e.keysym == "Return":
            self.predict()

    def _close_link(self) -> None:
        if self.link is not None:
            try:
                self.link.close()
            except Exception:  # noqa: BLE001
                pass
            self.link = None

    def close(self) -> None:
        self._close_link()
        self.root.destroy()


# --------------------------------------------------------------------------
# Offscreen picture of the window (docs, and layout checks without a display)
# --------------------------------------------------------------------------
SAMPLE_STROKE = [(85, 62), (120, 48), (165, 50), (192, 78), (180, 112), (135, 132),
                 (178, 150), (198, 185), (175, 222), (130, 235), (85, 220)]


def demo_screenshot(q, board: bool = True) -> Image.Image:
    """The window as it looks after drawing a 3 (board answer simulated from golden)."""
    from MNIST import golden

    from . import ui

    img = draw_strokes([SAMPLE_STROKE])
    pre = preprocess(img)
    logits = tuple(int(v) for v in golden.mlp(pre.x_int[None], q)[3][0])
    digit = int(golden.predict(np.array([logits]))[0])
    top, left, bottom, right = pre.bbox
    st = ui.UiState(golden=logits, golden_digit=digit, preview=preview_image(pre.img28),
                    ink_box=f"{right - left} x {bottom - top} px",
                    com_shift=f"{pre.shift[1]:+d}, {pre.shift[0]:+d}",
                    n_samples=count_samples())
    if board:
        st.mode, st.board, st.board_char, st.verdict = "board", logits, str(digit), "exact"
        st.detail = "7,516 cycles, 74 ms round trip"
        st.status, st.status_kind = f"Board answered {digit} on {C.DEFAULT_PORT}.", "good"
    else:
        st.verdict, st.detail = "offline", PREVIEW_HINT
        st.status = f"Golden model says {digit}."
    return ui.screenshot(st, img.filter(ImageFilter.GaussianBlur(0.7)))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--board", action="store_true", help="start in Board mode")
    ap.add_argument("--port", default=C.DEFAULT_PORT)
    ap.add_argument("--baud", type=int, default=C.DEFAULT_BAUD)
    ap.add_argument("--zoom", type=float, metavar="X",
                    help="window scale, 0.75-4 (default: fit the screen; Ctrl +/- change it)")
    ap.add_argument("--screenshot", type=Path, metavar="PNG",
                    help="write an offscreen picture of the window and exit (no display needed)")
    a = ap.parse_args(argv)

    from MNIST import golden

    from . import ui

    if not C.model_file(C.QMODEL_PATH).exists():
        raise SystemExit(f"{C.QMODEL_PATH} not found: run `python -m MNIST.build_all` first")
    q = golden.QModel.load()
    if a.screenshot:
        ui.set_zoom(a.zoom or 1.0)
        demo_screenshot(q, board=True).save(a.screenshot)
        print(f"wrote {a.screenshot}")
        return
    try:
        import tkinter as tk
    except ImportError as e:
        raise SystemExit("tkinter is missing: install the tk package for this Python "
                         "(openSUSE: sudo zypper install python311-tk)") from e
    root = tk.Tk()
    zoom = a.zoom or ui.fit_zoom(root.winfo_screenwidth(), root.winfo_screenheight())
    DrawApp(root, q, a.port, a.baud, a.board, zoom=zoom)
    root.mainloop()


if __name__ == "__main__":
    main()
