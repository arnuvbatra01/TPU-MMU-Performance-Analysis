"""Look of the demo window: layout, Pillow-rendered shapes and two scene backends.

The window is a function of a small UiState: paint(scene, state) places
antialiased images (cards, buttons, seven-segment digit, logit bars) and text.
Two backends take the same calls:
  TkScene   canvas image + text items (native fonts, crisp text) for the app
  PilScene  one offscreen image, for `--screenshot` and for checking layout
            on machines where the window cannot be captured
Shapes are drawn by Pillow at 3x and downsampled, because Tk canvas shapes are
not antialiased on X11. No tkinter import at module level.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from MNIST import config as C

# ---- layout (pixels) ------------------------------------------------------
W, H = 932, 560
SS = 3                                   # supersampling factor for shapes
CARD_A = (24, 80, 320, 388)              # x, y, w, h : drawing
CARD_B = (360, 80, 180, 388)             # model input + keys
CARD_C = (556, 80, 352, 388)             # results
FOOT = (24, 484, 884, 52)
CANVAS_XY = (44, 116)
PREVIEW_XY = (380, 116)
BTN_CLEAR = (44, 412, 96, 36)
BTN_PREDICT = (148, 412, 176, 36)
SEG = (724, 22, 184, 34)                 # Offline | Board segmented control
SEG_OFFLINE = (SEG[0], SEG[1], SEG[2] // 2, SEG[3])
SEG_BOARD = (SEG[0] + SEG[2] // 2, SEG[1], SEG[2] // 2, SEG[3])
TILE_G = (576, 100, 148, 104)            # golden digit
TILE_B = (740, 100, 148, 104)            # board seven-segment
INFO_Y = (217, 236)
CHART = (576, 280, 312, 160)             # 10 rows x 16 px
ROW_H = 16
BAR_X0, BAR_X1 = 26, 270                 # bar zone inside the chart
BAR_ZERO = (BAR_X0 + BAR_X1) // 2
LEGEND_Y = 448
ENTRY_PORT = (82, 496, 178, 28)
ENTRY_BAUD = (312, 496, 88, 28)
STATUS_X = 426
SEVENSEG = (40, 68, 7)                   # digit w, h, segment thickness
HITS = {"clear": BTN_CLEAR, "predict": BTN_PREDICT,
        "mode_offline": SEG_OFFLINE, "mode_board": SEG_BOARD}

SEGMENTS = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc",
            "5": "afgcd", "6": "afgedc", "7": "abc", "8": "abcdefg", "9": "abcdfg",
            "E": "adefg", "-": "g"}


@dataclass
class UiState:
    mode: str = "offline"                 # "offline" | "board"
    golden: tuple[int, ...] | None = None  # 10 int8 logits
    golden_digit: int | None = None
    board: tuple[int, ...] | None = None
    board_char: str | None = None         # seven-segment content: digit, "-", "E", None = dark
    verdict: str = "idle"                 # idle | offline | waiting | exact | differ | error
    detail: str = ""
    preview: Image.Image | None = None    # 140x140 view of the 28x28 input
    ink_box: str = ""
    com_shift: str = ""
    status: str = "Draw a digit in the black square."
    status_kind: str = "info"             # info | good | busy | error
    n_samples: int = 0
    hover: str | None = None
    pressed: str | None = None
    hover_row: int | None = None


def hit(x: float, y: float) -> str | None:
    for name, (rx, ry, rw, rh) in HITS.items():
        if rx <= x < rx + rw and ry <= y < ry + rh:
            return name
    return None


def chart_row(x: float, y: float) -> int | None:
    cx, cy, cw, ch = CHART
    if cx <= x < cx + cw and cy <= y < cy + ch:
        return int((y - cy) // ROW_H)
    return None


# ---- Pillow shape renderers (cached; all return RGBA) ----------------------
def _aa(w: int, h: int, draw_fn) -> Image.Image:
    big = Image.new("RGBA", (w * SS, h * SS), (0, 0, 0, 0))
    draw_fn(ImageDraw.Draw(big), SS)
    return big.resize((w, h), Image.LANCZOS)


def _rr(d: ImageDraw.ImageDraw, s: int, box, r: float, fill=None, outline=None, width: int = 1):
    x, y, w, h = box
    d.rounded_rectangle([x * s, y * s, (x + w) * s - 1, (y + h) * s - 1], radius=r * s,
                        fill=fill, outline=outline, width=width * s if outline else 0)


@lru_cache(maxsize=None)
def chrome() -> Image.Image:
    """Static background: page plane, cards, tiles, frames."""
    def draw(d, s):
        d.rectangle([0, 0, W * s, H * s], fill=C.UI_PLANE)
        for card in (CARD_A, CARD_B, CARD_C, FOOT):
            _rr(d, s, card, 14, fill=C.UI_SURFACE, outline=C.UI_HAIRLINE)
        for tile in (TILE_G, TILE_B):
            _rr(d, s, tile, 10, fill=C.UI_RAISED)
        for (x, y), size in ((CANVAS_XY, C.CANVAS_SIZE), (PREVIEW_XY, C.PREVIEW_SIZE)):
            _rr(d, s, (x - 3, y - 3, size + 6, size + 6), 6, fill="#000000", outline=C.UI_AXIS)
        bx, by, bw, _ = CARD_B
        d.line([(bx + 20) * s, (by + 232) * s, (bx + bw - 20) * s, (by + 232) * s],
               fill=C.UI_HAIRLINE, width=s)
    return _aa(W, H, draw).convert("RGB")


@lru_cache(maxsize=None)
def button(w: int, h: int, primary: bool, state: str) -> Image.Image:
    if primary:
        fill = {"idle": C.UI_TEXT, "hover": "#ffffff", "pressed": "#cfcec8"}[state]
        return _aa(w, h, lambda d, s: _rr(d, s, (0, 0, w, h), 9, fill=fill))
    fill = {"idle": C.UI_RAISED, "hover": "#2e2e2c", "pressed": C.UI_SURFACE}[state]
    return _aa(w, h, lambda d, s: _rr(d, s, (0, 0, w, h), 9, fill=fill, outline=C.UI_AXIS))


@lru_cache(maxsize=None)
def segmented(w: int, h: int, right: bool) -> Image.Image:
    def draw(d, s):
        _rr(d, s, (0, 0, w, h), 10, fill=C.UI_RAISED, outline=C.UI_HAIRLINE)
        _rr(d, s, (w // 2 + 1 if right else 3, 3, w // 2 - 4, h - 6), 8, fill=C.UI_AXIS)
    return _aa(w, h, draw)


@lru_cache(maxsize=None)
def entry_box(w: int, h: int) -> Image.Image:
    return _aa(w, h, lambda d, s: _rr(d, s, (0, 0, w, h), 7, fill=C.UI_RAISED,
                                      outline=C.UI_AXIS))


@lru_cache(maxsize=None)
def keycap(w: int, h: int = 22) -> Image.Image:
    def draw(d, s):
        _rr(d, s, (0, 1, w, h - 1), 6, fill=C.UI_AXIS)            # lower lip
        _rr(d, s, (0, 0, w, h - 2), 6, fill=C.UI_RAISED, outline=C.UI_AXIS)
    return _aa(w, h, draw)


@lru_cache(maxsize=None)
def swatch(color: str, size: int = 10) -> Image.Image:
    return _aa(size, size, lambda d, s: _rr(d, s, (0, 0, size, size), 3, fill=color))


@lru_cache(maxsize=None)
def icon(kind: str, size: int = 14) -> Image.Image:
    """Status icons: shape + colour, always shown next to a text label."""
    def draw(d, s):
        n = size * s
        if kind == "dot":
            q = n // 4
            d.ellipse([q, q, n - q - 1, n - q - 1], fill=C.UI_MUTED)
            return
        fill = {"check": C.UI_GOOD, "cross": C.UI_CRITICAL, "wait": C.UI_WARNING}[kind]
        d.ellipse([0, 0, n - 1, n - 1], fill=fill)
        ink, lw = ("#0b0b0b" if kind == "wait" else "#ffffff"), max(1, round(1.7 * s))
        if kind == "check":
            d.line([0.27 * n, 0.52 * n, 0.44 * n, 0.69 * n, 0.74 * n, 0.33 * n],
                   fill=ink, width=lw, joint="curve")
        elif kind == "cross":
            for a, b in ((0.31, 0.69), (0.69, 0.31)):
                d.line([0.31 * n, a * n, 0.69 * n, b * n], fill=ink, width=lw)
        else:
            for cx in (0.28, 0.5, 0.72):
                r = 0.07 * n
                d.ellipse([cx * n - r, 0.5 * n - r, cx * n + r, 0.5 * n + r], fill=ink)
    return _aa(size, size, draw)


def _segment_polys(w: float, h: float, t: float, gap: float = 1.0) -> dict:
    """Hexagonal segments a-g of a seven-segment digit in a w x h box."""
    def horiz(cy):
        cx, L = w / 2, (w - t) / 2 - gap
        return [(cx - L, cy), (cx - L + t / 2, cy - t / 2), (cx + L - t / 2, cy - t / 2),
                (cx + L, cy), (cx + L - t / 2, cy + t / 2), (cx - L + t / 2, cy + t / 2)]

    def vert(cx, y0, y1):
        cy, L = (y0 + y1) / 2, (y1 - y0) / 2 - gap
        return [(cx, cy - L), (cx + t / 2, cy - L + t / 2), (cx + t / 2, cy + L - t / 2),
                (cx, cy + L), (cx - t / 2, cy + L - t / 2), (cx - t / 2, cy - L + t / 2)]

    top, mid, bot = t / 2, h / 2, h - t / 2
    return {"a": horiz(top), "g": horiz(mid), "d": horiz(bot),
            "f": vert(t / 2, top, mid), "b": vert(w - t / 2, top, mid),
            "e": vert(t / 2, mid, bot), "c": vert(w - t / 2, mid, bot)}


@lru_cache(maxsize=None)
def sevenseg(char: str | None, pad: int = 10) -> Image.Image:
    """Seven-segment digit in the board colour, with a soft glow on lit segments."""
    w, h, t = SEVENSEG
    lit = SEGMENTS.get(char or "", "")
    polys = _segment_polys(w, h, t)

    def layer(names, color):
        def draw(d, s):
            for n in names:
                d.polygon([((x + pad) * s, (y + pad) * s) for x, y in polys[n]], fill=color)
        return _aa(w + 2 * pad, h + 2 * pad, draw)

    out = layer([n for n in polys if n not in lit], "#33261f")     # unlit: dim board hue
    if lit:
        on = layer(lit, "#ff7a3d")
        glow = on.filter(ImageFilter.GaussianBlur(5))
        glow.putalpha(glow.getchannel("A").point(lambda a: a * 0.55))
        out = Image.alpha_composite(Image.alpha_composite(out, glow), on)
    return out


@lru_cache(maxsize=256)
def chart(golden: tuple | None, board: tuple | None, pred: int | None,
          hover: int | None) -> Image.Image:
    """Logit bars for classes 0-9 around a zero axis; golden above board per row."""
    _, _, cw, ch = CHART
    scale = (BAR_X1 - BAR_ZERO) / 128.0

    def bar(d, s, y0, y1, v, color):
        x1 = BAR_ZERO + v * scale
        lo, hi = sorted((BAR_ZERO, x1))
        r = min((y1 - y0) / 2, 4, hi - lo)
        box = [lo * s, y0 * s, hi * s, y1 * s]
        if hi - lo < 1:
            return
        d.rounded_rectangle(box, radius=r * s, fill=color)
        # square off the end that sits on the zero baseline
        if v >= 0:
            d.rectangle([lo * s, y0 * s, min(hi, lo + r) * s, y1 * s], fill=color)
        else:
            d.rectangle([max(lo, hi - r) * s, y0 * s, hi * s, y1 * s], fill=color)

    def draw(d, s):
        for row, fill in ((pred, C.UI_RAISED), (hover, C.UI_HAIRLINE)):
            if row is not None:
                _rr(d, s, (0, row * ROW_H, cw, ROW_H), 5, fill=fill)
        d.line([BAR_ZERO * s, 0, BAR_ZERO * s, ch * s], fill=C.UI_AXIS, width=s)
        for c in range(C.N_CLASSES):
            cy = c * ROW_H + ROW_H / 2
            if golden is not None and board is not None:
                bar(d, s, cy - 6, cy - 1, golden[c], C.UI_GOLDEN)
                bar(d, s, cy + 1, cy + 6, board[c], C.UI_BOARD)
            elif golden is not None:
                bar(d, s, cy - 4, cy + 4, golden[c], C.UI_GOLDEN)
    return _aa(cw, ch, draw)


# ---- scene backends --------------------------------------------------------
class PilScene:
    """Offscreen backend: paints everything into one RGB image."""
    _ANCHOR = {"nw": "la", "n": "ma", "ne": "ra", "w": "lm", "center": "mm", "e": "rm"}

    def __init__(self) -> None:
        self.img = Image.new("RGB", (W, H), C.UI_PLANE)
        self.draw = ImageDraw.Draw(self.img)

    def image(self, key: str, x: int, y: int, img: Image.Image | None) -> None:
        if img is not None:
            self.img.paste(img, (x, y), img if img.mode == "RGBA" else None)

    def text(self, key: str, x: int, y: int, s: str, size: int = 13, color: str = C.UI_TEXT,
             anchor: str = "nw", bold: bool = False, mono: bool = False) -> None:
        font = ImageFont.load_default(size)
        self.draw.text((x, y), s, font=font, fill=color, anchor=self._ANCHOR[anchor],
                       stroke_width=1 if bold and size >= 18 else 0, stroke_fill=color)


class TkScene:
    """Tk backend: one canvas item per key, created once and updated in place."""

    def __init__(self, canvas, family: str | None = None, mono: str | None = None) -> None:
        import tkinter.font as tkfont

        self.canvas = canvas
        self._tkfont = tkfont
        self._family = family or tkfont.nametofont("TkDefaultFont").actual("family")
        self._mono = mono or tkfont.nametofont("TkFixedFont").actual("family")
        self._fonts: dict = {}
        self._items: dict[str, int] = {}
        self._imgs: dict[str, tuple] = {}

    def font(self, size: int, bold: bool = False, mono: bool = False):
        k = (size, bold, mono)
        if k not in self._fonts:
            self._fonts[k] = self._tkfont.Font(
                family=self._mono if mono else self._family, size=-size,
                weight="bold" if bold else "normal")
        return self._fonts[k]

    def image(self, key: str, x: int, y: int, img: Image.Image | None) -> None:
        from PIL import ImageTk

        item = self._items.get(key)
        if img is None:
            if item:
                self.canvas.itemconfigure(item, state="hidden")
            return
        if item:
            self.canvas.coords(item, x, y)
        if key in self._imgs and self._imgs[key][0] is img:
            self.canvas.itemconfigure(item, state="normal")
            return
        photo = ImageTk.PhotoImage(img)
        if item:
            self.canvas.itemconfigure(item, image=photo, state="normal")
        else:
            self._items[key] = self.canvas.create_image(x, y, anchor="nw", image=photo)
        self._imgs[key] = (img, photo)   # keep both alive

    def text(self, key: str, x: int, y: int, s: str, size: int = 13, color: str = C.UI_TEXT,
             anchor: str = "nw", bold: bool = False, mono: bool = False) -> None:
        item = self._items.get(key)
        font = self.font(size, bold, mono)
        if item:
            self.canvas.coords(item, x, y)
            self.canvas.itemconfigure(item, text=s, fill=color, font=font, anchor=anchor)
        else:
            self._items[key] = self.canvas.create_text(x, y, text=s, fill=color, font=font,
                                                       anchor=anchor)


# ---- the window as a function of state --------------------------------------
VERDICTS = {  # verdict -> (icon, headline)
    "idle": ("dot", "Nothing drawn yet"),
    "offline": ("dot", "Offline: golden model only"),
    "waiting": ("wait", "Waiting for the board"),
    "exact": ("check", "Board logits bit-exact with golden"),
    "differ": ("cross", "Board logits differ from golden"),
    "error": ("cross", "No valid answer from the board"),
}
STATUS_ICON = {"info": "dot", "good": "check", "busy": "wait", "error": "cross"}


def _button(scene, key: str, rect, label: str, primary: bool, st: UiState) -> None:
    x, y, w, h = rect
    state = "pressed" if st.pressed == key else "hover" if st.hover == key else "idle"
    scene.image(f"btn_{key}", x, y, button(w, h, primary, state))
    scene.text(f"btn_{key}_t", x + w // 2, y + h // 2, label, 13,
               "#0d0d0d" if primary else C.UI_TEXT, "center", bold=True)


def _clip(s: str, n: int) -> str:
    return s if len(s) <= n else s[:n - 3].rstrip() + "..."


def paint(scene, st: UiState) -> None:
    """Paint the whole window. Cheap to call again: images are cached and
    TkScene updates items in place."""
    T, T2, M = C.UI_TEXT, C.UI_TEXT_2, C.UI_MUTED
    scene.image("chrome", 0, 0, chrome())

    # header
    scene.text("title", 24, 18, "Draw a digit", 22, T, bold=True)
    scene.text("subtitle", 24, 50, "784-64-10 INT8 MLP: golden model beside the FPGA accelerator",
               12, M)
    sx, sy, sw, sh = SEG
    scene.image("seg", sx, sy, segmented(sw, sh, st.mode == "board"))
    for key, rect, label, on in (("mode_offline", SEG_OFFLINE, "Offline", st.mode == "offline"),
                                 ("mode_board", SEG_BOARD, "Board", st.mode == "board")):
        col = T if on else (T2 if st.hover == key else M)
        scene.text(f"{key}_t", rect[0] + rect[2] // 2, rect[1] + rect[3] // 2, label, 13, col,
                   "center", bold=on)

    # card A: drawing
    ax, ay, _, _ = CARD_A
    scene.text("a_label", ax + 20, ay + 12, "DRAW", 11, M, bold=True)
    scene.text("a_hint", ax + 300, ay + 12, "white ink, 10 px brush", 11, M, "ne")
    _button(scene, "clear", BTN_CLEAR, "Clear", False, st)
    _button(scene, "predict", BTN_PREDICT, "Predict", True, st)

    # card B: model input and keys
    bx, by, bw, _ = CARD_B
    scene.text("b_label", bx + 20, by + 12, "MODEL INPUT", 11, M, bold=True)
    scene.image("preview", *PREVIEW_XY, st.preview)
    scene.text("b_empty", PREVIEW_XY[0] + 70, PREVIEW_XY[1] + 70,
               "" if st.preview is not None else "28 x 28", 12, M, "center")
    for i, (name, val) in enumerate((("Ink box", st.ink_box), ("Shift x, y", st.com_shift))):
        y = by + 190 + 18 * i
        scene.text(f"b_k{i}", bx + 20, y, name, 11, M)
        scene.text(f"b_v{i}", bx + bw - 20, y, val or "-", 11, T2, "ne", mono=True)
    scene.text("k_label", bx + 20, by + 246, "KEYS", 11, M, bold=True)
    for i, (cap, what) in enumerate((("0-9", "Save sample"), ("Esc", "Clear"),
                                     ("Enter", "Predict"))):
        y = by + 268 + 28 * i
        scene.image(f"cap{i}", bx + 20, y, keycap(46))
        scene.text(f"cap{i}_t", bx + 43, y + 10, cap, 11, T2, "center", mono=True)
        scene.text(f"cap{i}_w", bx + 76, y + 10, what, 11, T2, "w")
    scene.text("samples", bx + 20, by + 360,
               f"{st.n_samples} sample{'s' if st.n_samples != 1 else ''} saved", 11, M)

    # card C: digits
    gx, gy, gw, gh = TILE_G
    scene.image("g_sw", gx + 12, gy + 12, swatch(C.UI_GOLDEN))
    scene.text("g_label", gx + 28, gy + 9, "Golden model", 12, T2)
    scene.text("g_digit", gx + gw // 2, gy + 64,
               "-" if st.golden_digit is None else str(st.golden_digit), 56,
               M if st.golden_digit is None else T, "center", bold=True)
    tx, ty, tw, _ = TILE_B
    scene.image("b_sw", tx + 12, ty + 12, swatch(C.UI_BOARD))
    scene.text("t_label", tx + 28, ty + 9, "Board display", 12, T2)
    seg = sevenseg(st.board_char)
    scene.image("b_seg", tx + (tw - seg.width) // 2, ty + 18, seg)

    # verdict
    ic, head = VERDICTS[st.verdict]
    scene.image("v_icon", gx, INFO_Y[0], icon(ic))
    scene.text("v_head", gx + 22, INFO_Y[0] - 1, head, 13, T)
    scene.text("v_detail", gx + 22, INFO_Y[1], _clip(st.detail, 44), 11, M)

    # logits chart
    cx, cy, cw, _ = CHART
    scene.text("c_label", cx, cy - 20, "LOGITS (INT8)", 11, M, bold=True)
    g10 = st.golden[:C.N_CLASSES] if st.golden is not None else None
    b10 = st.board[:C.N_CLASSES] if st.board is not None else None
    scene.image("chart", cx, cy, chart(g10, b10, st.golden_digit, st.hover_row))
    for c in range(C.N_CLASSES):
        y = cy + c * ROW_H + ROW_H // 2
        top = c == st.golden_digit
        scene.text(f"c_k{c}", cx + 8, y, str(c), 12, T if top else T2, "w", bold=top, mono=True)
        scene.text(f"c_v{c}", cx + cw - 8, y, "" if g10 is None else f"{g10[c]:d}", 12,
                   T if top else T2, "e", mono=True)
    scene.image("l_g", cx, LEGEND_Y + 1, swatch(C.UI_GOLDEN))
    scene.text("l_gt", cx + 15, LEGEND_Y - 1, "Golden", 11, T2)
    scene.image("l_b", cx + 68, LEGEND_Y + 1, swatch(C.UI_BOARD) if b10 is not None else None)
    scene.text("l_bt", cx + 83, LEGEND_Y - 1, "Board" if b10 is not None else "", 11, T2)
    # hover readout, right-aligned on the legend row: class, then one swatch + value per series
    r = st.hover_row if g10 is not None else None
    right = cx + cw
    scene.text("h_b", right, LEGEND_Y - 1, "" if r is None or b10 is None else f"{b10[r]:d}",
               11, T, "ne", mono=True)
    scene.image("h_bs", right - 44, LEGEND_Y + 1,
                swatch(C.UI_BOARD) if r is not None and b10 is not None else None)
    gx1 = right - 54 if b10 is not None else right
    scene.text("h_g", gx1, LEGEND_Y - 1, "" if r is None else f"{g10[r]:d}", 11, T, "ne",
               mono=True)
    scene.image("h_gs", gx1 - 44, LEGEND_Y + 1, swatch(C.UI_GOLDEN) if r is not None else None)
    scene.text("h_c", gx1 - 52, LEGEND_Y - 1, "" if r is None else f"class {r}", 11, T2, "ne")

    # footer: connection + status
    fy = FOOT[1] + FOOT[3] // 2
    scene.text("f_port", 44, fy, "Port", 12, M, "w")
    scene.text("f_baud", 274, fy, "Baud", 12, M, "w")
    scene.image("f_icon", STATUS_X, fy - 7, icon(STATUS_ICON[st.status_kind]))
    scene.text("f_status", STATUS_X + 22, fy, _clip(st.status, 58), 12, T2, "w")


def screenshot(st: UiState, drawing: Image.Image | None = None, port: str = C.DEFAULT_PORT,
               baud: int = C.DEFAULT_BAUD) -> Image.Image:
    """Offscreen rendering of the window, including the embedded widgets."""
    scene = PilScene()
    paint(scene, st)
    if drawing is not None:
        scene.img.paste(drawing.convert("RGB"), CANVAS_XY)
    else:
        scene.text("hint", CANVAS_XY[0] + 140, CANVAS_XY[1] + 140, "Draw a digit here", 14,
                   C.UI_MUTED, "center")
    for (x, y, w, h), val in ((ENTRY_PORT, port), (ENTRY_BAUD, str(baud))):
        scene.image("e", x, y, entry_box(w, h))
        scene.text("e_t", x + 10, y + h // 2, val, 12, C.UI_TEXT, "w", mono=True)
    return scene.img
