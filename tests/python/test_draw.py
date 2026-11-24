"""Acceptance tests 12 (demo preprocessing) and 13 (serial protocol), plus the
drawing helpers, sample files and an opt-in GUI smoke test (DRAW_GUI_TEST=1).
"""
from __future__ import annotations

import math
import os
import struct

import numpy as np
import pytest
from PIL import Image

from MNIST import config as C
from MNIST import golden
from draw import draw_app, protocol
from draw.draw_app import center_of_mass, draw_strokes, preprocess, shift_image


# ---------------------------------------------------------------- test 12
def test_12_preprocessing_keeps_mnist_accuracy(q, test_set):
    px, y, x = test_set
    base = (golden.predict(golden.mlp(x, q)[3]) == y).mean()
    xp = np.stack([preprocess(draw_app.mnist_to_drawing(p)).x_int for p in px])
    acc = (golden.predict(golden.mlp(xp, q)[3]) == y).mean()
    assert acc >= base - C.TARGET_PRE_DROP, f"{acc:.4f} vs original {base:.4f}"


def test_preprocess_empty_canvas():
    assert preprocess(draw_app.new_drawing()) is None
    assert preprocess(np.zeros((280, 280), np.uint8)) is None


def test_preprocess_geometry():
    img = draw_strokes([[(60, 40), (100, 250)], [(100, 250), (220, 200)]])
    pre = preprocess(img, blur_sigma=0)
    nz_r = np.nonzero(pre.img28.any(1))[0]
    nz_c = np.nonzero(pre.img28.any(0))[0]
    assert max(nz_r[-1] - nz_r[0] + 1, nz_c[-1] - nz_c[0] + 1) == C.PRE_BOX
    cy, cx = center_of_mass(pre.img28)
    assert abs(cy - C.PRE_COM_TARGET) <= 0.5 and abs(cx - C.PRE_COM_TARGET) <= 0.5
    assert pre.x_int.dtype == np.int8 and pre.x_int.shape == (784,)
    assert (pre.x_int == (pre.img28 >> 1).reshape(-1)).all()
    assert pre.x_int.min() >= 0 and pre.x_int.max() <= 127


def test_preprocess_is_translation_invariant():
    s = [[(80, 60), (200, 60), (120, 230)]]
    a = preprocess(draw_strokes(s)).x_int
    b = preprocess(draw_strokes([[(x - 40, y + 25) for x, y in s[0]]])).x_int
    assert (a == b).all()


def test_shift_image():
    a = np.arange(16, dtype=np.uint8).reshape(4, 4)
    assert (shift_image(a, 1, -1) == np.array([[0, 0, 0, 0], [1, 2, 3, 0], [5, 6, 7, 0],
                                               [9, 10, 11, 0]])).all()
    assert (shift_image(a, 0, 0) == a).all()
    assert not shift_image(a, 4, 0).any()


def _circle(cx=140, cy=140, rx=60, ry=85, n=40):
    return [(cx + rx * math.sin(t / n * 2 * math.pi), cy - ry * math.cos(t / n * 2 * math.pi))
            for t in range(n + 1)]


@pytest.mark.parametrize("label,strokes", [
    (0, [_circle()]),
    (1, [[(140, 50), (140, 230)]]),
    (7, [[(80, 60), (200, 60), (120, 230)]]),
    (4, [[(170, 50), (80, 170), (210, 170)], [(170, 50), (170, 235)]]),
])
def test_synthetic_strokes_classify(label, strokes, q):
    pre = preprocess(draw_strokes(strokes))
    assert golden.predict(golden.mlp(pre.x_int[None], q)[3])[0] == label


def test_save_and_load_samples(tmp_path):
    img = draw_strokes([[(140, 50), (140, 230)]])
    p0 = draw_app.save_sample(img, 1, tmp_path)
    p1 = draw_app.save_sample(np.asarray(img), 1, tmp_path)
    p2 = draw_app.save_sample(img, 8, tmp_path)
    assert [p.name for p in (p0, p1, p2)] == ["1_0.npz", "1_1.npz", "8_0.npz"]
    s = draw_app.load_samples(tmp_path)
    assert [int(x["label"]) for x in s] == [1, 1, 8]
    assert (s[0]["x_int"] == preprocess(img).x_int).all()
    assert str(s[0]["spec_version"]) == C.SPEC_VERSION
    with pytest.raises(ValueError):
        draw_app.save_sample(img, 10, tmp_path)


def test_team_samples_regression(q):
    """draw/samples/*.npz: preprocessing is stable and accuracy meets the 90 % target."""
    samples = draw_app.load_samples()
    if not samples:
        pytest.skip("no samples in draw/samples yet (press 0-9 in the app to add)")
    preds, labels = [], []
    for s in samples:
        pre = preprocess(s["canvas"], blur_sigma=float(s["blur_sigma"]))
        assert (pre.x_int == s["x_int"]).all(), f"preprocessing changed for {s['path'].name}"
        x = preprocess(s["canvas"]).x_int  # current settings
        preds.append(int(golden.predict(golden.mlp(x[None], q)[3])[0]))
        labels.append(int(s["label"]))
    acc = float(np.mean(np.array(preds) == np.array(labels)))
    if len(samples) < 20:
        pytest.skip(f"only {len(samples)} samples (accuracy {acc:.0%}); need >= 20 to judge")
    assert acc >= C.TARGET_SAMPLE_ACC, f"hand-drawn accuracy {acc:.1%} on {len(samples)} samples"


# ---------------------------------------------------------------- test 13
def test_13_frame_layouts():
    x = np.arange(784) % 128
    f = protocol.encode_image(x)
    assert len(f) == 788 and f[:3] == b"\xa5\x5aI"
    assert f[3:-1] == bytes(x.astype(np.uint8)) and f[-1] == sum(x) % 256
    logits = list(range(-8, 8))
    r = protocol.encode_result(9, logits, 0x01020304)
    assert len(r) == 25 and r[:3] == b"\xa5\x5aR" and r[3] == 9
    assert r[4:20] == np.array(logits, np.int8).tobytes()
    assert r[20:24] == struct.pack("<I", 0x01020304)
    assert r[24] == sum(r[3:24]) % 256
    assert protocol.encode_error(3) == b"\xa5\x5aE\x03"
    with pytest.raises(ValueError):
        protocol.encode_image(np.zeros(783))
    with pytest.raises(ValueError):
        protocol.encode_result(1, [0] * 10, 0)


def test_13_round_trip():
    rd = protocol.FrameReader()
    x = (np.arange(784) * 7 % 128).astype(np.int8)
    stream = (protocol.encode_image(x) + protocol.encode_result(3, [-128, 127] + [0] * 14, 2**32 - 1)
              + protocol.encode_error(2))
    frames = rd.feed(stream)
    assert len(frames) == 3
    assert (frames[0].x_int == x).all()
    assert frames[1] == protocol.ResultFrame(3, (-128, 127) + (0,) * 14, 2**32 - 1)
    assert frames[2] == protocol.ErrorFrame(2) and frames[2].meaning == C.BOARD_ERRORS[2]
    # byte-at-a-time feeding gives the same frames
    rd2 = protocol.FrameReader()
    out = [f for b in stream for f in rd2.feed(bytes([b]))]
    assert out == frames


def test_13_bad_checksum_rejected():
    rd = protocol.FrameReader()
    good = protocol.encode_result(5, [1] * 16, 10)
    bad = good[:-1] + bytes([(good[-1] + 1) % 256])
    assert rd.feed(bad) == [] and rd.bad_checksums == 1
    assert rd.feed(good) == [protocol.ResultFrame(5, (1,) * 16, 10)]
    bad_img = bytearray(protocol.encode_image(np.zeros(784)))
    bad_img[100] ^= 1
    assert rd.feed(bytes(bad_img)) == [] and rd.bad_checksums == 2


def test_13_resync_after_garbage():
    rd = protocol.FrameReader()
    good = protocol.encode_result(7, list(range(16)), 1234)
    junk = (b"boot: hello\r\n\xa5\xa5\x00\x5a\xa5\x5aQ" + good[:7]  # truncated frame
            + b"\xa5\x5a" + b"R" + b"\x00" * 3)                     # header-like noise
    frames = []
    for i in range(0, len(junk), 3):
        frames += rd.feed(junk[i:i + 3])
    frames += rd.feed(b"dbg\n" + good + b"\xa5")
    assert protocol.ResultFrame(7, tuple(range(16)), 1234) in frames
    assert rd.feed(good[1:]) == [protocol.ResultFrame(7, tuple(range(16)), 1234)]  # A5 kept


@pytest.fixture
def x3(test_set):
    return test_set[2][:3], test_set[1][:3]


def _expect(q, x):
    lg = golden.mlp(x[None], q)[3][0]
    return int(golden.predict(lg[None])[0]), tuple(int(v) for v in lg)


@pytest.mark.skipif(not hasattr(os, "openpty"), reason="needs a pty")
def test_13_pty_link_normal_and_faults(q, x3):
    x, _ = x3
    faults = [None, "garbage", "bad_checksum", None, "silent", None]
    with protocol.FakeBoard(faults=faults) as fb, \
            protocol.BoardLink(fb.port, timeout_s=0.3) as link:
        for i in range(3):
            r = link.classify(x[i])
            assert (r.digit, r.logits) == _expect(q, x[i])
            assert r.cycles > 0
        r = link.classify(x[0])  # silent first attempt -> one retry succeeds
        assert (r.digit, r.logits) == _expect(q, x[0])
        assert fb.requests == 6


@pytest.mark.skipif(not hasattr(os, "openpty"), reason="needs a pty")
def test_13_pty_link_error_and_timeout(x3):
    x, _ = x3
    with protocol.FakeBoard(faults=[4, 4, "silent", "silent"]) as fb, \
            protocol.BoardLink(fb.port, timeout_s=0.3) as link:
        with pytest.raises(protocol.BoardError) as e:
            link.classify(x[0])
        assert e.value.code == 4
        with pytest.raises(protocol.BoardTimeout):
            link.classify(x[0])
        assert fb.requests == 4  # exactly one retry each


# ---------------------------------------------------------------- window
def test_ui_offscreen_render(q):
    """The window renders offscreen in every state (no display or tk needed)."""
    from draw import ui

    for board in (True, False):
        img = draw_app.demo_screenshot(q, board=board)
        assert img.size == (ui.W, ui.H) and img.mode == "RGB"
    empty = ui.screenshot(ui.UiState())
    busy = ui.screenshot(ui.UiState(mode="board", verdict="waiting", board_char="-"))
    err = ui.screenshot(ui.UiState(mode="board", verdict="error", board_char="E",
                                   detail="BoardTimeout: no reply", status_kind="error"))
    assert len({empty.tobytes(), busy.tobytes(), err.tobytes()}) == 3
    # the drawing canvas and both entries sit inside their cards
    for x, y, w, h in (ui.ENTRY_PORT, ui.ENTRY_BAUD):
        fx, fy, fw, fh = ui.FOOT
        assert fx < x and x + w < fx + fw and fy < y and y + h < fy + fh
    ax, ay, aw, ah = ui.CARD_A
    cx, cy = ui.CANVAS_XY
    assert ax < cx and cx + C.CANVAS_SIZE < ax + aw and cy + C.CANVAS_SIZE < ay + ah


def test_ui_hit_testing_and_sevenseg():
    from draw import ui

    x, y, w, h = ui.BTN_PREDICT
    assert ui.hit(x + w // 2, y + h // 2) == "predict"
    assert ui.hit(ui.SEG_BOARD[0] + 5, ui.SEG_BOARD[1] + 5) == "mode_board"
    assert ui.hit(5, 5) is None
    assert ui.chart_row(ui.CHART[0] + 10, ui.CHART[1] + 3 * ui.ROW_H + 2) == 3
    assert ui.chart_row(0, 0) is None
    assert set(ui.SEGMENTS) >= set("0123456789E-")
    assert ui.SEGMENTS["8"] == "abcdefg" and set(ui.SEGMENTS["1"]) == set("bc")
    lit = [np.asarray(ui.sevenseg(c)).astype(int).sum() for c in "18"]
    assert lit[0] < lit[1]                       # more segments, more light
    assert ui.sevenseg("7") is ui.sevenseg("7")  # cached


def test_ui_zoom():
    """ZOOM scales the whole window; hit testing takes window pixels."""
    from draw import ui

    try:
        assert ui.fit_zoom(3840, 2160) == 2.75 and ui.fit_zoom(1920, 1080) == 1.25
        assert ui.fit_zoom(1024, 600) == 1.0
        assert ui.set_zoom(9) == ui.ZOOM_MAX and ui.set_zoom(1.3) == 1.25
        ui.set_zoom(2.0)
        assert ui.screenshot(ui.UiState()).size == (2 * ui.W, 2 * ui.H)
        x, y, w, h = ui.BTN_PREDICT
        assert ui.hit(2 * (x + w // 2), 2 * (y + h // 2)) == "predict"
        assert ui.hit(x + w // 2, y + h // 2) is None
        assert ui.chart_row(2 * (ui.CHART[0] + 10), 2 * (ui.CHART[1] + 3 * ui.ROW_H + 2)) == 3
        sw, sh = ui.SEVENSEG[0] + 2 * ui.SEG_PAD, ui.SEVENSEG[1] + 2 * ui.SEG_PAD
        assert ui.sevenseg("8").size == (2 * sw, 2 * sh)
        prev = Image.new("RGB", (C.PREVIEW_SIZE, C.PREVIEW_SIZE))
        assert ui.zoomed(prev).size == (2 * C.PREVIEW_SIZE,) * 2
        assert ui.zoomed(prev) is ui.zoomed(prev)
    finally:
        ui.set_zoom(1.0)


@pytest.mark.skipif(os.environ.get("DRAW_GUI_TEST") != "1",
                    reason="opens a window; set DRAW_GUI_TEST=1 to run")
def test_gui_smoke(q, tmp_path, monkeypatch):
    import time
    import tkinter as tk

    from draw import ui

    monkeypatch.setattr(C, "SAMPLES_DIR", tmp_path)
    monkeypatch.setattr(draw_app.save_sample, "__defaults__", (tmp_path,))
    fb = protocol.FakeBoard().start()
    root = tk.Tk()
    app = draw_app.DrawApp(root, q, port=fb.port)

    def pump(sec):
        end = time.time() + sec
        while time.time() < end:
            root.update()
            time.sleep(0.01)

    def click(rect):                                  # rect in logical pixels
        x, y = ui.z(rect[0] + rect[2] / 2), ui.z(rect[1] + rect[3] / 2)
        app.main.event_generate("<Motion>", x=x, y=y)
        app.main.event_generate("<ButtonPress-1>", x=x, y=y)
        app.main.event_generate("<ButtonRelease-1>", x=x, y=y)

    try:
        pump(0.3)
        pts = [(80, 60), (140, 60), (200, 60), (170, 120), (140, 180), (120, 230)]
        app.canvas.event_generate("<ButtonPress-1>", x=pts[0][0], y=pts[0][1])
        for px, py in pts[1:]:
            app.canvas.event_generate("<B1-Motion>", x=px, y=py)
        app.canvas.event_generate("<ButtonRelease-1>", x=pts[-1][0], y=pts[-1][1])
        pump(0.1)
        assert app.st.golden_digit is None            # debounce not elapsed yet
        pump(0.5)
        assert app.st.golden_digit == 7 and app.st.verdict == "offline"
        seven = np.asarray(app.drawing).copy()
        assert app.st.board_char is None and app.st.preview is not None
        click(ui.SEG_BOARD)                           # segmented control -> Board
        pump(0.8)
        assert app.st.mode == "board" and app.st.board_char == "7"
        assert app.st.verdict == "exact" and "cycles" in app.st.detail
        app.main.event_generate("<Motion>", x=ui.CHART[0] + 20, y=ui.CHART[1] + 7 * ui.ROW_H + 3)
        pump(0.1)
        assert app.st.hover_row == 7
        root.focus_force()                            # key events need window focus
        pump(0.1)
        root.event_generate("<Key>", keysym="7")      # save as sample "7"
        pump(0.1)
        if app.st.n_samples == 0:                     # window manager refused focus:
            app._key(type("E", (), {"widget": root, "char": "7", "keysym": "7"})())
        assert (tmp_path / "7_0.npz").exists() and app.st.n_samples == 1
        app.port_var.set("/dev/does-not-exist")
        click(ui.BTN_PREDICT)
        pump(0.6)
        assert app.st.verdict == "error" and app.st.board_char == "E"
        click(ui.BTN_CLEAR)
        pump(0.1)
        assert app.st.golden_digit is None and app.st.verdict == "idle"
        assert not np.asarray(app.drawing).any()

        # Zoom: the window and the drawing surface grow, the model image does not.
        app._zoom_by(+4)                              # Ctrl + four times: 1 -> 2
        pump(0.2)
        assert ui.ZOOM == 2.0 and "Zoom 200 %" in app.st.status
        assert int(app.main["width"]) == 2 * ui.W and int(app.canvas["width"]) == 2 * C.CANVAS_SIZE
        app.canvas.event_generate("<ButtonPress-1>", x=2 * pts[0][0], y=2 * pts[0][1])
        for px, py in pts[1:]:
            app.canvas.event_generate("<B1-Motion>", x=2 * px, y=2 * py)
        app.canvas.event_generate("<ButtonRelease-1>", x=2 * pts[-1][0], y=2 * pts[-1][1])
        pump(0.6)
        assert np.array_equal(np.asarray(app.drawing), seven) and app.st.golden_digit == 7
        assert np.asarray(app.view).shape == (2 * C.CANVAS_SIZE,) * 2 and app.view.getbbox()
        app.set_zoom(app.zoom0)                       # Ctrl 0
        pump(0.1)
        assert ui.ZOOM == 1.0 and np.array_equal(np.asarray(app.view), seven)
        click(ui.BTN_CLEAR)
        pump(0.1)
        assert app.st.verdict == "idle"
    finally:
        app.close()
        fb.stop()
        ui.set_zoom(1.0)
