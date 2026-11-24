"""Serial frame encode/decode, the laptop-side board link and a fake board.

Frames (binary, 115,200 8N1 by default):
  laptop -> board  A5 5A 'I' <784 bytes x_int, row-major> <sum(784 bytes) mod 256>
  board -> laptop  A5 5A 'R' <digit u8> <16 x int8 logits> <cycles u32 LE> <sum(21 payload) mod 256>
  board -> laptop  A5 5A 'E' <error code u8>
Readers resync on A5 5A and ignore everything else, so board debug prints can
never break the link. A frame with a bad checksum is dropped and the reader
rescans from the byte after its header.

Fake board for development without hardware (answers with golden.py):
  python -m draw.protocol fake-board        # prints the pty path to connect to

Check the real board (or the fake one) without the window: send MNIST test
images the firmware does not hold and compare every reply with golden.py:
  python -m draw.protocol check-board [--port /dev/ttyUSB1] [-n 100]
"""
from __future__ import annotations

import argparse
import os
import struct
import threading
import time
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np

from MNIST import config as C

HDR = C.FRAME_HEADER
IMAGE_FRAME_LEN = len(HDR) + 1 + C.N_IN + 1                     # 788
RESULT_FRAME_LEN = len(HDR) + 1 + C.RESULT_PAYLOAD_BYTES + 1    # 25
ERROR_FRAME_LEN = len(HDR) + 1 + 1                              # 4
_LEN = {C.FRAME_IMAGE[0]: IMAGE_FRAME_LEN, C.FRAME_RESULT[0]: RESULT_FRAME_LEN,
        C.FRAME_ERROR[0]: ERROR_FRAME_LEN}


# --------------------------------------------------------------------------
# Frames
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ImageFrame:
    data: bytes                     # 784 bytes of x_int

    @property
    def x_int(self) -> np.ndarray:
        return np.frombuffer(self.data, dtype=np.uint8).astype(np.int8)


@dataclass(frozen=True)
class ResultFrame:
    digit: int
    logits: tuple[int, ...]         # 16 int8
    cycles: int


@dataclass(frozen=True)
class ErrorFrame:
    code: int

    @property
    def meaning(self) -> str:
        return C.BOARD_ERRORS.get(self.code, "unknown error")


Frame = ImageFrame | ResultFrame | ErrorFrame


def checksum(b: bytes | bytearray | Sequence[int]) -> int:
    return sum(bytes(b)) & 0xFF


def encode_image(x_int: np.ndarray | bytes) -> bytes:
    """784 hardware input values (0..127) -> image frame."""
    if isinstance(x_int, (bytes, bytearray)):
        payload = bytes(x_int)
    else:
        x = np.asarray(x_int).reshape(-1)
        if x.size != C.N_IN or x.min() < 0 or x.max() > 255:
            raise ValueError(f"need {C.N_IN} values in 0..255, got {x.size} "
                             f"in [{x.min()}, {x.max()}]")
        payload = x.astype(np.uint8).tobytes()
    if len(payload) != C.N_IN:
        raise ValueError(f"image payload is {len(payload)} bytes, expected {C.N_IN}")
    return HDR + C.FRAME_IMAGE + payload + bytes([checksum(payload)])


def encode_result(digit: int, logits: Sequence[int], cycles: int) -> bytes:
    logits = list(logits)
    if len(logits) != C.N_OUT_PAD:
        raise ValueError(f"need {C.N_OUT_PAD} logits")
    payload = (struct.pack("<B", digit) + np.asarray(logits, dtype=np.int8).tobytes()
               + struct.pack("<I", cycles))
    assert len(payload) == C.RESULT_PAYLOAD_BYTES
    return HDR + C.FRAME_RESULT + payload + bytes([checksum(payload)])


def encode_error(code: int) -> bytes:
    return HDR + C.FRAME_ERROR + struct.pack("<B", code)


def _decode(kind: int, body: bytes) -> Frame:
    if kind == C.FRAME_IMAGE[0]:
        return ImageFrame(bytes(body))
    if kind == C.FRAME_RESULT[0]:
        digit = body[0]
        logits = tuple(int(v) for v in np.frombuffer(body[1:1 + C.N_OUT_PAD], dtype=np.int8))
        (cycles,) = struct.unpack("<I", body[1 + C.N_OUT_PAD:])
        return ResultFrame(digit, logits, cycles)
    return ErrorFrame(body[0])


class FrameReader:
    """Incremental, resynchronizing frame parser.

    feed() bytes in any chunking; complete valid frames come out in order.
    `bad_checksums` and `discarded` count rejected frames and skipped bytes.
    """

    def __init__(self, accept: Iterable[bytes] = (C.FRAME_IMAGE, C.FRAME_RESULT,
                                                  C.FRAME_ERROR)) -> None:
        self.accept = {k[0] for k in accept}
        self.buf = bytearray()
        self.bad_checksums = 0
        self.discarded = 0

    def reset(self) -> None:
        self.buf.clear()

    def _skip(self, n: int) -> None:
        del self.buf[:n]
        self.discarded += n

    def feed(self, data: bytes) -> list[Frame]:
        self.buf += data
        out: list[Frame] = []
        while True:
            i = self.buf.find(HDR)
            if i < 0:
                # keep a trailing 0xA5: it may be the first half of a header
                keep = 1 if self.buf[-1:] == HDR[:1] else 0
                self._skip(len(self.buf) - keep)
                return out
            if i:
                self._skip(i)
            if len(self.buf) < len(HDR) + 1:
                return out
            kind = self.buf[len(HDR)]
            if kind not in self.accept:
                self._skip(1)            # not a frame start: rescan after A5
                continue
            n = _LEN[kind]
            if len(self.buf) < n:
                return out
            frame = bytes(self.buf[:n])
            if kind == C.FRAME_ERROR[0]:
                body = frame[len(HDR) + 1:]
            else:
                body, ck = frame[len(HDR) + 1:-1], frame[-1]
                if checksum(body) != ck:
                    self.bad_checksums += 1
                    self._skip(1)        # a real frame may start inside this one
                    continue
            del self.buf[:n]
            out.append(_decode(kind, body))


# --------------------------------------------------------------------------
# Laptop-side link
# --------------------------------------------------------------------------
class BoardError(RuntimeError):
    """The board answered with an error frame (after retries)."""

    def __init__(self, code: int) -> None:
        super().__init__(f"board error {code}: {C.BOARD_ERRORS.get(code, 'unknown')}")
        self.code = code


class BoardTimeout(TimeoutError):
    """No valid reply within the timeout, after retries."""


class BoardLink:
    """Send one image, wait for the reply; timeout 2 s with one retry."""

    def __init__(self, port: str = C.DEFAULT_PORT, baud: int = C.DEFAULT_BAUD,
                 timeout_s: float = C.SERIAL_TIMEOUT_S, retries: int = C.SERIAL_RETRIES,
                 ser=None) -> None:
        self.port, self.baud = port, baud
        self.timeout_s, self.retries = timeout_s, retries
        self._ser = ser
        self.reader = FrameReader(accept=(C.FRAME_RESULT, C.FRAME_ERROR))

    def open(self) -> "BoardLink":
        if self._ser is None:
            import serial  # pyserial

            self._ser = serial.Serial(self.port, self.baud, bytesize=8, parity="N",
                                      stopbits=1, timeout=0.05)
        return self

    def close(self) -> None:
        if self._ser is not None:
            self._ser.close()
            self._ser = None

    def __enter__(self) -> "BoardLink":
        return self.open()

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def is_open(self) -> bool:
        return self._ser is not None

    def classify(self, x_int: np.ndarray) -> ResultFrame:
        """Returns the board's ResultFrame; raises BoardError / BoardTimeout."""
        self.open()
        frame = encode_image(x_int)
        last: Exception = BoardTimeout(f"no reply from {self.port} in {self.timeout_s:.1f} s")
        for _ in range(1 + self.retries):
            self._ser.reset_input_buffer()
            self.reader.reset()
            self._ser.write(frame)
            self._ser.flush()
            deadline = time.monotonic() + self.timeout_s
            got = None
            while got is None and time.monotonic() < deadline:
                chunk = self._ser.read(max(1, self._ser.in_waiting))
                if chunk:
                    frames = self.reader.feed(chunk)
                    if frames:
                        got = frames[0]
            if isinstance(got, ResultFrame):
                return got
            if isinstance(got, ErrorFrame):
                last = BoardError(got.code)
        raise last


# --------------------------------------------------------------------------
# Fake board (a pty speaking the board side of the protocol)
# --------------------------------------------------------------------------
def golden_responder() -> Callable[[np.ndarray], ResultFrame]:
    """Board behaviour from golden.py; cycles from perfmodel for the demo config."""
    from MNIST import compiler, golden, perfmodel

    q = golden.QModel.load()
    cfg = C.DEMO_CONFIG
    cycles = perfmodel.predict_cycles(compiler.compile(cfg.P, cfg.prefetch, cfg.B, q).infer,
                                      1)["cycles_total"]

    def respond(x: np.ndarray) -> ResultFrame:
        logits = golden.mlp(x.reshape(1, -1), q)[3][0]
        return ResultFrame(int(golden.predict(logits[None])[0]), tuple(int(v) for v in logits),
                           cycles)

    return respond


class FakeBoard:
    """Serves the board side on the master end of a pty, in a daemon thread.

    `faults` is a list consumed one per request: None (normal), "garbage"
    (debug text and junk around the reply), "bad_checksum" (corrupt reply),
    "silent" (no reply), or an int (send that error code).
    """

    def __init__(self, respond: Callable[[np.ndarray], ResultFrame] | None = None,
                 faults: list | None = None) -> None:
        import tty

        self.respond = respond or golden_responder()
        self.faults = list(faults or [])
        self.master, slave = os.openpty()
        tty.setraw(slave)
        self.port = os.ttyname(slave)
        self._slave = slave  # keep open so the pty survives client reopen
        self.requests = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def start(self) -> "FakeBoard":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1)
        for fd in (self.master, self._slave):
            try:
                os.close(fd)
            except OSError:
                pass

    def __enter__(self) -> "FakeBoard":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    def _serve(self) -> None:
        import select

        reader = FrameReader(accept=(C.FRAME_IMAGE,))
        while not self._stop.is_set():
            r, _, _ = select.select([self.master], [], [], 0.05)
            if not r:
                continue
            try:
                data = os.read(self.master, 4096)
            except OSError:
                return
            for f in reader.feed(data):
                self.requests += 1
                fault = self.faults.pop(0) if self.faults else None
                res = self.respond(f.x_int)
                reply = encode_result(res.digit, res.logits, res.cycles)
                if fault == "silent":
                    continue
                if fault == "bad_checksum":
                    reply = reply[:-1] + bytes([(reply[-1] + 1) & 0xFF])
                elif fault == "garbage":
                    reply = (b"dbg: infer start\r\n\xa5\x00\x5a" + reply[:5] + b"\xa5\x5aZ"
                             + reply + b"\r\ndbg: done\r\n")
                elif isinstance(fault, int):
                    reply = encode_error(fault)
                os.write(self.master, reply)


def check_board(port: str = C.DEFAULT_PORT, baud: int = C.DEFAULT_BAUD, n: int = 100,
                first: int = C.N_INPUT_IMAGES) -> bool:
    """Classify MNIST test images first .. first+n-1 on the board; True if every
    reply is bit-exact with golden.py. The default `first` skips the 1,000
    images compiled into the firmware, so every image really comes over the link."""
    from MNIST import data, golden

    q = golden.QModel.load()
    px, y = data.load_mnist(train=False)
    x = data.to_hw(px[first:first + n])
    ref = golden.mlp(x, q)[3]
    exact = correct = 0
    cycles, rtt = [], []
    with BoardLink(port, baud) as link:
        for i in range(len(x)):
            t = time.monotonic()
            r = link.classify(x[i])
            rtt.append(time.monotonic() - t)
            want = tuple(int(v) for v in ref[i])
            if r.logits == want:
                exact += 1
            elif exact == i:
                print(f"image {first + i}: NOT bit-exact\n  board  {r.logits}\n  golden {want}")
            correct += r.digit == int(y[first + i])
            cycles.append(r.cycles)
    m = len(x)
    print(f"{m} images {first}..{first + m - 1} over {port}: bit-exact {exact}/{m}, "
          f"board accuracy {100 * correct / m:.1f} %, cycles {min(cycles)}..{max(cycles)}, "
          f"round trip {1e3 * np.median(rtt):.0f} ms median, {1e3 * max(rtt):.0f} ms max")
    return exact == m


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fake-board", help="serve golden.py answers on a pseudo-terminal")
    ck = sub.add_parser("check-board", help="send MNIST test images, compare the replies "
                                            "with golden.py")
    ck.add_argument("--port", default=C.DEFAULT_PORT)
    ck.add_argument("--baud", type=int, default=C.DEFAULT_BAUD)
    ck.add_argument("-n", type=int, default=100, help="number of images (default 100)")
    ck.add_argument("--first", type=int, default=C.N_INPUT_IMAGES,
                    help="first test image (default %(default)s: the first one the "
                         "firmware does not hold)")
    a = ap.parse_args(argv)
    if a.cmd == "check-board":
        try:
            ok = check_board(a.port, a.baud, a.n, a.first)
        except (BoardError, BoardTimeout) as e:
            raise SystemExit(f"{type(e).__name__}: {e}") from None
        raise SystemExit(0 if ok else 1)
    if a.cmd == "fake-board":
        with FakeBoard() as fb:
            print(f"fake board on {fb.port}  (python -m draw.draw_app --port {fb.port})",
                  flush=True)
            try:
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                print(f"\nserved {fb.requests} requests")


if __name__ == "__main__":
    main()
