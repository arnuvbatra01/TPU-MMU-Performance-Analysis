"""Single home for every constant in the TPU-on-FPGA Python toolchain.

Everything here mirrors the "Interface contract" and "Instruction set" sections
of the agent guide. Those sections are the source of truth: never change an
encoding, layout or rounding rule here without bumping SPEC_VERSION and telling
the RTL and firmware owners.

Open questions for the RTL owner (do not guess; see TODO(rtl) markers below):
  TODO(rtl): Does word r of a tile feed array row r (input feature 8k+r), with
             little-endian byte packing?            -> TILE_ROW_IS_ARRAY_ROW
  TODO(rtl): Is rounding add-then-arithmetic-shift (round half up), with
             clipping before ReLU?                  -> ROUND_HALF_UP, CLIP_BEFORE_RELU
  TODO(rtl): Are WMEM 7,168 words, AMEM 1,024 words, IMEM 4,096 instructions,
             OUT 16 words and max rows 16 final?    -> WMEM_WORDS ... MAX_ROWS
  TODO(rtl): Is done[tag] cleared at DMA_LOAD issue and set on the DataMover
             status for that tag?                   -> DONE_CLEARED_AT_ISSUE
  TODO(rtl): What are f_clk and the exact meaning of the throttle register
             (one beat per N cycles)?               -> F_CLK_HZ, THROTTLES
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# --------------------------------------------------------------------------
# Versioning and paths
# --------------------------------------------------------------------------
SPEC_VERSION = "1.0.0"  # bump on ANY interface-contract change

PKG_DIR = Path(__file__).resolve().parent          # ESE_6800/MNIST
REPO_ROOT = PKG_DIR.parent                         # ESE_6800
DATA_DIR = PKG_DIR / "data"                        # downloaded MNIST (gitignored)
ARTIFACTS_DIR = PKG_DIR / "artifacts"              # generated outputs (gitignored)
RESULTS_DIR = PKG_DIR / "results"                  # UART captures and figures
FIGURES_DIR = RESULTS_DIR / "figures"
RTL_VECTORS_DIR = REPO_ROOT / "RTL" / "verif" / "vectors"  # export mirror

MODEL_FP32_PATH = ARTIFACTS_DIR / "model_fp32.pt"
QMODEL_PATH = ARTIFACTS_DIR / "qmodel.npz"         # integer tensors
QPARAMS_PATH = ARTIFACTS_DIR / "qparams.json"

SEED = 6800

# --------------------------------------------------------------------------
# MLP shape (784 -> 64 -> 10, output padded to 16 in hardware)
# --------------------------------------------------------------------------
IMG_H = IMG_W = 28
N_IN = IMG_H * IMG_W        # 784
N_HID = 64
N_CLASSES = 10
N_OUT_PAD = 16              # layer-2 columns 10-15 have zero weight and bias
PIXEL_SHIFT = 1             # hardware value x = pixel >> 1 (0..127)

# --------------------------------------------------------------------------
# Training (float, CPU)
# --------------------------------------------------------------------------
EPOCHS = 15
BATCH_SIZE = 128
LR = 1e-3
WEIGHT_DECAY = 1e-4
AUG_DEGREES = 10.0          # +/- rotation
AUG_SHIFT_PX = 2.0          # +/- translation in pixels
AUG_SCALE = (0.9, 1.1)
EVAL_BATCH = 2000

# --------------------------------------------------------------------------
# Quantization (power-of-two scales, one per tensor)
# --------------------------------------------------------------------------
FX = 7                      # input exponent: x_float = x_int / 2**7
W_QMAX = 127                # weights clipped to [-127, 127]
ACT_MIN, ACT_MAX = -128, 127
CALIB_IMAGES = 10_000       # training images used for activation percentiles
CALIB_PERCENTILE = 99.99
SHIFT_MIN, SHIFT_MAX = 0, 31
INT32_MIN, INT32_MAX = -(2**31), 2**31 - 1

# Rounding rule (TODO(rtl): confirm).  y = clip((acc + b + 2^(s-1)) >> s)
ROUND_HALF_UP = True
CLIP_BEFORE_RELU = True

# Accuracy targets (acceptance tests 1-2)
TARGET_FLOAT_ACC = 0.970
TARGET_INT_DROP = 0.005     # integer >= float - 0.5 points
TARGET_LOGIT_SAT = 0.001    # < 0.1 % of logits at 127 or -128

# --------------------------------------------------------------------------
# Systolic array, words and tiles
# --------------------------------------------------------------------------
ARRAY_DIM = 8               # 8x8 weight-stationary array
WORD_BYTES = 8              # one 64-bit word = 8 int8 values, byte i in bits [8i+7:8i]
TILE_WORDS = ARRAY_DIM      # a tile is 8 words (one per array row)
TILE_BYTES = TILE_WORDS * WORD_BYTES  # 64
TILE_ROW_IS_ARRAY_ROW = True  # TODO(rtl): word r of a tile feeds array row r

K1_TILES = N_IN // ARRAY_DIM        # 98
N1_TILES = N_HID // ARRAY_DIM       # 8
K2_TILES = N_HID // ARRAY_DIM       # 8
N2_TILES = N_OUT_PAD // ARRAY_DIM   # 2
L1_TILES = K1_TILES * N1_TILES      # 784
L2_TILES = K2_TILES * N2_TILES      # 16
N_TILES = L1_TILES + L2_TILES       # 800

# --------------------------------------------------------------------------
# DDR weight blob (at W_BASE, 64-byte aligned)
# --------------------------------------------------------------------------
DDR_ALIGN = 64
BIAS_BYTES = 4                                   # int32 little-endian
BLOB_TILE_BYTES = N_TILES * TILE_BYTES           # 51,200
BLOB_BIAS1_OFF = BLOB_TILE_BYTES                 # 51,200
BLOB_BIAS2_OFF = BLOB_BIAS1_OFF + N_HID * BIAS_BYTES      # 51,456
BLOB_BYTES = BLOB_BIAS2_OFF + N_OUT_PAD * BIAS_BYTES      # 51,520
BIAS_DMA_BYTES = BLOB_BYTES - BLOB_BIAS1_OFF     # 320: one DMA fills BIAS1+BIAS2
BIAS_BLOCK_WORDS = ARRAY_DIM * BIAS_BYTES // WORD_BYTES  # 4 words per 8 biases

# --------------------------------------------------------------------------
# On-chip memories (word addresses).  TODO(rtl): confirm sizes are final.
# --------------------------------------------------------------------------
WMEM_WORDS = 7168           # 56 KB
AMEM_WORDS = 1024           # 8 KB
IMEM_INSTRS = 4096
OUT_WORDS = 16
MAX_ROWS = 16               # rows-1 is a 4-bit field
ACC_ROWS = 16
MAX_B = 8                   # batch size limit (XBUF is sized for B = 8)
N_TAGS = 16

CHUNK = 32                  # streamed tiles per staging slot (compiler parameter)
STAGE_WORDS = CHUNK * TILE_WORDS                 # 256
STAGE1 = WMEM_WORDS - STAGE_WORDS                # 6,912
STAGE0 = STAGE1 - STAGE_WORDS                    # 6,656
STAGES = (STAGE0, STAGE1)

XBUF = 0                                         # 0 - 783
XBUF_WORDS = K1_TILES * MAX_B                    # 784
HBUF = XBUF + XBUF_WORDS                         # 784 - 847
HBUF_WORDS = N1_TILES * MAX_B                    # 64
BIAS1 = HBUF + HBUF_WORDS                        # 848 - 879
BIAS2 = BIAS1 + N1_TILES * BIAS_BLOCK_WORDS      # 880 - 887
BIAS_END = BIAS2 + N2_TILES * BIAS_BLOCK_WORDS   # 888

# --------------------------------------------------------------------------
# Instruction set: 64-bit words, opcode in bits [63:60], unused bits zero
# --------------------------------------------------------------------------
INSTR_BITS = 64
OPCODE_HI, OPCODE_LO = 63, 60

OPCODES = {
    "NOP": 0x0,
    "DMA_LOAD": 0x1,
    "WAIT": 0x2,
    "LOAD_W": 0x3,
    "MATMUL": 0x4,
    "ACTIVATE": 0x5,
    "HALT": 0xF,
}
OPNAMES = {v: k for k, v in OPCODES.items()}

# (field, hi, lo) per opcode, in the order the guide lists them.
FIELDS: dict[str, tuple[tuple[str, int, int], ...]] = {
    "NOP": (),
    "DMA_LOAD": (("tag", 59, 56), ("dst", 55, 55), ("base", 54, 54),
                 ("addr", 53, 41), ("len64", 40, 29), ("ddr_off", 28, 0)),
    "WAIT": (("tag", 59, 56),),
    "LOAD_W": (("waddr", 12, 0),),
    "MATMUL": (("swap", 59, 59), ("accum", 58, 58), ("rows", 57, 54),
               ("xaddr", 53, 44)),
    "ACTIVATE": (("relu", 59, 59), ("out", 58, 58), ("rows", 57, 54),
                 ("dst", 53, 44), ("bias", 43, 34), ("shift", 33, 29)),
    "HALT": (),
}
# Fields whose encoded value is (value - offset); "rows" is stored as rows-1.
FIELD_OFFSET = {"rows": 1}

# Enumerations used by DMA_LOAD
DST_WMEM, DST_AMEM = 0, 1
BASE_W, BASE_X = 0, 1
FIELD_SYMBOLS = {  # assembler / disassembler names
    "dst": {"WMEM": DST_WMEM, "AMEM": DST_AMEM},
    "base": {"W": BASE_W, "X": BASE_X},
}

# Tag policy (compiler obligation 3)
PRELOAD_TAGS = (0, 1)
INFER_TAGS = tuple(range(2, N_TAGS))   # round-robin 2..15
TAG_PRELOAD_PIN, TAG_PRELOAD_BIAS = PRELOAD_TAGS
TAG_INFER_X = INFER_TAGS[0]            # 2

# --------------------------------------------------------------------------
# Experiment sweep
# --------------------------------------------------------------------------
SWEEP_P = tuple(range(0, N_TILES + 1, 100))   # 0, 100, ..., 800
SWEEP_PREFETCH = (True, False)
SWEEP_B = 8
THROTTLES = (1, 2, 4, 8, 16)   # TODO(rtl): one 8-byte beat per N cycles?
F_CLK_HZ = 100e6               # TODO(rtl): confirm f_clk (CLI default only)
DEMO_P, DEMO_B, DEMO_PREFETCH = N_TILES, 1, True
DEMO_ID = "demo"

# Exported test data
N_INPUT_IMAGES = 1000          # inputs.h: first 1,000 test images
INPUT_BATCH_B = 8              # packed as 125 batches of B = 8
N_GOLDEN_IMAGES = 64           # golden_vectors.npz / sim acceptance test

# --------------------------------------------------------------------------
# Harness / UART
# --------------------------------------------------------------------------
DEFAULT_PORT = "/dev/ttyUSB0"
DEFAULT_BAUD = 115_200
CSV_PREFIX = "CSV,"
CSV_DONE = "DONE"
CSV_COLUMNS = (
    "cfg_id", "P", "prefetch", "B", "throttle",
    "n_images", "correct", "bitexact_fail",
    "cycles_total", "cycles_active", "cycles_wstall", "cycles_dmawait",
    "cycles_wload", "ddr_bytes",
)
PEAK_OPS_PER_CYCLE = 2 * ARRAY_DIM * ARRAY_DIM   # 128 (MAC = 2 ops)
OPS_PER_IMAGE = 2 * N_TILES * ARRAY_DIM * ARRAY_DIM  # 2 x 51,200 incl. padding
BEAT_BYTES = 8                                    # one DDR beat

# perfmodel.py timing assumptions (a model only; the RTL counters are the truth)
PERF_DMA_LATENCY = 40          # cycles from DMA issue to first beat
PERF_LOADW_CYCLES = 8          # one WMEM word per cycle into the shadow
PERF_DRAIN_CYCLES = 2 * ARRAY_DIM  # systolic skew before ACTIVATE can read ACC
PERF_ISSUE_CYCLES = 1          # sequencer issue cost per instruction

# Figure palette: validated categorical order (light mode), fixed, never cycled
FIG_SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4",
              "#008300", "#6250d6", "#e34948")
FIG_TEXT, FIG_MUTED, FIG_GRID = "#0b0b0b", "#52514e", "#e4e3df"


@dataclass(frozen=True)
class SweepConfig:
    """One compiled program configuration (one PROG_<id> in program.h)."""
    P: int
    prefetch: bool
    B: int
    cfg_id: str = ""

    @property
    def id(self) -> str:
        if self.cfg_id:
            return self.cfg_id
        return f"p{self.P:03d}_pf{int(self.prefetch)}_b{self.B}"


DEMO_CONFIG = SweepConfig(DEMO_P, DEMO_PREFETCH, DEMO_B, DEMO_ID)

# --------------------------------------------------------------------------
# Demo app (draw/) and serial protocol
# --------------------------------------------------------------------------
SAMPLES_DIR = REPO_ROOT / "draw" / "samples"   # <label>_<n>.npz regression samples

CANVAS_SIZE = 280            # drawing canvas, px (10x MNIST)
BRUSH_RADIUS = 10            # white round brush, px
DEBOUNCE_MS = 300            # predict this long after mouse release
PREVIEW_SIZE = 140           # preprocessed 28x28 shown 5x
PRE_BOX = 20                 # longer side of the digit after resize (MNIST: 20)
PRE_COM_TARGET = 14.0        # centre of mass target, pixel-index coords (MNIST mean 14.0)
PRE_BLUR_SIGMA = 0.5          # Gaussian blur; 0.5 chosen on training images (guide: 0.5-1)
PRE_THRESHOLD = 128          # acceptance test 12: binarize upscaled MNIST digits
TARGET_PRE_DROP = 0.02       # test 12: within 2 points of original accuracy
TARGET_SAMPLE_ACC = 0.90     # >= 90 % on the team's hand-drawn samples

SERIAL_TIMEOUT_S = 2.0       # per attempt
SERIAL_RETRIES = 1
FRAME_HEADER = b"\xA5\x5A"
FRAME_IMAGE, FRAME_RESULT, FRAME_ERROR = b"I", b"R", b"E"
RESULT_PAYLOAD_BYTES = 1 + N_OUT_PAD + 4        # digit, 16 int8 logits, u32 cycles = 21
# TODO(firmware): agree on error-code meanings; the guide only fixes the frame.
BOARD_ERRORS = {1: "bad checksum", 2: "bad or truncated frame",
                3: "accelerator timeout", 4: "accelerator error"}

# Demo window theme (dark). Ink/chrome tokens and the first two dark categorical
# slots of the validated palette: golden = blue, board = orange, everywhere.
UI_PLANE, UI_SURFACE, UI_RAISED = "#0d0d0d", "#1a1a19", "#242423"
UI_HAIRLINE, UI_AXIS = "#2c2c2a", "#383835"
UI_TEXT, UI_TEXT_2, UI_MUTED = "#f0efec", "#c3c2b7", "#898781"
UI_GOLDEN, UI_BOARD = "#3987e5", "#d95926"
UI_GOOD, UI_WARNING, UI_CRITICAL = "#0ca30c", "#fab219", "#d03b3b"   # status only
