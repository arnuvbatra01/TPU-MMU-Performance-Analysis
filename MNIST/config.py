"""Single home for every constant in the TPU-on-FPGA Python toolchain.

Everything here mirrors the "Interface contract" and "Instruction set" sections
of the agent guide. Those sections are the source of truth: never change an
encoding, layout or rounding rule here without bumping SPEC_VERSION and telling
the RTL and firmware owners.

Answers from the RTL (RTL/src, spec 1.1.0) to the guide's open questions:
  - Word r of a tile feeds array row r, little-endian bytes: yes
    (TILE_ROW_IS_ARRAY_ROW).
  - Rounding is add-then-arithmetic-shift, clip, then ReLU: yes
    (ROUND_HALF_UP, CLIP_BEFORE_RELU).
  - WMEM 7,168 words, AMEM 1,024 words, IMEM 4,096 instructions, OUT 16 words,
    max rows 16: yes, as built.
  - done[tag] is cleared when DMA_LOAD issues and set when the stream sink has
    written that transfer's last word. There is no DataMover: since spec 1.1.0
    the ARM pushes the data (see "Host-pushed DMA stream" below).
  - Throttle register N: the sink accepts one 8-byte beat per N cycles.
  - f_clk is 90.909 MHz (1000 MHz IO PLL / 11): the block design misses
    timing at 100 MHz in relu_child (board/README.md).  -> F_CLK_HZ
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# --------------------------------------------------------------------------
# Versioning and paths
# --------------------------------------------------------------------------
SPEC_VERSION = "1.1.0"  # bump on ANY interface-contract change
# 1.1.0: DMA data is pushed by the ARM in DMA_LOAD issue order (AXI DMA ->
#        AXI-Stream); ddr_off is informational for the hardware. program.h gains
#        per-program transfer lists; tpu_regs.h and RTL/src/tpu_pkg.sv are generated.

PKG_DIR = Path(__file__).resolve().parent          # ESE_6800/MNIST
REPO_ROOT = PKG_DIR.parent                         # ESE_6800
DATA_DIR = PKG_DIR / "data"                        # downloaded MNIST (gitignored)
ARTIFACTS_DIR = PKG_DIR / "artifacts"              # generated outputs (gitignored)
PRETRAINED_DIR = PKG_DIR / "pretrained"            # the model the board ran (in git)
RESULTS_DIR = PKG_DIR / "results"                  # UART captures and figures
FIGURES_DIR = RESULTS_DIR / "figures"
RTL_VECTORS_DIR = REPO_ROOT / "RTL" / "verif" / "vectors"  # export mirror

MODEL_FP32_PATH = ARTIFACTS_DIR / "model_fp32.pt"
QMODEL_PATH = ARTIFACTS_DIR / "qmodel.npz"         # integer tensors
QPARAMS_PATH = ARTIFACTS_DIR / "qparams.json"


def model_file(path: Path) -> Path:
    """`path` (in artifacts/) if it was built here, else the copy shipped in pretrained/."""
    return path if path.exists() else PRETRAINED_DIR / path.name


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

# Rounding rule (confirmed by the RTL).  y = clip((acc + b + 2^(s-1)) >> s)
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
TILE_ROW_IS_ARRAY_ROW = True  # word r of a tile feeds array row r (RTL agrees)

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
# On-chip memories (word addresses), as built in RTL/src/tpu.sv.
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
# Host-pushed DMA stream (spec 1.1.0)
# --------------------------------------------------------------------------
# The ARM starts AXI DMA (MM2S) transfers; the PL sink holds tready low until
# the sequencer has issued the matching DMA_LOAD. Data must therefore arrive in
# DMA_LOAD issue order. The sink counts len64 * 8 beats per DMA_LOAD and
# ignores TLAST, so the ARM may send one transfer per segment or one transfer
# for a whole program's concatenated segments (compiler.stream_segments).
STREAM_BITS = 64            # AXI-Stream tdata width = one word per beat
DMA_QUEUE_DEPTH = 4         # DMA_LOADs that may be pending at once (programs need 2)

# --------------------------------------------------------------------------
# RTL datapath and AXI4-Lite register map (generated into RTL/src/tpu_pkg.sv
# and artifacts/tpu_regs.h by rtlgen.py)
# --------------------------------------------------------------------------
DATA_BITS = 8
PSUM_BITS = 2 * DATA_BITS + 3   # 19: a column sums eight int8 x int8 products
ACC_BITS = 32

REG_BITS = 32
REG_ADDR_BITS = 8               # 256-byte register window
REGS = {                        # name: byte offset
    "CTRL": 0x00,       # W   bit 0 START (run from PC), bit 1 SOFT_RESET
    "STATUS": 0x04,     # R   bit 0 RUNNING, 1 DONE, 2 ERROR; [27:16] current PC
    "PC": 0x08,         # RW  PC used by the next START
    "THROTTLE": 0x0C,   # RW  N: one stream beat per N cycles (0 and 1 = unthrottled)
    "IMEM_ADDR": 0x10,  # RW  instruction index for IMEM writes
    "IMEM_LO": 0x14,    # RW  low half of the instruction to write
    "IMEM_HI": 0x18,    # W   high half; writes {HI, LO} to IMEM[IMEM_ADDR], then IMEM_ADDR += 1
    "DISPLAY": 0x1C,    # RW  [3:0] digit driven on the display_num port
    "CYC_TOTAL": 0x20,  # R   per-run counters, cleared by START
    "CYC_ACTIVE": 0x24,
    "CYC_WSTALL": 0x28,
    "CYC_DMAWAIT": 0x2C,
    "CYC_WLOAD": 0x30,
    "DDR_BYTES": 0x34,
    "ID": 0x38,         # R   TPU_ID
    "VERSION": 0x3C,    # R   SPEC_VERSION as 0x00MMmmpp
    "OUT": 0x80,        # R   OUT word w: low half at 0x80 + 8w, high half at 0x84 + 8w
}
CTRL_START_BIT, CTRL_SOFT_RESET_BIT = 0, 1
STATUS_RUNNING_BIT, STATUS_DONE_BIT, STATUS_ERROR_BIT = 0, 1, 2
STATUS_PC_LO = 16
TPU_ID = 0x54505538             # "TPU8"


def spec_version_word() -> int:
    major, minor, patch = (int(v) for v in SPEC_VERSION.split("."))
    return (major << 16) | (minor << 8) | patch


# --------------------------------------------------------------------------
# Experiment sweep
# --------------------------------------------------------------------------
SWEEP_P = tuple(range(0, N_TILES + 1, 100))   # 0, 100, ..., 800
SWEEP_PREFETCH = (True, False)
SWEEP_B = 8
THROTTLES = (1, 2, 4, 8, 16)   # the sink accepts one 8-byte beat per N cycles
F_CLK_HZ = 1000e6 / 11         # 90.909 MHz, FCLK0 on the board (board/vivado/build.tcl, FCLK_MHZ=90)
DEMO_P, DEMO_B, DEMO_PREFETCH = N_TILES, 1, True
DEMO_ID = "demo"

# Exported test data
N_INPUT_IMAGES = 1000          # inputs.h: first 1,000 test images
INPUT_BATCH_B = 8              # packed as 125 batches of B = 8
N_GOLDEN_IMAGES = 64           # golden_vectors.npz / sim acceptance test

# --------------------------------------------------------------------------
# Harness / UART
# --------------------------------------------------------------------------
DEFAULT_PORT = "/dev/ttyUSB1"   # Blackboard USB: ttyUSB0 is the JTAG half, ttyUSB1 the UART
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

# RTL timing, in cycles (RTL/src; perfmodel.py replays it exactly and pytest
# checks the model against the Verilator counters).
RTL_FIRST_FETCH = 2                 # START to the first instruction on the IMEM output
RTL_LOADW_CYCLES = ARRAY_DIM        # LOAD_W reads 8 WMEM words; the loader is free again after 8
RTL_SWAP_HOLD = ARRAY_DIM - 1       # a LOAD_W may be accepted this long after a swapping MATMUL
RTL_DRAIN_CYCLES = 2 * ARRAY_DIM + 2  # last row fed to ACC settled (ACTIVATE and HALT wait for it)
RTL_ACTIVATE_CYCLES = 8             # ACTIVATE takes this plus one cycle per row
RTL_DMA_START = 1                   # DMA_LOAD issue to its first beat, when data is waiting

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
