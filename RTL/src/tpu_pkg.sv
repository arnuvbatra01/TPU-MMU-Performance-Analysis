// GENERATED from MNIST/config.py by `python -m MNIST.rtlgen` (SPEC_VERSION 1.1.0).
// Do not edit: change config.py and regenerate. pytest checks this file for drift.
`timescale 1ns/1ps

/* verilator lint_off UNUSEDPARAM */
package tpu_pkg;

    // Array and words
    localparam int ARRAY_N = 8;
    localparam int DATA_W = 8;
    localparam int WORD_W = 64;
    localparam int PSUM_W = 19;
    localparam int ACC_W = 32;
    localparam int ACC_ROWS = 16;
    localparam int ROWS_W = 4;
    localparam int BIAS_WORDS = 4;

    // Memories (64-bit words)
    localparam int WMEM_WORDS = 7168;
    localparam int WADDR_W = 13;
    localparam int AMEM_WORDS = 1024;
    localparam int AADDR_W = 10;
    localparam int IMEM_WORDS = 4096;
    localparam int PC_W = 12;
    localparam int OUT_WORDS = 16;
    localparam int OADDR_W = 4;

    // DMA
    localparam int N_TAGS = 16;
    localparam int TAG_W = 4;
    localparam int DMA_QUEUE = 4;
    localparam logic DST_WMEM = 1'b0;
    localparam logic DST_AMEM = 1'b1;

    // Opcodes, instruction bits [63:60]
    localparam logic [3:0] OP_NOP = 4'h0;
    localparam logic [3:0] OP_DMA_LOAD = 4'h1;
    localparam logic [3:0] OP_WAIT = 4'h2;
    localparam logic [3:0] OP_LOAD_W = 4'h3;
    localparam logic [3:0] OP_MATMUL = 4'h4;
    localparam logic [3:0] OP_ACTIVATE = 4'h5;
    localparam logic [3:0] OP_HALT = 4'hF;

    // Instruction fields: <OP>_<FIELD>_HI / _LO
    localparam int DMA_LOAD_TAG_HI = 59;  localparam int DMA_LOAD_TAG_LO = 56;
    localparam int DMA_LOAD_DST_HI = 55;  localparam int DMA_LOAD_DST_LO = 55;
    localparam int DMA_LOAD_BASE_HI = 54;  localparam int DMA_LOAD_BASE_LO = 54;
    localparam int DMA_LOAD_ADDR_HI = 53;  localparam int DMA_LOAD_ADDR_LO = 41;
    localparam int DMA_LOAD_LEN64_HI = 40;  localparam int DMA_LOAD_LEN64_LO = 29;
    localparam int DMA_LOAD_DDR_OFF_HI = 28;  localparam int DMA_LOAD_DDR_OFF_LO = 0;
    localparam int WAIT_TAG_HI = 59;  localparam int WAIT_TAG_LO = 56;
    localparam int LOAD_W_WADDR_HI = 12;  localparam int LOAD_W_WADDR_LO = 0;
    localparam int MATMUL_SWAP_HI = 59;  localparam int MATMUL_SWAP_LO = 59;
    localparam int MATMUL_ACCUM_HI = 58;  localparam int MATMUL_ACCUM_LO = 58;
    localparam int MATMUL_ROWS_HI = 57;  localparam int MATMUL_ROWS_LO = 54;
    localparam int MATMUL_XADDR_HI = 53;  localparam int MATMUL_XADDR_LO = 44;
    localparam int ACTIVATE_RELU_HI = 59;  localparam int ACTIVATE_RELU_LO = 59;
    localparam int ACTIVATE_OUT_HI = 58;  localparam int ACTIVATE_OUT_LO = 58;
    localparam int ACTIVATE_ROWS_HI = 57;  localparam int ACTIVATE_ROWS_LO = 54;
    localparam int ACTIVATE_DST_HI = 53;  localparam int ACTIVATE_DST_LO = 44;
    localparam int ACTIVATE_BIAS_HI = 43;  localparam int ACTIVATE_BIAS_LO = 34;
    localparam int ACTIVATE_SHIFT_HI = 33;  localparam int ACTIVATE_SHIFT_LO = 29;

    // AXI4-Lite registers (byte offsets)
    localparam int REG_ADDR_W = 8;
    localparam logic [7:0] REG_CTRL = 8'h00;
    localparam logic [7:0] REG_STATUS = 8'h04;
    localparam logic [7:0] REG_PC = 8'h08;
    localparam logic [7:0] REG_THROTTLE = 8'h0C;
    localparam logic [7:0] REG_IMEM_ADDR = 8'h10;
    localparam logic [7:0] REG_IMEM_LO = 8'h14;
    localparam logic [7:0] REG_IMEM_HI = 8'h18;
    localparam logic [7:0] REG_DISPLAY = 8'h1C;
    localparam logic [7:0] REG_CYC_TOTAL = 8'h20;
    localparam logic [7:0] REG_CYC_ACTIVE = 8'h24;
    localparam logic [7:0] REG_CYC_WSTALL = 8'h28;
    localparam logic [7:0] REG_CYC_DMAWAIT = 8'h2C;
    localparam logic [7:0] REG_CYC_WLOAD = 8'h30;
    localparam logic [7:0] REG_DDR_BYTES = 8'h34;
    localparam logic [7:0] REG_ID = 8'h38;
    localparam logic [7:0] REG_VERSION = 8'h3C;
    localparam logic [7:0] REG_OUT = 8'h80;
    localparam int CTRL_START_BIT = 0;
    localparam int CTRL_SOFT_RESET_BIT = 1;
    localparam int STATUS_RUNNING_BIT = 0;
    localparam int STATUS_DONE_BIT = 1;
    localparam int STATUS_ERROR_BIT = 2;
    localparam int STATUS_PC_LO = 16;
    localparam logic [31:0] TPU_ID = 32'h54505538;
    localparam logic [31:0] TPU_VERSION = 32'h00010100;

endpackage
/* verilator lint_on UNUSEDPARAM */
