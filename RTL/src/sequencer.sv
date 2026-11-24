`timescale 1ns/1ps
`default_nettype none

// Sequencer: fetch 64-bit instructions from IMEM and run them in order.
//
// Each instruction stays on imem_rdata until it is accepted (go), so a stalled
// instruction costs nothing but time and back-to-back instructions take one
// cycle each. The stalls are the guide's hardware interlocks:
//
//   DMA_LOAD   waits for the weight loader (so a DMA never writes a staging slot
//              a LOAD_W is still reading) and for room in the descriptor queue
//   WAIT       waits for done[tag]
//   LOAD_W     waits for the weight loader and for the shadow to be free
//   MATMUL     waits for the previous MATMUL's rows to be fed; with swap, also
//              for a loaded shadow
//   ACTIVATE   waits for the array to drain, then until its rows are written
//   HALT       waits for the array, loader and ACTIVATE to finish
//
// Shadow bookkeeping. LOAD_W accepted in cycle L writes shadow row r at the end
// of cycle L+2+r. A swapping MATMUL accepted in cycle A copies shadow to active
// in PE(r,c) at the end of cycle A+2+r+c. So:
//   - the MATMUL may be accepted any time after its LOAD_W (the load stays one
//     row ahead of the swap wave), and
//   - the next LOAD_W may be accepted from A + ARRAY_N - 1, when its first write
//     lands just as the wave leaves row 0 (and likewise every row below).
// That gives one tile every 8 cycles: no idle array cycles at 8 rows per tile.
//
// Counters (cleared by start, counted while running):
//   total     every cycle
//   active    a row is being fed into the array
//   dmawait   array not being fed, and stalled in WAIT
//   wstall    array not being fed, and the current instruction is LOAD_W or MATMUL
//   wload     the weight loader is reading WMEM (overlaps the others)
module sequencer
    import tpu_pkg::*;
(
    input  wire logic               clk,
    input  wire logic               rst,

    // Host control
    input  wire logic               start,
    input  wire logic [PC_W-1:0]    start_pc,
    output logic                    running,
    output logic                    done,
    output logic                    error,       // stopped on an unknown opcode
    output logic [PC_W-1:0]         pc,

    // IMEM read port
    output logic                    imem_re,
    output logic [PC_W-1:0]         imem_raddr,
    input  wire logic [WORD_W-1:0]  imem_rdata,

    // DMA sink
    output logic                    dma_push,
    output logic                    dma_dst,
    output logic [WADDR_W-1:0]      dma_addr,
    output logic [11:0]             dma_len64,
    output logic [TAG_W-1:0]        dma_tag,
    input  wire logic               dma_full,
    input  wire logic [N_TAGS-1:0]  dma_done,

    // Weight loader
    output logic                    ld_start,
    output logic [WADDR_W-1:0]      ld_waddr,
    input  wire logic               ld_ready,
    input  wire logic               ld_busy,

    // Matmul unit
    output logic                    mm_start,
    output logic                    mm_swap,
    output logic                    mm_accum,
    output logic [ROWS_W-1:0]       mm_rows_m1,
    output logic [AADDR_W-1:0]      mm_xaddr,
    input  wire logic               mm_ready,
    input  wire logic               mm_feeding,
    input  wire logic               mm_idle,

    // Activate unit
    output logic                    act_start,
    output logic                    act_relu,
    output logic                    act_out,
    output logic [ROWS_W-1:0]       act_rows_m1,
    output logic [AADDR_W-1:0]      act_dst,
    output logic [AADDR_W-1:0]      act_bias,
    output logic [4:0]              act_shift,
    input  wire logic               act_busy,

    // Counters
    output logic [31:0]             cyc_total,
    output logic [31:0]             cyc_active,
    output logic [31:0]             cyc_wstall,
    output logic [31:0]             cyc_dmawait,
    output logic [31:0]             cyc_wload
);

    // Cycles the shadow stays reserved after a swapping MATMUL is accepted.
    localparam int SWAP_HOLD = ARRAY_N - 2;
    localparam int SWAP_W    = $clog2(SWAP_HOLD + 1);

    logic              instr_valid;     // imem_rdata holds IMEM[pc]
    logic              act_issued;      // the current ACTIVATE has been started
    logic              shadow_valid;    // a LOAD_W is waiting for its swap
    logic [SWAP_W-1:0] swap_cnt;        // a swap wave is still crossing the array

    wire logic [WORD_W-1:0] instr = imem_rdata;
    wire logic [3:0]        op    = instr[63:60];
    wire logic shadow_busy = shadow_valid || (swap_cnt != '0);

    // ---------------------------------------------------------------- Decode
    assign dma_tag     = instr[DMA_LOAD_TAG_HI:DMA_LOAD_TAG_LO];
    assign dma_dst     = instr[DMA_LOAD_DST_HI];
    assign dma_addr    = instr[DMA_LOAD_ADDR_HI:DMA_LOAD_ADDR_LO];
    assign dma_len64   = instr[DMA_LOAD_LEN64_HI:DMA_LOAD_LEN64_LO];
    assign ld_waddr    = instr[LOAD_W_WADDR_HI:LOAD_W_WADDR_LO];
    assign mm_swap     = instr[MATMUL_SWAP_HI];
    assign mm_accum    = instr[MATMUL_ACCUM_HI];
    assign mm_rows_m1  = instr[MATMUL_ROWS_HI:MATMUL_ROWS_LO];
    assign mm_xaddr    = instr[MATMUL_XADDR_HI:MATMUL_XADDR_LO];
    assign act_relu    = instr[ACTIVATE_RELU_HI];
    assign act_out     = instr[ACTIVATE_OUT_HI];
    assign act_rows_m1 = instr[ACTIVATE_ROWS_HI:ACTIVATE_ROWS_LO];
    assign act_dst     = instr[ACTIVATE_DST_HI:ACTIVATE_DST_LO];
    assign act_bias    = instr[ACTIVATE_BIAS_HI:ACTIVATE_BIAS_LO];
    assign act_shift   = instr[ACTIVATE_SHIFT_HI:ACTIVATE_SHIFT_LO];

    wire logic [TAG_W-1:0] wait_tag = instr[WAIT_TAG_HI:WAIT_TAG_LO];

    // ------------------------------------------------- Interlocks and issue
    logic go;       // the current instruction completes this cycle
    logic halt;     // ... and it stops the program
    logic bad_op;

    always_comb begin
        go        = 1'b0;
        halt      = 1'b0;
        bad_op    = 1'b0;
        dma_push  = 1'b0;
        ld_start  = 1'b0;
        mm_start  = 1'b0;
        act_start = 1'b0;

        if (instr_valid) begin
            unique case (op)
                OP_NOP: go = 1'b1;
                OP_DMA_LOAD: begin
                    go       = ld_ready && !dma_full;
                    dma_push = go;
                end
                OP_WAIT: go = dma_done[wait_tag];
                OP_LOAD_W: begin
                    go       = ld_ready && !shadow_busy;
                    ld_start = go;
                end
                OP_MATMUL: begin
                    go       = mm_ready && (!mm_swap || shadow_valid);
                    mm_start = go;
                end
                OP_ACTIVATE: begin
                    act_start = !act_issued && mm_idle && !act_busy;
                    go        = act_issued && !act_busy;
                end
                OP_HALT: begin
                    go   = mm_idle && !ld_busy && !act_busy;
                    halt = go;
                end
                default: begin
                    go     = 1'b1;
                    halt   = 1'b1;
                    bad_op = 1'b1;
                end
            endcase
        end
    end

    // ------------------------------------------------------------------ Fetch
    // The RAM is addressed one instruction ahead whenever the current one
    // completes, so the next is on imem_rdata in the following cycle.
    assign imem_re    = running;
    assign imem_raddr = go ? pc + 1'b1 : pc;

    always_ff @(posedge clk) begin
        if (rst) begin
            running     <= 1'b0;
            done        <= 1'b0;
            error       <= 1'b0;
            pc          <= '0;
            instr_valid <= 1'b0;
            act_issued  <= 1'b0;
        end else if (!running) begin
            if (start) begin
                running     <= 1'b1;
                done        <= 1'b0;
                error       <= 1'b0;
                pc          <= start_pc;
                instr_valid <= 1'b0;
            end
        end else begin
            instr_valid <= 1'b1;
            if (go && !halt) pc <= pc + 1'b1;   // on HALT or a bad opcode, pc stays on it

            if (act_start) act_issued <= 1'b1;
            else if (go)   act_issued <= 1'b0;

            if (halt) begin
                running     <= 1'b0;
                done        <= 1'b1;
                error       <= bad_op;
                instr_valid <= 1'b0;
            end
        end
    end

    // ----------------------------------------------------------------- Shadow
    always_ff @(posedge clk) begin
        if (rst) begin
            shadow_valid <= 1'b0;
            swap_cnt     <= '0;
        end else begin
            if (ld_start) shadow_valid <= 1'b1;

            if (mm_start && mm_swap) begin
                shadow_valid <= 1'b0;
                swap_cnt     <= SWAP_W'(SWAP_HOLD);
            end else if (swap_cnt != '0) begin
                swap_cnt <= swap_cnt - 1'b1;
            end
        end
    end

    // --------------------------------------------------------------- Counters
    wire logic in_wait  = instr_valid && (op == OP_WAIT) && !go;
    wire logic in_wpath = instr_valid && (op == OP_LOAD_W || op == OP_MATMUL);

    always_ff @(posedge clk) begin
        if (rst || (start && !running)) begin
            cyc_total   <= '0;
            cyc_active  <= '0;
            cyc_wstall  <= '0;
            cyc_dmawait <= '0;
            cyc_wload   <= '0;
        end else if (running) begin
            cyc_total <= cyc_total + 1'b1;
            if (mm_feeding)    cyc_active  <= cyc_active + 1'b1;
            else if (in_wait)  cyc_dmawait <= cyc_dmawait + 1'b1;
            else if (in_wpath) cyc_wstall  <= cyc_wstall + 1'b1;
            if (ld_busy)       cyc_wload   <= cyc_wload + 1'b1;
        end
    end

endmodule

`default_nettype wire
