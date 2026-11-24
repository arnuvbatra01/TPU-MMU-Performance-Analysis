`timescale 1ns/1ps
`default_nettype none

// MATMUL: stream rows of AMEM through the systolic array and accumulate the
// column sums.
//
//     acc[i][c] = (accum ? acc[i][c] : 0) + sum_r AMEM[xaddr+i].byte[r] * active[r][c]
//
// tiny-tpu has no accumulator because it never tiles a matrix larger than its
// array; here a layer is many tiles, so ACC (int32 [16][8]) sums them.
//
// Pipeline, with start in cycle A and row i = 0 .. rows-1:
//   A+1+i    S1  AMEM read address xaddr+i            (feeding = 1)
//   A+2+i    S2  word on amem_rdata; the swap, if any, enters the array at A+2
//   A+3+i    S3  word registered; byte 0 enters row 0, byte r enters row r at +r
//   A+18+i       all 8 column sums aligned; ACC[i] is written at the end of this cycle
// ready is high when a new start can be taken (idle, or on the last S1 cycle),
// so MATMULs run back to back: the swap for the next tile then travels through
// the array one diagonal behind the previous tile's last row.
// idle is high once nothing is left in the pipeline and ACC is up to date.
module matmul_unit
    import tpu_pkg::*;
(
    input  wire logic                      clk,
    input  wire logic                      rst,

    // Command (from the sequencer)
    input  wire logic                      start,
    input  wire logic                      swap,
    input  wire logic                      accum,
    input  wire logic [ROWS_W-1:0]         rows_m1,
    input  wire logic [AADDR_W-1:0]        xaddr,
    output logic                           ready,
    output logic                           feeding,
    output logic                           idle,

    // AMEM read port
    output logic                           amem_re,
    output logic [AADDR_W-1:0]             amem_raddr,
    input  wire logic [WORD_W-1:0]         amem_rdata,

    // Shadow weight load (from the weight loader)
    input  wire logic [ARRAY_N-1:0]        accept_w,
    input  wire logic [WORD_W-1:0]         weight_row,

    // ACC read port, used by ACTIVATE while this unit is idle
    input  wire logic [ROWS_W-1:0]         acc_raddr,
    output logic [ARRAY_N-1:0][ACC_W-1:0]  acc_rdata
);

    localparam int N = ARRAY_N;
    // Cycles from S3 (row 0 at the array's west edge) to the aligned column sums.
    localparam int ARRAY_LATENCY = 2 * N - 1;
    // Cycles from a row's S1 to the ACC write that uses it.
    localparam int DRAIN = ARRAY_LATENCY + 2;

    // ---------------------------------------------------------------- S1: read
    logic               s1_valid;
    logic [ROWS_W-1:0]  s1_row, s1_last;
    logic [AADDR_W-1:0] s1_addr;
    logic               s1_swap, s1_accum;

    assign feeding    = s1_valid;
    assign ready      = !s1_valid || (s1_row == s1_last);
    assign amem_re    = s1_valid;
    assign amem_raddr = s1_addr;

    always_ff @(posedge clk) begin
        if (rst) begin
            s1_valid <= 1'b0;
            s1_row   <= '0;
            s1_last  <= '0;
            s1_addr  <= '0;
            s1_swap  <= 1'b0;
            s1_accum <= 1'b0;
        end else if (start) begin
            s1_valid <= 1'b1;
            s1_row   <= '0;
            s1_last  <= rows_m1;
            s1_addr  <= xaddr;
            s1_swap  <= swap;
            s1_accum <= accum;
        end else if (s1_valid) begin
            s1_valid <= (s1_row != s1_last);
            s1_row   <= s1_row + 1'b1;
            s1_addr  <= s1_addr + 1'b1;
        end
    end

    // ------------------------------------------------- S2: RAM output, S3: register
    logic              s2_valid, s2_accum, s2_switch;
    logic [ROWS_W-1:0] s2_row;
    logic              s3_valid, s3_accum;
    logic [ROWS_W-1:0] s3_row;
    logic [WORD_W-1:0] s3_word;

    always_ff @(posedge clk) begin
        if (rst) begin
            s2_valid  <= 1'b0;
            s2_switch <= 1'b0;
            s3_valid  <= 1'b0;
        end else begin
            s2_valid  <= s1_valid;
            s2_switch <= s1_valid && (s1_row == '0) && s1_swap;
            s3_valid  <= s2_valid;
        end
        s2_row   <= s1_row;
        s2_accum <= s1_accum;
        s3_row   <= s2_row;
        s3_accum <= s2_accum;
        s3_word  <= amem_rdata;
    end

    // ------------------------------------------------ Skew: row r is r cycles late
    logic [N-1:0][DATA_W-1:0] sys_data_in;
    logic [N-1:0]             sys_valid_in;

    assign sys_data_in[0]  = s3_word[DATA_W-1:0];
    assign sys_valid_in[0] = s3_valid;

    // skew_word[k] is the S3 word k cycles later; row r uses byte r of skew_word[r].
    // (Synthesis drops the bytes that no row taps.)
    logic [WORD_W-1:0] skew_word [1:N-1];
    logic [N-1:1]      skew_valid;

    always_ff @(posedge clk) begin
        skew_word[1] <= s3_word;
        for (int k = 2; k < N; k++) skew_word[k] <= skew_word[k-1];
        if (rst) skew_valid <= '0;
        else     skew_valid <= {skew_valid[N-2:1], s3_valid};
    end

    for (genvar r = 1; r < N; r++) begin : g_skew
        assign sys_data_in[r]  = skew_word[r][r*DATA_W +: DATA_W];
        assign sys_valid_in[r] = skew_valid[r];
    end

    // ---------------------------------------------------------------- The array
    logic [N-1:0][PSUM_W-1:0] sys_data_out;
    logic [N-1:0]             sys_valid_out;

    systolic #(.N(N), .DATA_W(DATA_W), .PSUM_W(PSUM_W)) u_systolic (
        .clk           (clk),
        .rst           (rst),
        .sys_data_in   (sys_data_in),
        .sys_valid_in  (sys_valid_in),
        .sys_weight_in (weight_row),
        .sys_accept_w  (accept_w),
        .sys_switch_in (s2_switch),
        .sys_data_out  (sys_data_out),
        .sys_valid_out (sys_valid_out)
    );

    // --------------------------------- Deskew: column c waits N-1-c more cycles
    logic [N-1:0][PSUM_W-1:0] col_sum;

    // deskew[k] is sys_data_out k cycles later; column c uses deskew[N-1-c].
    logic [N-1:0][PSUM_W-1:0] deskew [1:N-1];

    always_ff @(posedge clk) begin
        deskew[1] <= sys_data_out;
        for (int k = 2; k < N; k++) deskew[k] <= deskew[k-1];
    end

    assign col_sum[N-1] = sys_data_out[N-1];
    for (genvar c = 0; c < N - 1; c++) begin : g_deskew
        assign col_sum[c] = deskew[N-1-c][c];
    end

    // The row index and accum flag ride beside the array.
    logic [ROWS_W:0] side [ARRAY_LATENCY];
    always_ff @(posedge clk) begin
        side[0] <= {s3_accum, s3_row};
        for (int k = 1; k < ARRAY_LATENCY; k++) side[k] <= side[k-1];
    end

    wire logic              acc_we    = sys_valid_out[N-1];
    wire logic [ROWS_W-1:0] acc_wrow  = side[ARRAY_LATENCY-1][ROWS_W-1:0];
    wire logic              acc_accum = side[ARRAY_LATENCY-1][ROWS_W];

    // -------------------------------------------------------------------- ACC
    // One row per word so it maps onto distributed RAM. ACTIVATE reads only
    // while the array is idle, so the two users share the read address.
    logic [N*ACC_W-1:0]             acc_mem [ACC_ROWS];
    logic [N-1:0][ACC_W-1:0]        acc_old, acc_new;
    wire logic [ROWS_W-1:0]         acc_addr = acc_we ? acc_wrow : acc_raddr;

    assign acc_old   = acc_mem[acc_addr];
    assign acc_rdata = acc_old;

    for (genvar c = 0; c < N; c++) begin : g_acc
        wire logic signed [ACC_W-1:0] base = acc_accum ? $signed(acc_old[c]) : '0;
        assign acc_new[c] = base + ACC_W'($signed(col_sum[c]));
    end

    always_ff @(posedge clk) begin
        if (acc_we) acc_mem[acc_wrow] <= acc_new;
    end

    // ------------------------------------------------------------------ Drain
    localparam int DRAIN_W = $clog2(DRAIN + 1);
    logic [DRAIN_W-1:0] drain;

    assign idle = !s1_valid && (drain == '0);

    always_ff @(posedge clk) begin
        if (rst)             drain <= '0;
        else if (s1_valid)   drain <= DRAIN_W'(DRAIN);
        else if (drain != 0) drain <= drain - 1'b1;
    end

`ifndef SYNTHESIS
    // The valid that came through the array must match the side pipeline.
    logic [ARRAY_LATENCY-1:0] v_side;
    always_ff @(posedge clk) begin
        if (rst) v_side <= '0;
        else begin
            v_side <= {v_side[ARRAY_LATENCY-2:0], s3_valid};
            if (v_side[ARRAY_LATENCY-1] != sys_valid_out[N-1])
                $error("matmul_unit: array valid and side pipeline disagree");
        end
    end
`endif

endmodule

`default_nettype wire
