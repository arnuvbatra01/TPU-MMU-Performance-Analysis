`timescale 1ns/1ps
`default_nettype none

// ACTIVATE: turn accumulator rows into int8 outputs.
//
// For each row i < rows and column c:
//     y = clip(round_shift(acc[i][c] + bias[c], shift), -128, 127), then ReLU if relu
// The 8 results are packed into one word (byte c = column c) and written to
// AMEM[dst+i], or to OUT[dst+i] if to_out.
//
// The bias block is 4 words at AMEM[bias_addr]: word j holds bias[2j] in its
// low half and bias[2j+1] in its high half.
//
// The datapath is tiny-tpu's bias stage followed by its activation stage
// (bias_parent -> relu_parent); the control around it is new.
//
// Timing, with start in cycle S and row i = 0 .. rows-1:
//   S+1 .. S+4   read the 4 bias words
//   S+2 .. S+5   capture them
//   S+6+i        read ACC[i]; bias stage
//   S+7+i        requantize + ReLU stage
//   S+8+i        write the result
// busy is high from S+1 through the last write, S+7+rows.
module activate
    import tpu_pkg::*;
(
    input  wire logic                           clk,
    input  wire logic                           rst,

    // Command (from the sequencer)
    input  wire logic                           start,
    input  wire logic                           relu,
    input  wire logic                           to_out,
    input  wire logic [ROWS_W-1:0]              rows_m1,
    input  wire logic [AADDR_W-1:0]             dst,
    input  wire logic [AADDR_W-1:0]             bias_addr,
    input  wire logic [4:0]                     shift,
    output logic                                busy,

    // AMEM read port (bias words)
    output logic                                amem_re,
    output logic [AADDR_W-1:0]                  amem_raddr,
    input  wire logic [WORD_W-1:0]              amem_rdata,

    // ACC read port
    output logic [ROWS_W-1:0]                   acc_raddr,
    input  wire logic [ARRAY_N-1:0][ACC_W-1:0]  acc_rdata,

    // Result write: AMEM if !wr_out, OUT if wr_out
    output logic                                wr_en,
    output logic                                wr_out,
    output logic [AADDR_W-1:0]                  wr_addr,
    output logic [WORD_W-1:0]                   wr_data
);

    localparam int N      = ARRAY_N;
    localparam int BIAS_W = $clog2(BIAS_WORDS);

    typedef enum logic [1:0] {S_IDLE, S_BIAS, S_GAP, S_ROWS} state_t;
    state_t state;

    // Latched command
    logic               relu_q, out_q;
    logic [ROWS_W-1:0]  last_q;
    logic [AADDR_W-1:0] dst_q;
    logic [4:0]         shift_q;

    // ------------------------------------------------------------ Bias fetch
    logic [BIAS_W-1:0]       bias_idx;       // word being read
    logic                    cap_valid;      // a bias word is on amem_rdata
    logic [BIAS_W-1:0]       cap_idx;
    logic [AADDR_W-1:0]      bias_ptr;
    logic [N-1:0][ACC_W-1:0] bias_reg;

    assign amem_re    = (state == S_BIAS);
    assign amem_raddr = bias_ptr;

    // ------------------------------------------------------------- Row walk
    logic [ROWS_W-1:0] row;
    wire logic         row_valid = (state == S_ROWS);
    assign acc_raddr = row;

    // Row index and write enable follow the two datapath stages.
    logic              z_valid, y_valid;
    logic [ROWS_W-1:0] z_row, y_row;
    logic [N-1:0][ACC_W:0]     z_data;
    logic [N-1:0][DATA_W-1:0]  y_data;

    bias_parent #(.N(N), .ACC_W(ACC_W)) u_bias (
        .clk               (clk),
        .rst               (rst),
        .bias_scalar_in    (bias_reg),
        .bias_sys_data_in  (acc_rdata),
        .bias_sys_valid_in (row_valid),
        .bias_z_data_out   (z_data),
        .bias_Z_valid_out  (z_valid)
    );

    relu_parent #(.N(N), .IN_W(ACC_W + 1), .OUT_W(DATA_W), .SHIFT_W(5)) u_relu (
        .clk          (clk),
        .rst          (rst),
        .lr_valid_in  (z_valid),
        .lr_data_in   (z_data),
        .lr_shift_in  (shift_q),
        .lr_relu_in   (relu_q),
        .lr_data_out  (y_data),
        .lr_valid_out (y_valid)
    );

    assign wr_en   = y_valid;
    assign wr_out  = out_q;
    assign wr_addr = dst_q + AADDR_W'(y_row);
    assign wr_data = y_data;

    // busy covers the state machine and the two stages behind it.
    assign busy = (state != S_IDLE) || z_valid || y_valid;

    always_ff @(posedge clk) begin
        if (rst) begin
            state     <= S_IDLE;
            cap_valid <= 1'b0;
        end else begin
            cap_valid <= (state == S_BIAS);

            unique case (state)
                S_IDLE: if (start) state <= S_BIAS;
                S_BIAS: if (bias_idx == BIAS_W'(BIAS_WORDS - 1)) state <= S_GAP;
                S_GAP:  state <= S_ROWS;      // the last bias word lands in bias_reg
                S_ROWS: if (row == last_q) state <= S_IDLE;
                default: state <= S_IDLE;
            endcase
        end

        if (start && state == S_IDLE) begin
            relu_q   <= relu;
            out_q    <= to_out;
            last_q   <= rows_m1;
            dst_q    <= dst;
            shift_q  <= shift;
            bias_ptr <= bias_addr;
            bias_idx <= '0;
            row      <= '0;
        end else begin
            if (state == S_BIAS) begin
                bias_ptr <= bias_ptr + 1'b1;
                bias_idx <= bias_idx + 1'b1;
            end
            if (state == S_ROWS) row <= row + 1'b1;
        end

        cap_idx <= bias_idx;
        if (cap_valid) begin
            bias_reg[2*cap_idx]     <= amem_rdata[ACC_W-1:0];
            bias_reg[2*cap_idx + 1] <= amem_rdata[2*ACC_W-1:ACC_W];
        end

        z_row <= row;
        y_row <= z_row;
    end

endmodule

`default_nettype wire
