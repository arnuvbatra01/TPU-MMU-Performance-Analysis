`timescale 1ns/1ps
`default_nettype none

// N x N weight-stationary systolic array.
//
// Rewritten from tiny-tpu's hard-coded 2x2 systolic (RTL/tiny_tpu_ref/systolic.sv)
// with the same wiring pattern: inputs enter on the west edge and move east,
// partial sums move south and leave at the bottom of each column, and the
// switch enters PE(0,0) and spreads east and south as a diagonal wave.
//
// Row r takes input feature r and column c produces output c:
//     sys_data_out[c] = sum over r of sys_data_in[r] * weight[r][c]
//
// The caller must delay row r by r cycles (sys_data_in[r] and sys_valid_in[r]
// together), exactly as tiny-tpu's per-row start signals did. Column c's result
// for a sample whose row 0 entered in cycle T is on sys_data_out[c] in cycle
// T + N + c, flagged by sys_valid_out[c].
//
// Weights load broadside: sys_weight_in carries one tile row (byte c for
// column c) and sys_accept_w[r] writes it into row r's shadow registers.
module systolic #(
    parameter int N      = 8,
    parameter int DATA_W = 8,
    parameter int PSUM_W = 19
)(
    input  wire logic                         clk,
    input  wire logic                         rst,

    // West edge: one value per row
    input  wire logic [N-1:0][DATA_W-1:0]     sys_data_in,
    input  wire logic [N-1:0]                 sys_valid_in,

    // Weight load: one tile row at a time
    input  wire logic [N-1:0][DATA_W-1:0]     sys_weight_in,
    input  wire logic [N-1:0]                 sys_accept_w,

    // Copies shadow weights to active ones, as a wave from the top-left PE
    input  wire logic                         sys_switch_in,

    // South edge: one partial sum per column
    output logic [N-1:0][PSUM_W-1:0]          sys_data_out,
    output logic [N-1:0]                      sys_valid_out
);

    // Outputs of PE(r,c). Each PE's inputs come from its west and north
    // neighbours, or from the array's edge.
    logic [DATA_W-1:0] input_out  [N][N];
    logic              valid_out  [N][N];
    logic              switch_out [N][N];
    logic [PSUM_W-1:0] psum_out   [N][N];

    for (genvar r = 0; r < N; r++) begin : g_row
        for (genvar c = 0; c < N; c++) begin : g_col
            logic [DATA_W-1:0] west_input;
            logic              west_valid;
            logic              west_switch;
            logic [PSUM_W-1:0] north_psum;

            if (c == 0) begin : g_west_edge
                assign west_input = sys_data_in[r];
                assign west_valid = sys_valid_in[r];
                // First column: the switch comes from the PE above
                // (tiny-tpu: pe21 takes pe11's switch_out).
                if (r == 0) begin : g_corner
                    assign west_switch = sys_switch_in;
                end else begin : g_down
                    assign west_switch = switch_out[r-1][0];
                end
            end else begin : g_west_pe
                assign west_input  = input_out[r][c-1];
                assign west_valid  = valid_out[r][c-1];
                assign west_switch = switch_out[r][c-1];
            end

            if (r == 0) begin : g_north_edge
                assign north_psum = '0;
            end else begin : g_north_pe
                assign north_psum = psum_out[r-1][c];
            end

            pe #(.DATA_W(DATA_W), .PSUM_W(PSUM_W)) u_pe (
                .clk            (clk),
                .rst            (rst),
                .pe_psum_in     (north_psum),
                .pe_weight_in   (sys_weight_in[c]),
                .pe_accept_w_in (sys_accept_w[r]),
                .pe_input_in    (west_input),
                .pe_valid_in    (west_valid),
                .pe_switch_in   (west_switch),
                .pe_psum_out    (psum_out[r][c]),
                .pe_input_out   (input_out[r][c]),
                .pe_valid_out   (valid_out[r][c]),
                .pe_switch_out  (switch_out[r][c])
            );
        end
    end

    for (genvar c = 0; c < N; c++) begin : g_out
        assign sys_data_out[c]  = psum_out[N-1][c];
        assign sys_valid_out[c] = valid_out[N-1][c];
    end

endmodule

`default_nettype wire
