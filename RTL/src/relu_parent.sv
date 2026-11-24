`timescale 1ns/1ps
`default_nettype none

// Requantize + ReLU stage for all N columns (tiny-tpu's leaky_relu_parent,
// generated instead of written out twice).
module relu_parent #(
    parameter int N       = 8,
    parameter int IN_W    = 33,
    parameter int OUT_W   = 8,
    parameter int SHIFT_W = 5
)(
    input  wire logic                   clk,
    input  wire logic                   rst,

    input  wire logic                   lr_valid_in,
    input  wire logic [N-1:0][IN_W-1:0] lr_data_in,
    input  wire logic [SHIFT_W-1:0]     lr_shift_in,
    input  wire logic                   lr_relu_in,

    output logic [N-1:0][OUT_W-1:0]     lr_data_out,
    output logic                        lr_valid_out
);

    // Every column reports the same valid; column 0's is passed on.
    logic [N-1:0] valid;
    assign lr_valid_out = valid[0];
    wire logic unused_ok = &{1'b0, valid};

    for (genvar c = 0; c < N; c++) begin : g_col
        relu_child #(.IN_W(IN_W), .OUT_W(OUT_W), .SHIFT_W(SHIFT_W)) column (
            .clk          (clk),
            .rst          (rst),
            .lr_valid_in  (lr_valid_in),
            .lr_data_in   (lr_data_in[c]),
            .lr_shift_in  (lr_shift_in),
            .lr_relu_in   (lr_relu_in),
            .lr_data_out  (lr_data_out[c]),
            .lr_valid_out (valid[c])
        );
    end

endmodule

`default_nettype wire
