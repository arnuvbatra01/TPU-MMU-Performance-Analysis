`timescale 1ns/1ps
`default_nettype none

// One column of the output stage: requantize to int8, then optional ReLU.
//
//     y = clip((z + 2^(shift-1)) >>> shift, -128, 127)     no rounding term if shift = 0
//     y = max(0, y)                                        if relu_en
//
// Adapted from tiny-tpu's leaky_relu_child (RTL/tiny_tpu_ref/leaky_relu_child.sv).
// The leak multiply (fxp_mul) is gone: a negative value becomes 0. The round,
// shift and clip are new, because tiny-tpu stays in Q8.8 and never requantizes.
// This must match golden.round_shift in MNIST/golden.py bit for bit.
module relu_child #(
    parameter int IN_W    = 33,
    parameter int OUT_W   = 8,
    parameter int SHIFT_W = 5
)(
    input  wire logic                   clk,
    input  wire logic                   rst,

    input  wire logic                   lr_valid_in,
    input  wire logic signed [IN_W-1:0] lr_data_in,
    input  wire logic [SHIFT_W-1:0]     lr_shift_in,
    input  wire logic                   lr_relu_in,

    output logic signed [OUT_W-1:0]     lr_data_out,
    output logic                        lr_valid_out
);

    localparam logic signed [IN_W:0] ONE   = (IN_W+1)'(1);
    localparam logic signed [IN_W:0] Y_MAX = (IN_W+1)'((1 << (OUT_W - 1)) - 1);   //  127
    localparam logic signed [IN_W:0] Y_MIN = -(IN_W+1)'(1 << (OUT_W - 1));        // -128

    logic signed [IN_W:0]    round_term, rounded, shifted;
    logic signed [OUT_W-1:0] clipped, activated;

    always_comb begin
        round_term = '0;
        if (lr_shift_in != '0) round_term = ONE << (lr_shift_in - 1'b1);

        rounded = lr_data_in + round_term;
        shifted = rounded >>> lr_shift_in;

        if (shifted > Y_MAX)      clipped = Y_MAX[OUT_W-1:0];
        else if (shifted < Y_MIN) clipped = Y_MIN[OUT_W-1:0];
        else                      clipped = shifted[OUT_W-1:0];

        activated = (lr_relu_in && clipped[OUT_W-1]) ? '0 : clipped;
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            lr_data_out  <= '0;
            lr_valid_out <= 1'b0;
        end else begin
            lr_valid_out <= lr_valid_in;
            if (lr_valid_in) begin
                lr_data_out <= activated;
            end else begin
                lr_data_out <= '0;
            end
        end
    end

endmodule

`default_nettype wire
