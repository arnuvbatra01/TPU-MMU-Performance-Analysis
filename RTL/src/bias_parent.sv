`timescale 1ns/1ps
`default_nettype none

// Bias stage for all N columns. tiny-tpu's bias_parent listed two bias_child
// instances by hand; this generates N of them.
module bias_parent #(
    parameter int N     = 8,
    parameter int ACC_W = 32
)(
    input  wire logic                    clk,
    input  wire logic                    rst,

    input  wire logic [N-1:0][ACC_W-1:0] bias_scalar_in,     // one int32 per column
    input  wire logic [N-1:0][ACC_W-1:0] bias_sys_data_in,   // one accumulator row
    input  wire logic                    bias_sys_valid_in,

    output logic [N-1:0][ACC_W:0]        bias_z_data_out,
    output logic                         bias_Z_valid_out
);

    // Every column reports the same valid; column 0's is passed on.
    logic [N-1:0] valid;
    assign bias_Z_valid_out = valid[0];
    wire logic unused_ok = &{1'b0, valid};

    for (genvar c = 0; c < N; c++) begin : g_col
        bias_child #(.ACC_W(ACC_W)) column (
            .clk               (clk),
            .rst               (rst),
            .bias_scalar_in    (bias_scalar_in[c]),
            .bias_sys_data_in  (bias_sys_data_in[c]),
            .bias_sys_valid_in (bias_sys_valid_in),
            .bias_z_data_out   (bias_z_data_out[c]),
            .bias_Z_valid_out  (valid[c])
        );
    end

endmodule

`default_nettype wire
