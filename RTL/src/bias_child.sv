`timescale 1ns/1ps
`default_nettype none

// One column of the bias stage: z = accumulator + bias, registered.
//
// Adapted from tiny-tpu's bias_child (RTL/tiny_tpu_ref/bias_child.sv): the
// 16-bit Q8.8 fxp_add becomes a plain integer add of two int32 values. The
// result is one bit wider, so it cannot overflow and the overflow flag is gone.
module bias_child #(
    parameter int ACC_W = 32
)(
    input  wire logic                    clk,
    input  wire logic                    rst,

    input  wire logic signed [ACC_W-1:0] bias_scalar_in,
    input  wire logic signed [ACC_W-1:0] bias_sys_data_in,   // accumulator column
    input  wire logic                    bias_sys_valid_in,

    output logic signed [ACC_W:0]        bias_z_data_out,
    output logic                         bias_Z_valid_out
);

    always_ff @(posedge clk) begin
        if (rst) begin
            bias_Z_valid_out <= 1'b0;
            bias_z_data_out  <= '0;
        end else begin
            bias_Z_valid_out <= bias_sys_valid_in;
            if (bias_sys_valid_in) begin
                bias_z_data_out <= bias_sys_data_in + bias_scalar_in;
            end else begin
                bias_z_data_out <= '0;
            end
        end
    end

endmodule

`default_nettype wire
