`timescale 1ns/1ps
`default_nettype none

// Processing element of the weight-stationary systolic array.
//
// Adapted from tiny-tpu's pe (original kept in RTL/tiny_tpu_ref/PE.sv):
//   - int8 x int8 multiply-accumulate instead of 16-bit Q8.8 fxp_mul/fxp_add.
//     The partial sum is PSUM_W bits, wide enough for a full column, so it
//     cannot overflow and the overflow flag is gone.
//   - The shadow weight is written directly (pe_accept_w_in selects this PE's
//     row) instead of shifting down the column, so pe_weight_out is gone.
//   - pe_enabled is gone (the array is always 8 wide).
//   - Synchronous reset, so the MAC can map onto a DSP48.
//
// Timing: the input, valid and switch move one PE east per cycle; the partial
// sum moves one PE south per cycle. A switch seen in cycle T makes the shadow
// weight active from cycle T+1, so the switch must arrive one cycle before the
// first input that should use the new weight. It may share a cycle with the
// last input of the previous tile.
module pe #(
    parameter int DATA_W = 8,
    parameter int PSUM_W = 19
)(
    input  wire logic clk,
    input  wire logic rst,

    // North wires of PE
    input  wire logic signed [PSUM_W-1:0] pe_psum_in,
    input  wire logic signed [DATA_W-1:0] pe_weight_in,
    input  wire logic                     pe_accept_w_in,

    // West wires of PE
    input  wire logic signed [DATA_W-1:0] pe_input_in,
    input  wire logic                     pe_valid_in,
    input  wire logic                     pe_switch_in,

    // South wires of the PE
    output logic signed [PSUM_W-1:0]      pe_psum_out,

    // East wires of the PE
    output logic signed [DATA_W-1:0]      pe_input_out,
    output logic                          pe_valid_out,
    output logic                          pe_switch_out
);

    logic signed [DATA_W-1:0]   weight_reg_active;
    logic signed [DATA_W-1:0]   weight_reg_inactive;
    logic signed [2*DATA_W-1:0] mult_out;
    logic signed [PSUM_W-1:0]   mac_out;

    assign mult_out = pe_input_in * weight_reg_active;
    assign mac_out  = pe_psum_in + PSUM_W'(mult_out);   // signed cast: sign-extends

    always_ff @(posedge clk) begin
        if (rst) begin
            pe_input_out        <= '0;
            weight_reg_active   <= '0;
            weight_reg_inactive <= '0;
            pe_valid_out        <= 1'b0;
            pe_switch_out       <= 1'b0;
            pe_psum_out         <= '0;
        end else begin
            pe_valid_out  <= pe_valid_in;
            pe_switch_out <= pe_switch_in;

            // Switch active weight to the previously loaded shadow register
            if (pe_switch_in) begin
                weight_reg_active <= weight_reg_inactive;
            end

            if (pe_accept_w_in) begin
                weight_reg_inactive <= pe_weight_in;
            end

            if (pe_valid_in) begin
                pe_input_out <= pe_input_in;
                pe_psum_out  <= mac_out;
            end else begin
                pe_input_out <= '0;
                pe_psum_out  <= '0;
            end
        end
    end

endmodule

`default_nettype wire
