`timescale 1ns/1ps
`default_nettype none

// Simple dual-port RAM: one write port, one read port, one clock.
// Read data appears the cycle after the address. Reading an address in the
// cycle it is written returns the old contents. Infers block RAM in Vivado.
module ram_sdp #(
    parameter int WIDTH = 64,
    parameter int DEPTH = 1024,
    localparam int ADDR_W = $clog2(DEPTH)
)(
    input  wire logic              clk,
    input  wire logic              we,
    input  wire logic [ADDR_W-1:0] waddr,
    input  wire logic [WIDTH-1:0]  wdata,
    input  wire logic              re,
    input  wire logic [ADDR_W-1:0] raddr,
    output logic [WIDTH-1:0]       rdata
);

    (* ram_style = "block" *) logic [WIDTH-1:0] mem [DEPTH];

    always_ff @(posedge clk) begin
        if (we) mem[waddr] <= wdata;
        if (re) rdata <= mem[raddr];
    end

endmodule

`default_nettype wire
