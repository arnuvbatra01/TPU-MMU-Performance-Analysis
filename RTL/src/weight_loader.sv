`timescale 1ns/1ps
`default_nettype none

// LOAD_W: copy the 8 words of one tile from WMEM into the array's shadow
// weights, one tile row per cycle (word r -> array row r).
//
// Timing, with start in cycle L:
//   L+1 .. L+8   WMEM read addresses waddr .. waddr+7 (busy)
//   L+2 .. L+9   accept_w[r] with word r on weight_row (straight from WMEM)
// ready is high when a new start can be taken: idle, or on the last read.
module weight_loader
    import tpu_pkg::*;
(
    input  wire logic               clk,
    input  wire logic               rst,

    input  wire logic               start,
    input  wire logic [WADDR_W-1:0] waddr,
    output logic                    ready,
    output logic                    busy,

    // WMEM read port
    output logic                    wmem_re,
    output logic [WADDR_W-1:0]      wmem_raddr,
    input  wire logic [WORD_W-1:0]  wmem_rdata,

    // To the systolic array
    output logic [ARRAY_N-1:0]      accept_w,
    output logic [WORD_W-1:0]       weight_row
);

    localparam int ROW_W = $clog2(ARRAY_N);

    logic               rd_active;
    logic [ROW_W-1:0]   rd_row;
    logic [WADDR_W-1:0] rd_addr;
    logic               wr_valid;
    logic [ROW_W-1:0]   wr_row;

    wire logic rd_last = (rd_row == ROW_W'(ARRAY_N - 1));

    assign busy       = rd_active;
    assign ready      = !rd_active || rd_last;
    assign wmem_re    = rd_active;
    assign wmem_raddr = rd_addr;
    assign weight_row = wmem_rdata;

    always_comb begin
        accept_w = '0;
        if (wr_valid) accept_w[wr_row] = 1'b1;
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            rd_active <= 1'b0;
            rd_row    <= '0;
            rd_addr   <= '0;
            wr_valid  <= 1'b0;
            wr_row    <= '0;
        end else begin
            // The word read in this cycle is written to the shadow in the next.
            wr_valid <= rd_active;
            wr_row   <= rd_row;

            if (start) begin
                rd_active <= 1'b1;
                rd_row    <= '0;
                rd_addr   <= waddr;
            end else if (rd_active) begin
                rd_active <= !rd_last;
                rd_row    <= rd_row + 1'b1;
                rd_addr   <= rd_addr + 1'b1;
            end
        end
    end

endmodule

`default_nettype wire
