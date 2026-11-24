`timescale 1ns/1ps
`default_nettype none

// DMA_LOAD: write an incoming AXI-Stream into WMEM or AMEM.
//
// The ARM starts the transfers (AXI DMA, MM2S); this sink only decides when to
// take the data. Each DMA_LOAD pushes one descriptor {dst, addr, len64, tag}
// into a small queue. s_axis_tready stays low while the queue is empty, so the
// DMA waits for the sequencer. The descriptor at the head takes the next
// len64 * 8 beats (one 64-bit word each); its last beat sets done[tag]. TLAST
// is ignored, so the ARM may send a whole program's data as one transfer or as
// several, as long as the bytes arrive in DMA_LOAD issue order.
//
// throttle = N models a slower DDR: at most one beat every N cycles. START
// (run_start) restarts that spacing and zeroes the byte counter, so a run's
// counters depend only on its program and N, not on the run before it.
//
// Timing: a descriptor pushed in cycle D can take its first beat in D+1. A
// beat in cycle E writes memory at the end of E; done[tag] reads 1 from E+1.
module dma_sink
    import tpu_pkg::*;
(
    input  wire logic               clk,
    input  wire logic               rst,

    // Descriptor push (from the sequencer); done[tag] is cleared by the push
    input  wire logic               push,
    input  wire logic               push_dst,     // DST_WMEM / DST_AMEM
    input  wire logic [WADDR_W-1:0] push_addr,
    input  wire logic [11:0]        push_len64,
    input  wire logic [TAG_W-1:0]   push_tag,
    output logic                    full,
    output logic [N_TAGS-1:0]       done,

    input  wire logic [7:0]         throttle,
    input  wire logic               run_start,    // START accepted this cycle
    output logic [31:0]             ddr_bytes,

    // AXI-Stream from the DMA
    input  wire logic [WORD_W-1:0]  s_axis_tdata,
    input  wire logic               s_axis_tvalid,
    output logic                    s_axis_tready,

    // Memory writes
    input  wire logic               amem_blocked, // ACTIVATE owns the AMEM write port this cycle
    output logic                    wmem_we,
    output logic                    amem_we,
    output logic [WADDR_W-1:0]      mem_waddr,
    output logic [WORD_W-1:0]       mem_wdata
);

    localparam int QW     = $clog2(DMA_QUEUE);
    localparam int BEAT_W = 15;               // len64 (12 bits) * 8 beats

    typedef struct packed {
        logic               dst;
        logic [WADDR_W-1:0] addr;
        logic [11:0]        len64;
        logic [TAG_W-1:0]   tag;
    } desc_t;

    desc_t          queue [DMA_QUEUE];      // DMA_QUEUE is a power of two (rtlgen checks)
    desc_t          push_desc;
    logic [QW-1:0]  head, tail;
    logic [QW:0]    count;
    desc_t          cur;
    logic [BEAT_W-1:0] beat;                  // beats already taken by the head
    logic [7:0]     gap;                      // cycles until the next beat is allowed

    wire logic      have = (count != '0);
    assign push_desc = '{dst: push_dst, addr: push_addr, len64: push_len64, tag: push_tag};
    assign cur  = queue[head];
    assign full = (count == (QW+1)'(DMA_QUEUE));

    wire logic blocked = (cur.dst == DST_AMEM) && amem_blocked;
    assign s_axis_tready = have && (gap == '0) && !blocked;

    wire logic take = s_axis_tvalid && s_axis_tready;
    wire logic last = (beat == {cur.len64, 3'b000} - 1'b1);

    assign wmem_we   = take && (cur.dst == DST_WMEM);
    assign amem_we   = take && (cur.dst == DST_AMEM);
    assign mem_waddr = cur.addr + WADDR_W'(beat);
    assign mem_wdata = s_axis_tdata;

    always_ff @(posedge clk) begin
        if (rst) begin
            head      <= '0;
            tail      <= '0;
            count     <= '0;
            beat      <= '0;
            gap       <= '0;
            done      <= '0;
            ddr_bytes <= '0;
        end else begin
            if (push) begin
                queue[tail]    <= push_desc;
                tail           <= tail + 1'b1;
                done[push_tag] <= 1'b0;
            end

            if (run_start) begin
                gap <= '0;
            end else if (take) begin
                gap <= (throttle > 8'd1) ? throttle - 8'd1 : 8'd0;
            end else if (gap != '0) begin
                gap <= gap - 1'b1;
            end

            if (take) begin
                if (last) begin
                    beat           <= '0;
                    head           <= head + 1'b1;
                    done[cur.tag]  <= 1'b1;
                end else begin
                    beat <= beat + 1'b1;
                end
            end

            count <= count + (QW+1)'(push) - (QW+1)'(take && last);

            if (run_start)    ddr_bytes <= '0;
            else if (take)    ddr_bytes <= ddr_bytes + 32'd8;
        end
    end

endmodule

`default_nettype wire
