`timescale 1ns/1ps
`default_nettype none

// AXI4-Lite slave in front of the TPU core's register bus.
//
// 32-bit data, 8-bit address (register offsets are in tpu_pkg.sv). Writes are
// whole words: WSTRB is ignored. A write waits for both the address and the
// data, then takes one cycle; a read takes one cycle. Responses are always OKAY.
module tpu_axi
    import tpu_pkg::*;
(
    input  wire logic                  aclk,
    input  wire logic                  aresetn,

    // AXI4-Lite slave
    input  wire logic [REG_ADDR_W-1:0] s_axi_awaddr,
    input  wire logic                  s_axi_awvalid,
    output logic                       s_axi_awready,
    input  wire logic [31:0]           s_axi_wdata,
    input  wire logic [3:0]            s_axi_wstrb,
    input  wire logic                  s_axi_wvalid,
    output logic                       s_axi_wready,
    output logic [1:0]                 s_axi_bresp,
    output logic                       s_axi_bvalid,
    input  wire logic                  s_axi_bready,
    input  wire logic [REG_ADDR_W-1:0] s_axi_araddr,
    input  wire logic                  s_axi_arvalid,
    output logic                       s_axi_arready,
    output logic [31:0]                s_axi_rdata,
    output logic [1:0]                 s_axi_rresp,
    output logic                       s_axi_rvalid,
    input  wire logic                  s_axi_rready,

    // AXI-Stream slave (from the AXI DMA's M_AXIS_MM2S)
    input  wire logic [WORD_W-1:0]     s_axis_tdata,
    input  wire logic                  s_axis_tvalid,
    output logic                       s_axis_tready,

    output logic                       running,
    output logic                       done,
    output logic                       error,
    output logic [3:0]                 display_num
);

    wire logic rst = !aresetn;

    logic [31:0] reg_rdata;

    // Write: pulse AWREADY and WREADY together once both valids are up.
    wire logic wr_fire = s_axi_awvalid && s_axi_awready && s_axi_wvalid && s_axi_wready;
    // Read: pulse ARREADY, then return the data.
    wire logic rd_fire = s_axi_arvalid && s_axi_arready;

    assign s_axi_bresp = 2'b00;
    assign s_axi_rresp = 2'b00;

    always_ff @(posedge aclk) begin
        if (rst) begin
            s_axi_awready <= 1'b0;
            s_axi_wready  <= 1'b0;
            s_axi_bvalid  <= 1'b0;
            s_axi_arready <= 1'b0;
            s_axi_rvalid  <= 1'b0;
            s_axi_rdata   <= '0;
        end else begin
            s_axi_awready <= !s_axi_awready && s_axi_awvalid && s_axi_wvalid && !s_axi_bvalid;
            s_axi_wready  <= !s_axi_wready  && s_axi_awvalid && s_axi_wvalid && !s_axi_bvalid;
            if (wr_fire)           s_axi_bvalid <= 1'b1;
            else if (s_axi_bready) s_axi_bvalid <= 1'b0;

            s_axi_arready <= !s_axi_arready && s_axi_arvalid && !s_axi_rvalid;
            if (rd_fire) begin
                s_axi_rvalid <= 1'b1;
                s_axi_rdata  <= reg_rdata;
            end else if (s_axi_rready) begin
                s_axi_rvalid <= 1'b0;
            end
        end
    end

    tpu u_tpu (
        .clk           (aclk),
        .rst           (rst),
        .reg_we        (wr_fire),
        .reg_waddr     (s_axi_awaddr),
        .reg_wdata     (s_axi_wdata),
        .reg_raddr     (s_axi_araddr),
        .reg_rdata     (reg_rdata),
        .s_axis_tdata  (s_axis_tdata),
        .s_axis_tvalid (s_axis_tvalid),
        .s_axis_tready (s_axis_tready),
        .running       (running),
        .done          (done),
        .error         (error),
        .display_num   (display_num)
    );

    // WSTRB is accepted but not used (whole-word writes only).
    wire logic unused_ok = &{1'b0, s_axi_wstrb};

endmodule

`default_nettype wire
