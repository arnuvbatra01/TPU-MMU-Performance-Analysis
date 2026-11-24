`timescale 1ns/1ps

// Block-design wrapper for the TPU (plain Verilog, because Vivado's "Add
// Module" does not take a SystemVerilog top). It has the same shape as
// examples/counter/dma_display.v, with an AXI4-Lite port added:
//
//   s_axi    AXI4-Lite slave  <- PS M_AXI_GP0 (through AXI Interconnect / SmartConnect)
//   s_axis   AXI-Stream slave <- AXI DMA M_AXIS_MM2S, 64-bit data
//   sw, seg, an               seven-segment display, driven from the DISPLAY register
//   led_running, led_done, led_error
//
// The AXI DMA must be configured with a 64-bit stream (or put an AXI4-Stream
// Data Width Converter in between) and a buffer length register wide enough
// for one whole program's data: at least 16 bits (57,472 bytes), 23 is fine.
//
// Add RTL/src/*.sv plus the display files from examples/counter
// (display_num.sv, mx4_decoder.sv, single_decoder.sv) to the project.
module tpu_top (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 clk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF s_axi:s_axis, ASSOCIATED_RESET aresetn" *)
    input  wire        clk,
    input  wire        aresetn,

    input  wire [7:0]  s_axi_awaddr,
    input  wire        s_axi_awvalid,
    output wire        s_axi_awready,
    input  wire [31:0] s_axi_wdata,
    input  wire [3:0]  s_axi_wstrb,
    input  wire        s_axi_wvalid,
    output wire        s_axi_wready,
    output wire [1:0]  s_axi_bresp,
    output wire        s_axi_bvalid,
    input  wire        s_axi_bready,
    input  wire [7:0]  s_axi_araddr,
    input  wire        s_axi_arvalid,
    output wire        s_axi_arready,
    output wire [31:0] s_axi_rdata,
    output wire [1:0]  s_axi_rresp,
    output wire        s_axi_rvalid,
    input  wire        s_axi_rready,

    input  wire [63:0] s_axis_tdata,
    input  wire [7:0]  s_axis_tkeep,
    input  wire        s_axis_tvalid,
    output wire        s_axis_tready,
    input  wire        s_axis_tlast,

    input  wire [1:0]  sw,
    output wire [7:0]  seg,
    output wire [3:0]  an,
    output wire        led_running,
    output wire        led_done,
    output wire        led_error
);

    wire [3:0] display_digit;

    tpu_axi u_tpu_axi (
        .aclk          (clk),
        .aresetn       (aresetn),
        .s_axi_awaddr  (s_axi_awaddr),
        .s_axi_awvalid (s_axi_awvalid),
        .s_axi_awready (s_axi_awready),
        .s_axi_wdata   (s_axi_wdata),
        .s_axi_wstrb   (s_axi_wstrb),
        .s_axi_wvalid  (s_axi_wvalid),
        .s_axi_wready  (s_axi_wready),
        .s_axi_bresp   (s_axi_bresp),
        .s_axi_bvalid  (s_axi_bvalid),
        .s_axi_bready  (s_axi_bready),
        .s_axi_araddr  (s_axi_araddr),
        .s_axi_arvalid (s_axi_arvalid),
        .s_axi_arready (s_axi_arready),
        .s_axi_rdata   (s_axi_rdata),
        .s_axi_rresp   (s_axi_rresp),
        .s_axi_rvalid  (s_axi_rvalid),
        .s_axi_rready  (s_axi_rready),
        .s_axis_tdata  (s_axis_tdata),
        .s_axis_tvalid (s_axis_tvalid),
        .s_axis_tready (s_axis_tready),
        .running       (led_running),
        .done          (led_done),
        .error         (led_error),
        .display_num   (display_digit)
    );

    display_num u_disp (.clk(clk), .sw(sw), .num(display_digit), .seg(seg), .an(an));

    // TKEEP and TLAST are accepted so the DMA's stream connects cleanly; the
    // sink counts beats itself and uses neither.
    wire unused_ok = &{1'b0, s_axis_tkeep, s_axis_tlast};

endmodule
