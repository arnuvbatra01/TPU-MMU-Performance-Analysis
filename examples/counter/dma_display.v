module dma_display (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 clk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF s_axis, ASSOCIATED_RESET aresetn" *)
    input  wire        clk,
    input  wire        aresetn,
    input  wire [31:0] s_axis_tdata,
    input  wire        s_axis_tvalid,
    output wire        s_axis_tready,
    input  wire        s_axis_tlast,
    input  wire [1:0]  sw,
    output wire [7:0]  seg,
    output wire [3:0]  an
);
    reg [3:0] num_q;
    assign s_axis_tready = 1'b1;              // always accept, so the DMA never stalls

    always @(posedge clk)
        if (!aresetn)          num_q <= 4'd0;
        else if (s_axis_tvalid) num_q <= s_axis_tdata[3:0];

    display_num u_disp (.clk(clk), .sw(sw), .num(num_q), .seg(seg), .an(an));
endmodule