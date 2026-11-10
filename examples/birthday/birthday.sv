`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 11/06/2026 04:43:45 PM
// Design Name: 
// Module Name: test
// Project Name: 
// Target Devices: 
// Tool Versions: 
// Description: 
// 
// Dependencies: 
// 
// Revision:
// Revision 0.01 - File Created
// Additional Comments:
// 
//////////////////////////////////////////////////////////////////////////////////

module birthday(
    input clk,
    output logic [7:0] seg,
    output [3:0] an
    );
 
    reg [23:0] counter = 24'd0;
    reg divclk = 1'b0;
 
    reg [5:0] seconds = '0;
 
    localparam PERIOD = 6'd9;
 
    /* Clock Divider: 100MHz -> 1Hz */
    always @(posedge clk)
    begin
        if (counter == 24'd4999999 && seconds == PERIOD) begin
            divclk <= ~divclk;
            seconds <= '0;
            counter <= 24'd0;
        end
        else if (counter == 24'd4999999) begin
            seconds <= seconds + 1'b1;
            counter <= 24'd0;
        end
        else begin
            divclk <= divclk;
            counter <= counter + 1'd1;
        end
    end
 
    logic [3:0] div_counter = 0;
    wire x;
    wire y;
    wire z;
 
    assign x = div_counter[2];
    assign y = div_counter[1];
    assign z = div_counter[0];
 
 
    always_ff @(posedge divclk) begin
        div_counter <= div_counter + 1'b1;
    end
 
 
    always_comb begin
        seg[0] = !(!y && !z || x && y);              // a
        seg[1] = !(!y && !z || !x && z || x && !z);  // b
        seg[2] = !(!y && !z || !x && z || x && y);   // c
        seg[3] = !(!y && !z || x && y);              // d
        seg[4] = !(!y && !z || x && y);              // e
        seg[5] = !(!y && !z || x && y);              // f
        seg[6] = !(x && z || !x && y && !z);         // g
        seg[7] = 1'b1;                               // decimal point off
    end
 
    assign an = 4'h0;
 
endmodule