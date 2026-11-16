module display_num (
    input clk,
    input [1:0] sw,
    input [3:0] num,
    output logic [7:0] seg,
    output [3:0] an
    );
 
    logic [3:0] out [4];
    logic [3:0] nums_valid;
    logic [6:0] disp;


    always_comb begin
        out = {4'd0, 4'd0, 4'd0, 4'd0};
        nums_valid = '0;

        case (sw)
            2'b00: out[0] = num;
            2'b01: out[1] = num;
            2'b10: out[2] = num;
            2'b11: out[3] = num;
        endcase

        case (sw)
            2'b00: nums_valid = 4'd1;
            2'b01: nums_valid = 4'd2;
            2'b10: nums_valid = 4'd4;
            2'b11: nums_valid = 4'd8;
        endcase
    end

    mx4_decoder #(1'b0, 1'b0) decoder(clk, out, nums_valid, disp, an);

    

    assign seg = {1'b0, disp};


endmodule