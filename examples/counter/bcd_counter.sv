module bcd_counter(
    input clk,
    input sw,
    input rst,
    output [7:0] seg,
    output [3:0] an
    );
 
    reg [23:0] counter = 24'd0;
    reg divclk = 1'b0;

    logic [3:0] out_counter [4] = {4'd0, 4'd0, 4'd0, 4'd0};
    logic [3:0] nums [4];
    logic [3:0] nums_valid;
    wire [6:0] out;

    reg [5:0] seconds = '0;

    localparam PERIOD = 6'd3;

    /* Clock Divider: 100MHz -> 1Hz */
    always @(posedge clk)
    begin
        if (counter == 24'd4999999 && seconds == PERIOD && sw && ~rst) begin
            divclk <= ~divclk;
            seconds <= '0;
            counter <= 24'd0;
        end
        else if (counter == 24'd4999999 && sw && ~rst) begin
            seconds <= seconds + 1'b1;
            counter <= 24'd0;
        end
        else if (sw && ~rst) begin
            divclk <= divclk;
            counter <= counter + 1'd1;
        end
    end

    always @(posedge divclk or posedge rst) begin
        if (rst) begin
            out_counter[0] <= '0;
            out_counter[1] <= '0;
            out_counter[2] <= '0;
            out_counter[3] <= '0;
        end
        else if (out_counter[0] == 4'd9 && out_counter[1] == 4'd9 && out_counter[2] == 4'd9 && out_counter[3] == 4'd9) begin
            out_counter[0] <= '0;
            out_counter[1] <= '0;
            out_counter[2] <= '0;
            out_counter[3] <= '0;
        end
        else if (out_counter[1] == 4'd9 && out_counter[2] == 4'd9 && out_counter[3] == 4'd9) begin
            out_counter[0] <= out_counter[0] + 1'b1;
            out_counter[1] <= '0;
            out_counter[2] <= '0;
            out_counter[3] <= '0;
        end
        else if (out_counter[2] == 4'd9 && out_counter[3] == 4'd9) begin
            out_counter[0] <= out_counter[0];
            out_counter[1] <= out_counter[1] + 1'b1;
            out_counter[2] <= '0;
            out_counter[3] <= '0;
        end
        else if (out_counter[3] == 4'd9) begin
            out_counter[0] <= out_counter[0];
            out_counter[1] <= out_counter[1];
            out_counter[2] <= out_counter[2] + 1'b1;
            out_counter[3] <= '0;
        end
        else out_counter[3] <= out_counter[3] + 1;
    end

    always_comb begin

        if (out_counter[0] == '0 && out_counter[1] == '0 && out_counter[2] == '0)
            nums_valid = 4'b1000;
        else if (out_counter[0] == '0 && out_counter[1] == '0)
            nums_valid = 4'b1100;
        else if (out_counter[0] == '0)
            nums_valid = 4'b1110;
        else nums_valid = 4'b1111;
        
    end

    mx4_decoder #(1'b0, 1'b0) decoder(clk, out_counter, nums_valid, out, an);

    assign seg = {1'b1, out};


endmodule