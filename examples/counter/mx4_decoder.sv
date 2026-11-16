module mx4_decoder

 #(
        parameter bit ACTIVE_HIGH  = 1'b1,
        parameter bit SEL_ACTIVE_HIGH = 1'b0
  )
    
  (

    input clk,
    input logic [3:0] nums [4], // e.g.: 1 2 3 4
    input logic [3:0] num_valid, // e.g: 1 1 1 1
    output logic [6:0] digits,
    output logic [3:0] sel

  );

  logic [1:0] counter = '0;
  logic [1:0] counter3 = '0;
  logic [16:0] refresh = '0;   // 100 MHz / 2^17 = 763 Hz per digit, about 190 Hz per frame
  logic [2:0] popcount;

  logic [6:0] dout[4];


  always_ff @(posedge clk) begin
    refresh <= refresh + 1'b1;
    counter <= (refresh == '0) ? counter + 1'b1 : counter;
    counter3 <= (refresh == '0) ? ((counter3 == 2'd2) ? '0 : counter3 + 1'b1) : counter3;
  end


  always_comb begin
    unique case (num_valid)
        4'd0: popcount = '0;
        4'd1, 4'd2, 4'd4, 4'd8 : popcount = 3'd1; 
        4'b11, 4'b110, 4'b1100, 4'b1010, 4'b0101, 4'b1001: popcount = 3'd2;
        4'b111, 4'b1110, 4'b1011, 4'b1101: popcount = 3'd3;
        4'b1111: popcount = 3'd4;
    endcase
  end

    single_decoder #(ACTIVE_HIGH) d0 (
        .num(nums[0]), 
        .digits(dout[0]),
        .a(),
        .b(),
        .c(),
        .d(),
        .e(),
        .f(),
        .g()
        );

    single_decoder #(ACTIVE_HIGH) d1 (
        .num(nums[1]), 
        .digits(dout[1]),
        .a(),
        .b(),
        .c(),
        .d(),
        .e(),
        .f(),
        .g()
        );
    
    single_decoder #(ACTIVE_HIGH) d2 (
        .num(nums[2]), 
        .digits(dout[2]),
        .a(),
        .b(),
        .c(),
        .d(),
        .e(),
        .f(),
        .g()
        );
    
    single_decoder #(ACTIVE_HIGH) d3 (
        .num(nums[3]), 
        .digits(dout[3]),
        .a(),
        .b(),
        .c(),
        .d(),
        .e(),
        .f(),
        .g()
        );



  always_comb begin
    sel = {4{~SEL_ACTIVE_HIGH}};
    digits = {7{~ACTIVE_HIGH}};

    if (popcount == 3'd1 && counter == 4'd0) begin
        sel = num_valid ^ {4{~SEL_ACTIVE_HIGH}};
        if (num_valid == 4'd1) digits = dout[0];
        else if (num_valid == 4'd2) digits = dout[1];
        else if (num_valid == 4'd4) digits = dout[2];
        else if (num_valid == 4'd8) digits = dout[3];
    end

    else if (popcount == 3'd2) begin
        if (counter == 4'd0) begin
            // Digit 1
            if (num_valid[0]) begin sel = 4'd1 ^ {4{~SEL_ACTIVE_HIGH}}; digits = dout[0]; end
            else if (num_valid[1]) begin sel = 4'd2 ^ {4{~SEL_ACTIVE_HIGH}}; digits = dout[1]; end
            else if (num_valid[2]) begin sel = 4'd4 ^ {4{~SEL_ACTIVE_HIGH}}; digits = dout[2]; end
            else if (num_valid[3]) begin sel = 4'd8 ^ {4{~SEL_ACTIVE_HIGH}}; digits = dout[3]; end

        end
        else if (counter == 4'd2) begin
            // Digit 2
            if (num_valid[3]) begin sel = 4'd8 ^ {4{~SEL_ACTIVE_HIGH}}; digits = dout[3]; end
            else if (num_valid[2]) begin sel = 4'd4 ^ {4{~SEL_ACTIVE_HIGH}}; digits = dout[2]; end
            else if (num_valid[1]) begin sel = 4'd2 ^ {4{~SEL_ACTIVE_HIGH}}; digits = dout[1]; end
            else if (num_valid[0]) begin sel = 4'd1 ^ {4{~SEL_ACTIVE_HIGH}}; digits = dout[0]; end
        end
    end

    else if (popcount == 3'd3) begin
        case (counter3)
            2'd0: begin
            // Digit 0
                if (num_valid == 4'b111 || num_valid == 4'b1011 || num_valid == 4'b1101) begin
                    sel = 4'd1 ^ {4{~SEL_ACTIVE_HIGH}};;
                    digits = dout[0];
                end
                else if (num_valid == 4'b1110) begin
                    sel = 4'd2 ^ {4{~SEL_ACTIVE_HIGH}};;
                    digits = dout[1];
                end end
            2'd1: begin
            // Digit 1: 
                if (num_valid == 4'b111 || num_valid == 4'b1011) begin
                    sel = 4'd2 ^ {4{~SEL_ACTIVE_HIGH}};;
                    digits = dout[1];
                end
                else if (num_valid == 4'b1110 || num_valid == 4'b1101) begin
                    sel = 4'd4 ^ {4{~SEL_ACTIVE_HIGH}};;
                    digits = dout[2];
                end
            end

            2'd2: begin
            // Digit 2:
                if (num_valid == 4'b1011 || num_valid == 4'b1110 || num_valid == 4'b1101) begin
                    sel = 4'd8 ^ {4{~SEL_ACTIVE_HIGH}};;
                    digits = dout[3];
                end
                else if (num_valid == 4'b111) begin
                    sel = 4'd4 ^ {4{~SEL_ACTIVE_HIGH}};;
                    digits = dout[2];
                end
            end
            2'd3: begin
            // Default
                sel = '0;
                digits = '0;
            end
            
        endcase
    end

    else if (popcount == 3'd4) begin
        if (counter == 4'd0) begin
            // Digit 0
            sel = 4'd1 ^ {4{~SEL_ACTIVE_HIGH}};
            digits = dout[0];
        end
        else if (counter == 4'd1) begin
            // Digit 2
            sel = 4'd2 ^ {4{~SEL_ACTIVE_HIGH}};
            digits = dout[1];
        end
        else if (counter == 4'd2) begin
            // Digit 3
            sel = 4'd4 ^ {4{~SEL_ACTIVE_HIGH}};
            digits = dout[2];
        end
        else if (counter == 4'd3) begin
            // Digit 4
            sel = 4'd8 ^ {4{~SEL_ACTIVE_HIGH}};
            digits = dout[3];
        end
    end
  end






endmodule