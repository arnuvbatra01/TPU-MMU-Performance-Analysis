module single_decoder

    #(
        parameter bit ACTIVE_HIGH  = 1'b1
    )
    
  (

    input logic [3:0] num,
    output logic [6:0] digits,
    output logic a,
    output logic b,
    output logic c,
    output logic d,
    output logic e,
    output logic f,
    output logic g

  );

  assign a = digits[0];
  assign b = digits[1];
  assign c = digits[2];
  assign d = digits[3];
  assign e = digits[4];
  assign f = digits[5];
  assign g = digits[6];

    always_comb begin
      if (num == 4'h0)
          digits = 7'b0111111;
      else if (num == 4'h1)
          digits = 7'b0000110;
      else if (num == 4'h2)
          digits = 7'b1011011;
      else if (num == 4'h3)
          digits = 7'b1001111;
      else if (num == 4'h4)
          digits = 7'b1100110;
      else if (num == 4'h5)
          digits = 7'b1101101;
      else if (num == 4'h6)
          digits = 7'b1111101;
      else if (num == 4'h7)
          digits = 7'b0000111;
      else if (num == 4'h8)
          digits = 7'b1111111;
      else if (num == 4'h9)
          digits = 7'b1101111;
      else if (num == 4'hA)
          digits = 7'b1110111;
      else if (num == 4'hB)
          digits = 7'b1111100;
      else if (num == 4'hC)
          digits = 7'b0111001;
      else if (num == 4'hD)
          digits = 7'b1011110;
      else if (num == 4'hE)
          digits = 7'b1111001;
      else if (num == 4'hF)
          digits = 7'b1110001;
      else
          digits = 7'b0000000; // Default fallback



        digits = digits ^ {7{(~ACTIVE_HIGH)}};
    end

    
endmodule