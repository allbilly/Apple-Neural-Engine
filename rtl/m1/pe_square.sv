// Standalone M1 elementwise x*x and (x+0)^2 only. No MAC accumulation.
module pe_square(input logic [15:0] x, output logic [15:0] y);
    logic [10:0] sig_in;
    logic [21:0] product;
    logic [11:0] rounded;
    logic [11:0] sub;
    integer exponent;
    always_comb begin
        sig_in = {1'b1, x[9:0]};
        product = sig_in * sig_in;
        exponent = 2 * int'(x[14:10]) - 15;
        if (product[21]) begin
            exponent = exponent + 1;
            rounded = {1'b0, product[21:11]} + {11'd0, product[10]};
        end else begin
            rounded = {1'b0, product[20:10]} + {11'd0, product[9]};
        end
        if (rounded[11]) begin
            rounded = rounded >> 1;
            exponent = exponent + 1;
        end
        sub = 0;
        if (exponent >= 31)
            y = 16'h7c00;
        else if (exponent < -10)
            y = 0;
        else if (exponent <= 0) begin
            sub = (rounded >> (-exponent)) + 12'd1;
            y = {5'b0, sub[11:1]};
        end else
            y = {1'b0, exponent[4:0], rounded[9:0]};
    end
endmodule
