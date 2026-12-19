// Measured base-M1 standalone FP16 ReLU (65,536/65,536 encodings exact).
// Negative values (including -0.0, -inf, negative NaNs) return +0.0.
// Positive NaNs (exp=31, frac!=0) and +inf return +inf (0x7c00).
module pe_relu(
    input  logic [15:0] x,
    output logic [15:0] y
);
    always_comb begin
        if (x[15])
            y = 16'h0000;
        else if (&x[14:10])
            y = 16'h7c00;
        else
            y = x;
    end
endmodule
