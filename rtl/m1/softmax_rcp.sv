// Effective GPT-2 softmax reciprocal for positive FP16 denominators in [1,32].
// The ROM is measured at [1,2); exponent transfer is a model, not a gate-level claim.
module softmax_rcp(input logic [15:0] x, output logic [15:0] y);
    logic [15:0] lut [0:1023];
    initial $readmemh("build/softmax_rcp.hex", lut);
    always_comb begin
        y = lut[x[9:0]] - {1'b0, x[14:10] - 5'd15, 10'b0};
    end
endmodule
