// Isolated stage model. Inputs are raw words at the measured stage boundaries.
module h13_norm_stage(
    input logic [3:0] op,
    input logic [15:0] x, b,
    output logic [15:0] y
);
    logic [15:0] rom [0:196607];
    initial $readmemh("build/norm-rom.hex", rom);
    logic [15:0] lookup, square, exponential, product, operand, gain, bias;
    logic [1:0] bank;
    assign bank = op == 4 || op == 2 ? 2'd2 : op == 1 ? 2'd1 : 2'd0;
    assign lookup = rom[{bank, op == 4 ? b : x}];
    assign operand = op == 8 && &x[14:10] ? {x[15], 15'h7c00} : x;
    assign gain = op == 4 ? lookup : op == 6 || op == 9 ? 16'h3c00 : b;
    assign bias = op == 9 ? b ^ 16'h8000 : op == 6 ? b : 16'd0;
    pe_square sq(.x(x), .y(square));
    h13_activation act(.x(x), .op(3'd1), .fused(1'b0), .y(exponential));
    pe_affine mul(.z(operand), .gain(gain), .bias(bias), .y(product));
    always_comb case (op)
        0, 1, 2: y = lookup;
        3: y = square;
        7: y = exponential;
        default: y = product;
    endcase
endmodule
