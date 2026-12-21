// Exact measured M2 activation tables (8 ops, standalone and fused).
// ROM contents come from silicon/m2_activation.py; see build/m2-act-*.hex.
module m2_activation_table (
    input  logic [15:0] x,
    input  logic [2:0]  op,     // relu, sigmoid, tanh, exp, gelu, silu, softplus, erf
    input  logic        fused,  // after a matmul rather than standalone
    output logic [15:0] y
);
    logic [12:0] directory [0:16383];
    logic [15:0] words [0:308607];
    initial begin
        $readmemh("build/m2-act-index.hex", directory);
        $readmemh("build/m2-act-data.hex", words);
    end

    logic [13:0] page_index;
    logic [12:0] page;
    always_comb begin
        page_index = {fused, op, x[15:6]};
        page = directory[page_index];
        y = words[{page, x[5:0]}];
    end
endmodule
