// Effective transfer functions. ROM contents derived from standalone C64 only.
module h13_activation(
    input logic [15:0] x,
    input logic [2:0] op, // erf, exp, gelu, silu, softplus, tanh, control
    input logic fused,
    output logic [15:0] y
);
    logic [11:0] directory [0:6143];
    logic [15:0] words [0:200575];
    initial begin
        $readmemh("build/act-index.hex", directory);
        $readmemh("build/act-data.hex", words);
    end

    logic [14:0] step, mag;
    logic [15:0] m, addr;
    logic [11:0] page;
    always_comb begin
        step = 15'd1;
        if (x[14:10] < 9)
            step = 15'd1 << (x[14:10] == 0 ? 8 : 9 - x[14:10]);
        mag = (x[14:0] + (step >> 1)) & -step;
        if (x[14:10] >= 30) mag = 15'h7c00;
        m = {x[15] && |mag, mag};
        addr = fused ? m : x;
        page = directory[{op < 6 ? op : 3'd0, addr[15:6]}];
        y = op == 6 ? m : words[{page, addr[5:0]}];
    end
endmodule
