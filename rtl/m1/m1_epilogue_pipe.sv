// 2-stage registered pipeline wrapping all verified base-M1 elementwise/epilogue RTL units.
//   op 0: pe_square (a)
//   op 1: pe_relu   (a)
//   op 2: pe_sigmoid(a)
//   op 3: pe_affine (a, b, c)
//   op 4: gpt2_gelu (a)
//   op 5: h13_exp2  (a)
// Stage 1 registers inputs + op + valid.
// Stage 2 registers selected combinational result + valid.
// Synchronous active-low reset clears valid registers cleanly.
module m1_epilogue_pipe(
    input  logic        clk,
    input  logic        rst_n,
    input  logic        in_valid,
    input  logic [2:0]  in_op,
    input  logic [15:0] in_a,
    input  logic [15:0] in_b,
    input  logic [15:0] in_c,
    output logic        out_valid,
    output logic [15:0] out_y
);
    logic        s1_valid;
    logic [2:0]  s1_op;
    logic [15:0] s1_a, s1_b, s1_c;

    logic [15:0] y_sq, y_relu, y_sig, y_aff, y_gelu, y_exp2, s1_y;

    pe_square  u_sq  (.x(s1_a), .y(y_sq));
    pe_relu    u_relu(.x(s1_a), .y(y_relu));
    pe_sigmoid u_sig (.x(s1_a), .y(y_sig));
    pe_affine  u_aff (.z(s1_a), .gain(s1_b), .bias(s1_c), .y(y_aff));
    gpt2_gelu  u_gelu(.x(s1_a), .y(y_gelu));
    h13_exp2   u_exp2(.x(s1_a), .y(y_exp2));

    always_comb begin
        unique case (s1_op)
            3'd0: s1_y = y_sq;
            3'd1: s1_y = y_relu;
            3'd2: s1_y = y_sig;
            3'd3: s1_y = y_aff;
            3'd4: s1_y = y_gelu;
            3'd5: s1_y = y_exp2;
            default: s1_y = 16'h0000;
        endcase
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            s1_valid  <= 1'b0;
            s1_op     <= 3'd0;
            s1_a      <= 16'd0;
            s1_b      <= 16'd0;
            s1_c      <= 16'd0;
            out_valid <= 1'b0;
            out_y     <= 16'd0;
        end else begin
            s1_valid <= in_valid;
            if (in_valid) begin
                s1_op <= in_op;
                s1_a  <= in_a;
                s1_b  <= in_b;
                s1_c  <= in_c;
            end
            out_valid <= s1_valid;
            if (s1_valid)
                out_y <= s1_y;
        end
    end
endmodule
