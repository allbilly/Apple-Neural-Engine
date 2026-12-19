
module ane_wide_accum (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        valid_in,
    input  logic        clear,      // 1 = start new dot product (ignore old acc_reg)
    input  logic [31:0] fp32_in,
    output logic        valid_out,
    output logic [31:0] fp32_out
);

    logic [31:0] acc_reg;
    logic [31:0] accum_base;
    logic [31:0] next_sum;

    // When `clear` is asserted on a valid beat, add `fp32_in` to +0.0 instead of `acc_reg`
    assign accum_base = clear ? 32'h0000_0000 : acc_reg;


    logic        sign_a, sign_b, a_is_larger, final_sign;
    logic [7:0]  exp_a, exp_b, exp_larger, exp_diff;
    logic [22:0] frac_a, frac_b, final_frac;
    logic [23:0] frac_a_full, frac_b_full, aligned_frac_a, aligned_frac_b;
    logic [24:0] math_result, carry_rne;
    logic signed [9:0] final_exp;
    logic [4:0]  lzc;

    assign sign_a = accum_base[31];
    assign exp_a  = accum_base[30:23];
    assign frac_a = accum_base[22:0];

    assign sign_b = fp32_in[31];
    assign exp_b  = fp32_in[30:23];
    assign frac_b = fp32_in[22:0];

    assign frac_a_full = (exp_a == 8'd0) ? 24'd0 : {1'b1, frac_a};
    assign frac_b_full = (exp_b == 8'd0) ? 24'd0 : {1'b1, frac_b};

    always_comb begin
        a_is_larger    = 1'b0;
        exp_larger     = 8'd0;
        exp_diff       = 8'd0;
        aligned_frac_a = 24'd0;
        aligned_frac_b = 24'd0;
        math_result    = 25'd0;
        final_sign     = 1'b0;
        carry_rne      = 25'd0;
        lzc            = 5'd0;
        final_exp      = 10'sd0;
        final_frac     = 23'd0;
        next_sum       = 32'd0;

        if ({exp_a, frac_a} >= {exp_b, frac_b}) begin
            a_is_larger    = 1'b1;
            exp_larger     = exp_a;
            exp_diff       = exp_a - exp_b;
            aligned_frac_a = frac_a_full;
            aligned_frac_b = (exp_diff >= 8'd24) ? 24'd0 : (frac_b_full >> exp_diff);
        end else begin
            a_is_larger    = 1'b0;
            exp_larger     = exp_b;
            exp_diff       = exp_b - exp_a;
            aligned_frac_a = (exp_diff >= 8'd24) ? 24'd0 : (frac_a_full >> exp_diff);
            aligned_frac_b = frac_b_full;
        end

        if (sign_a == sign_b) begin
            math_result = {1'b0, aligned_frac_a} + {1'b0, aligned_frac_b};
            final_sign  = sign_a;
        end else if (a_is_larger) begin
            math_result = {1'b0, aligned_frac_a} - {1'b0, aligned_frac_b};
            final_sign  = sign_a;
        end else begin
            math_result = {1'b0, aligned_frac_b} - {1'b0, aligned_frac_a};
            final_sign  = sign_b;
        end

        carry_rne = 25'd0;
        lzc       = 5'd0;
        if (math_result == '0) begin
            final_exp  = 10'sd0;
            final_frac = '0;
        end else if (math_result[24] == 1'b1) begin
            carry_rne = {1'b0, math_result[24:1]} + {24'd0, math_result[0] & math_result[1]};
            if (carry_rne[24] == 1'b1) begin
                final_exp  = $signed({2'b00, exp_larger}) + 10'sd2;
                final_frac = carry_rne[23:1];
            end else begin
                final_exp  = $signed({2'b00, exp_larger}) + 10'sd1;
                final_frac = carry_rne[22:0];
            end
        end else begin
            // Assign on every iteration; the old break inferred a latch/loop.
            for (int i = 0; i <= 23; i++) begin
                if (math_result[i] == 1'b1) begin
                    lzc = 5'(23 - i);
                end
            end
            final_exp  = $signed({2'b00, exp_larger}) - $signed({5'd0, lzc});
            final_frac = 23'(math_result[23:0] << lzc);
        end

        if ((exp_a == 8'd255) && (exp_b == 8'd255) && (sign_a != sign_b)) begin
            next_sum = 32'h0000_0000;                  // §3.6: Inf - Inf -> +0.0
        end else if (exp_a == 8'd255) begin
            next_sum = {sign_a, 8'd255, 23'd0};
        end else if (exp_b == 8'd255) begin
            next_sum = {sign_b, 8'd255, 23'd0};
        end else if ((exp_a == 8'd0) && (exp_b == 8'd0)) begin
            next_sum = {sign_a & sign_b, 31'd0};
        end else if (math_result == '0) begin
            next_sum = 32'h0000_0000;
        end else if (final_exp <= 10'sd0) begin
            next_sum = {final_sign, 31'd0};
        end else if (final_exp >= 10'sd255) begin
            next_sum = {final_sign, 8'd255, 23'd0};
        end else begin
            next_sum = {final_sign, final_exp[7:0], final_frac};
        end
    end


    always_ff @(posedge clk or negedge rst_n) begin
        if(!rst_n)begin
            acc_reg <= 32'h0000_0000;
            valid_out <= 1'b0;
        end
       else if(valid_in)begin
        acc_reg <= next_sum;
        valid_out <= 1'b1;
       end 
        else begin
            
            valid_out <= 1'b0;

        end

    end

    assign fp32_out = acc_reg;

endmodule
