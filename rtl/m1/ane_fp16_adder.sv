module ane_fp16_adder #(
    parameter int FRAC_BITS = 10
)(
    input  logic [5+FRAC_BITS:0] a_in,
    input  logic [5+FRAC_BITS:0] b_in,
    output logic [5+FRAC_BITS:0] add_result
);


    logic sign_a, sign_b;
    logic [4:0]  exp_a, exp_b;
    logic [FRAC_BITS-1:0] frac_a, frac_b;

    assign sign_a = a_in[5+FRAC_BITS];
    assign exp_a  = a_in[4+FRAC_BITS:FRAC_BITS];
    assign frac_a = a_in[FRAC_BITS-1:0];

    assign sign_b = b_in[5+FRAC_BITS];
    assign exp_b  = b_in[4+FRAC_BITS:FRAC_BITS];
    assign frac_b = b_in[FRAC_BITS-1:0];
    logic [4:0] exp_larger; 
    logic [4:0] exp_diff;   
    logic       a_is_larger; 

    always_comb begin

        if ({exp_a, frac_a} >= {exp_b, frac_b}) begin
            a_is_larger = 1'b1;

            exp_larger  = exp_a;

            exp_diff    = exp_a - exp_b;
            
        end else begin
            a_is_larger = 1'b0;
            
        
            exp_larger  = exp_b;

            exp_diff    = exp_b - exp_a;
            
        end
    end
// Phase 2: Fraction Alignment
    logic [FRAC_BITS:0] frac_a_full;
    logic [FRAC_BITS:0] frac_b_full;
    logic [FRAC_BITS:0] aligned_frac_a;
    logic [FRAC_BITS:0] aligned_frac_b;

    assign frac_a_full = (exp_a == 5'd0) ? {(FRAC_BITS+1){1'b0}} : {1'b1, frac_a};
    assign frac_b_full = (exp_b == 5'd0) ? {(FRAC_BITS+1){1'b0}} : {1'b1, frac_b};

    always_comb begin
        if (a_is_larger == 1'b1) begin
            // A is larger, so A stays put. B gets shifted right by exp_diff.
            aligned_frac_a = frac_a_full;
            aligned_frac_b = frac_b_full >> exp_diff;
        end else begin
            // B is larger (or equal), so B stays put. A gets shifted right by exp_diff.
            aligned_frac_a = frac_a_full >> exp_diff;
            aligned_frac_b = frac_b_full;
        end
    end


// Phase 3: The Math
    logic [FRAC_BITS+1:0] math_result;
    logic                 final_sign;

    always_comb begin

        if (sign_a == sign_b) begin
       
            math_result = {1'b0, aligned_frac_a} + {1'b0, aligned_frac_b};
            final_sign  = sign_a; 
            
        end else begin

            if (a_is_larger == 1'b1) begin
                math_result = {1'b0, aligned_frac_a} - {1'b0, aligned_frac_b};
                final_sign  = sign_a; 
            end else begin
                math_result = {1'b0, aligned_frac_b} - {1'b0, aligned_frac_a};
                final_sign  = sign_b;
            end
        end
    end



    logic signed [6:0]    final_exp;
    logic [FRAC_BITS-1:0] final_frac;
    logic [FRAC_BITS+1:0] carry_rne;
    logic [4:0]           lzc;

    always_comb begin
        carry_rne  = '0;
        lzc        = '0;
        final_exp  = 7'sd0;
        final_frac = '0;
        if (math_result == '0) begin
            final_exp  = 7'sd0;
            final_frac = '0;
        end else if (math_result[FRAC_BITS+1] == 1'b1) begin
            // Carry-out: round half to even on the shifted-off LSB
            carry_rne = {1'b0, math_result[FRAC_BITS+1:1]} + {{(FRAC_BITS+1){1'b0}}, math_result[0] & math_result[1]};
            if (carry_rne[FRAC_BITS+1] == 1'b1) begin
                final_exp  = $signed({2'b00, exp_larger}) + 7'sd2;
                final_frac = carry_rne[FRAC_BITS:1];
            end else begin
                final_exp  = $signed({2'b00, exp_larger}) + 7'sd1;
                final_frac = carry_rne[FRAC_BITS-1:0];
            end
        end else begin
            // Count leading zeros in math_result[FRAC_BITS:0].  Assign on every
            // iteration so synthesis does not infer a latch from the old break.
            for (int i = 0; i <= FRAC_BITS; i++) begin
                if (math_result[i] == 1'b1) begin
                    lzc = 5'(FRAC_BITS - i);
                end
            end
            final_exp  = $signed({2'b00, exp_larger}) - $signed({2'b00, lzc});
            final_frac = FRAC_BITS'(math_result[FRAC_BITS:0] << lzc);
        end
    end

    // Special cases (§3.6: Inf - Inf -> +0.0) and underflow/overflow clamp
    assign add_result = ((exp_a == 5'd31) && (exp_b == 5'd31) && (sign_a != sign_b)) ? '0 :
                        (exp_a == 5'd31) ? {sign_a, 5'd31, {FRAC_BITS{1'b0}}} :
                        (exp_b == 5'd31) ? {sign_b, 5'd31, {FRAC_BITS{1'b0}}} :
                        ((exp_a == 5'd0) && (exp_b == 5'd0)) ? {sign_a & sign_b, 5'd0, {FRAC_BITS{1'b0}}} :
                        (math_result == '0) ? '0 :
                        (final_exp <= 7'sd0)  ? {final_sign, 5'd0, {FRAC_BITS{1'b0}}} :
                        (final_exp >= 7'sd31) ? {final_sign, 5'd31, {FRAC_BITS{1'b0}}} :
                        {final_sign, final_exp[4:0], final_frac};

endmodule
