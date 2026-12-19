
module ane_out_round (
    input  logic [31:0] fp32_in,
    output logic [15:0] fp16_out
);

    // 1. Unpack fp32
    logic        sign_32;
    logic [7:0]  exp_32;
    logic [22:0] frac_32;

    assign sign_32 = fp32_in[31];
    assign exp_32  = fp32_in[30:23];
    assign frac_32 = fp32_in[22:0];

    // 2. Re-bias exponent: fp32 (bias 127) -> fp16 (bias 15), difference = 112
    logic signed [9:0] exp_16_pre;
    assign exp_16_pre = $signed({2'b00, exp_32}) - 10'sd112;

    // 3. Round-Half-to-Even (23-bit frac -> 10-bit frac)
    logic        guard_bit, sticky_bit, round_up;
    logic [11:0] sig_rounded;
    logic signed [9:0] exp_16_final;
    logic [9:0]        frac_16_final;

    assign guard_bit   = frac_32[12];
    assign sticky_bit  = |frac_32[11:0];
    assign round_up    = guard_bit & (sticky_bit | frac_32[13]);
    assign sig_rounded = {1'b0, 1'b1, frac_32[22:13]} + {11'd0, round_up};

    always_comb begin
        if (sig_rounded[11] == 1'b1) begin
            exp_16_final  = exp_16_pre + 10'sd1;
            frac_16_final = sig_rounded[10:1];
        end else begin
            exp_16_final  = exp_16_pre;
            frac_16_final = sig_rounded[9:0];
        end

         if(exp_16_pre <= 10'sd0) begin
            //if number is small, ouput is 0
             fp16_out = {sign_32,15'd0};
         end
         else if(exp_16_final >= 10'sd30) begin
            //output signed infinity
            fp16_out = {sign_32,5'd31,10'd0};

         end
         else begin
            fp16_out = {sign_32, exp_16_final[4:0], frac_16_final};
         end

    end

endmodule

