module ane_fp16_multiplier (
    input  logic [15:0] a_in,
    input  logic [15:0] b_in,

    // The raw, un-normalized outputs
    output logic        sign_out,
    output logic signed [6:0] exp_out,
    output logic [21:0] frac_out,
    output logic [15:0] z_out
);


    assign sign_out = a_in[15] ^ b_in[15];


    assign exp_out = $signed({2'b00, a_in[14:10]}) + $signed({2'b00, b_in[14:10]}) - 7'sd15;
    assign frac_out = {1'b1,a_in[9:0]} * {1'b1,b_in[9:0]};



logic signed [6:0] normalized_exp;
logic signed [6:0] norm_exp_pre;
logic [9:0] normalized_frac;
logic [11:0] rounded_sig;


always_comb begin

        if (frac_out[21] == 1'b1) begin
            norm_exp_pre = exp_out + 7'sd1;
            rounded_sig  = {1'b0, frac_out[21:11]} + {11'd0, frac_out[10] & (|frac_out[9:0] | frac_out[11])};
        end else begin
            norm_exp_pre = exp_out;
            rounded_sig  = {1'b0, frac_out[20:10]} + {11'd0, frac_out[9] & (|frac_out[8:0] | frac_out[10])};
        end
        if (rounded_sig[11] == 1'b1) begin
            normalized_exp  = norm_exp_pre + 7'sd1;
            normalized_frac = rounded_sig[10:1];
        end else begin
            normalized_exp  = norm_exp_pre;
            normalized_frac = rounded_sig[9:0];
        end
end
assign z_out = (((a_in[14:10] == 5'd0) && (b_in[14:10] == 5'd31)) ||
                ((a_in[14:10] == 5'd31) && (b_in[14:10] == 5'd0))) ? 16'h0000 :
               ((a_in[14:10] == 5'd0)  || (b_in[14:10] == 5'd0))  ? {sign_out, 15'd0} :
               ((a_in[14:10] == 5'd31) || (b_in[14:10] == 5'd31)) ? {sign_out, 5'd31, 10'd0} :
               (norm_exp_pre <= 7'sd0)                            ? {sign_out, 15'd0} :
               (normalized_exp >= 7'sd31)                         ? {sign_out, 5'd31, 10'd0} :
               {sign_out, normalized_exp[4:0], normalized_frac};

endmodule
