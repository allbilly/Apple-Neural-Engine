// Measured base-M1 GPT-2 LayerNorm affine datapath: z * gain + bias.
// Scoped to validated layernorm_32_768_forward (finite FP16 inputs).
//   1. p = round_fp16_ties_away(round_11bit_ties_away(z * gain))
//   2. y = round_fp16_ties_away(p + bias)
//   3. Canonicalize -0.0 -> +0.0 on output.
// Exact integer arithmetic in units of 2^-24 (same grid style as sum32.sv).
module pe_affine(
    input  logic [15:0] z,
    input  logic [15:0] gain,
    input  logic [15:0] bias,
    output logic [15:0] y
);
    typedef logic signed [46:0] grid;

    function automatic logic [15:0] mul_ext_away(input logic [15:0] a, input logic [15:0] b);
        logic        sign_r;
        logic [10:0] sig_a, sig_b;
        logic [21:0] product;
        logic [11:0] rounded;
        logic [11:0] sub;
        integer      ea, eb, ep, exp_biased;

        sign_r = a[15] ^ b[15];

        // Finite zero operands -> signed zero product.
        if (a[14:0] == 15'd0 || b[14:0] == 15'd0)
            return {sign_r, 15'd0};

        // Normalize a into [1024, 2047] * 2^(ea - 10)
        if (a[14:10] != 5'd0) begin
            ea    = int'(a[14:10]) - 15;
            sig_a = {1'b1, a[9:0]};
        end else begin
            ea    = -14;
            sig_a = {1'b0, a[9:0]};
            for (int i = 0; i < 10; i++) begin
                if (!sig_a[10]) begin
                    sig_a = sig_a << 1;
                    ea    = ea - 1;
                end
            end
        end

        // Normalize b into [1024, 2047] * 2^(eb - 10)
        if (b[14:10] != 5'd0) begin
            eb    = int'(b[14:10]) - 15;
            sig_b = {1'b1, b[9:0]};
        end else begin
            eb    = -14;
            sig_b = {1'b0, b[9:0]};
            for (int i = 0; i < 10; i++) begin
                if (!sig_b[10]) begin
                    sig_b = sig_b << 1;
                    eb    = eb - 1;
                end
            end
        end

        product = sig_a * sig_b;
        ep      = ea + eb;

        // First rounding: 11 significant bits, ties away from zero.
        if (product[21]) begin
            ep      = ep + 1;
            rounded = {1'b0, product[21:11]} + {11'd0, product[10]};
        end else begin
            rounded = {1'b0, product[20:10]} + {11'd0, product[9]};
        end
        if (rounded[11]) begin
            rounded = rounded >> 1;
            ep      = ep + 1;
        end

        // Second rounding: FP16 subnormal grid, ties away from zero.
        exp_biased = ep + 15;
        if (exp_biased >= 31)
            return {sign_r, 15'h7c00};
        else if (exp_biased < -10)
            return {sign_r, 15'd0};
        else if (exp_biased <= 0) begin
            sub = (rounded >> (-exp_biased)) + 12'd1;
            return {sign_r, 4'd0, sub[11:1]};
        end else
            return {sign_r, exp_biased[4:0], rounded[9:0]};
    endfunction

    function automatic grid unpack_half(input logic [15:0] v);
        grid mag;
        if (v[14:0] == 15'd0) return 47'sd0;
        if (&v[14:10]) return v[15] ? -(47'sd1 <<< 40) : (47'sd1 <<< 40);
        mag = grid'({|v[14:10], v[9:0]});
        if (|v[14:10]) mag = mag <<< (v[14:10] - 1);
        return v[15] ? -mag : mag;
    endfunction

    function automatic logic [15:0] pack_half_poszero(input grid v);
        logic [46:0] mag;
        integer      shift;
        if (v == 47'sd0)
            return 16'h0000;
        mag   = v < 0 ? -v : v;
        shift = 0;
        for (int i = 11; i < 46; i++)
            if (mag[i]) shift = i - 10;
        if (shift > 0)
            mag = (mag + (47'd1 << (shift - 1))) >> shift;
        if (shift > 29 || (shift == 29 && mag >= 2048))
            return {v[46], 15'h7c00};
        return {v[46], (15'(shift) << 10) + mag[14:0]};
    endfunction

    logic [15:0] prod;
    always_comb begin
        prod = mul_ext_away(z, gain);
        y    = pack_half_poszero(unpack_half(prod) + unpack_half(bias));
    end
endmodule
