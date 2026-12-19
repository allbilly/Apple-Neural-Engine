// Measured base-M1 GPT-2 tanh-GELU 6-task chain (gelu_32_3072_forward).
// Matches all 98,304 archived base-M1 hardware output words in [-8, 8].
//   Task 0: t2  = mul_ext_away(x, x)
//   Task 1: t4  = mul_ext_away(mul_ext_away(t2, 0x29b9), x)
//   Task 2: t6  = mul_ext_away(add_fp16_poszero(x, t4), 0x3a62)
//   Task 3: t7  = tanh_lut(t6)  (odd-symmetric [0, 4] 33-knot H13 LUT)
//   Task 4: t8  = add_fp16_poszero(t7, 1.0)
//   Task 5: t10 = mul_ext_away(mul_ext_away(x, 0.5), t8)  (-0.0 -> +0.0)
module gpt2_gelu(
    input  logic [15:0] x,
    output logic [15:0] y
);
    typedef logic signed [71:0] grid48;
    typedef logic [71:0]        ugrid48;
    typedef logic signed [46:0] grid24;

    localparam logic [15:0] TANH_KNOTS [0:32] = '{
        16'h0000, 16'h2ff5, 16'h33d6, 16'h35bc, 16'h3765, 16'h3870, 16'h3915, 16'h39a2,
        16'h3a18, 16'h3a79, 16'h3ac9, 16'h3b0a, 16'h3b3e, 16'h3b67, 16'h3b88, 16'h3ba2,
        16'h3bb6, 16'h3bc6, 16'h3bd3, 16'h3bdd, 16'h3be5, 16'h3beb, 16'h3bef, 16'h3bf3,
        16'h3bf6, 16'h3bf8, 16'h3bfa, 16'h3bfb, 16'h3bfc, 16'h3bfd, 16'h3bfe, 16'h3bfe,
        16'h3bff
    };

    function automatic logic [15:0] mul_ext_away(input logic [15:0] a, input logic [15:0] b);
        logic        sign_r;
        logic [10:0] sig_a, sig_b;
        logic [21:0] product;
        logic [11:0] rounded;
        logic [11:0] sub;
        integer      ea, eb, ep, exp_biased;

        sign_r = a[15] ^ b[15];
        if (a[14:0] == 15'd0 || b[14:0] == 15'd0)
            return {sign_r, 15'd0};

        if (a[14:10] != 5'd0) begin
            ea    = int'(a[14:10]) - 15;
            sig_a = {1'b1, a[9:0]};
        end else begin
            ea    = -14;
            sig_a = {1'b0, a[9:0]};
            for (int i = 0; i < 10; i++)
                if (!sig_a[10]) begin sig_a = sig_a << 1; ea = ea - 1; end
        end

        if (b[14:10] != 5'd0) begin
            eb    = int'(b[14:10]) - 15;
            sig_b = {1'b1, b[9:0]};
        end else begin
            eb    = -14;
            sig_b = {1'b0, b[9:0]};
            for (int i = 0; i < 10; i++)
                if (!sig_b[10]) begin sig_b = sig_b << 1; eb = eb - 1; end
        end

        product = sig_a * sig_b;
        ep      = ea + eb;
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

    function automatic grid24 unpack24(input logic [15:0] v);
        grid24 mag;
        if (v[14:0] == 15'd0) return 47'sd0;
        if (&v[14:10]) return v[15] ? -(47'sd1 <<< 40) : (47'sd1 <<< 40);
        mag = grid24'({|v[14:10], v[9:0]});
        if (|v[14:10]) mag = mag <<< (v[14:10] - 1);
        return v[15] ? -mag : mag;
    endfunction

    function automatic logic [15:0] pack24_poszero(input grid24 v);
        logic [46:0] mag;
        integer shift;
        if (v == 47'sd0) return 16'h0000;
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

    function automatic logic [15:0] add_fp16_poszero(input logic [15:0] a, input logic [15:0] b);
        return pack24_poszero(unpack24(a) + unpack24(b));
    endfunction

    function automatic grid48 unpack48(input logic [15:0] v);
        return grid48'(unpack24(v)) <<< 24;
    endfunction

    function automatic grid48 mul11_grid48(input logic [15:0] a, input logic [15:0] b);
        logic        sign_r;
        logic [10:0] sig_a, sig_b;
        logic [21:0] product;
        logic [11:0] rounded;
        integer      ea, eb, ep, shift48;
        ugrid48      mag;

        if (a[14:0] == 15'd0 || b[14:0] == 15'd0)
            return 72'sd0;
        sign_r = a[15] ^ b[15];

        if (a[14:10] != 5'd0) begin
            ea    = int'(a[14:10]) - 15;
            sig_a = {1'b1, a[9:0]};
        end else begin
            ea    = -14;
            sig_a = {1'b0, a[9:0]};
            for (int i = 0; i < 10; i++)
                if (!sig_a[10]) begin sig_a = sig_a << 1; ea = ea - 1; end
        end

        if (b[14:10] != 5'd0) begin
            eb    = int'(b[14:10]) - 15;
            sig_b = {1'b1, b[9:0]};
        end else begin
            eb    = -14;
            sig_b = {1'b0, b[9:0]};
            for (int i = 0; i < 10; i++)
                if (!sig_b[10]) begin sig_b = sig_b << 1; eb = eb - 1; end
        end

        product = sig_a * sig_b;
        ep      = ea + eb;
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

        shift48 = ep + 38;
        if (shift48 >= 0)
            mag = ugrid48'(rounded) << shift48;
        else if (shift48 > -12)
            mag = ugrid48'(rounded) >> (-shift48);
        else
            mag = 72'd0;
        return sign_r ? -grid48'(mag) : grid48'(mag);
    endfunction

    function automatic logic [15:0] pack48(input grid48 v);
        logic   sign;
        ugrid48 mag;
        integer shift, rshift;
        if (v == 72'sd0)
            return 16'h0000;
        sign  = v[71];
        mag   = sign ? ugrid48'(-v) : ugrid48'(v);
        shift = 0;
        for (int i = 35; i < 70; i++)
            if (mag[i]) shift = i - 34;
        rshift = shift + 24;
        mag    = (mag + (72'd1 << (rshift - 1))) >> rshift;
        if (shift > 29 || (shift == 29 && mag >= 72'd2048))
            return {sign, 15'h7c00};
        return {sign, (15'(shift) << 10) + mag[14:0]};
    endfunction

    function automatic logic [15:0] frac24_to_half(input logic [24:0] f24);
        integer msb;
        logic [24:0] norm;
        if (f24 == 25'd0)
            return 16'h0000;
        if (f24 < 25'd1024)
            return {6'd0, f24[9:0]};
        msb = 0;
        for (int i = 0; i < 25; i++)
            if (f24[i]) msb = i;
        norm = f24 >> (msb - 10);
        return {1'b0, 5'(msb - 9), norm[9:0]};
    endfunction

    function automatic logic [15:0] tanh_lut(input logic [15:0] v);
        logic        sign;
        grid24       ax24;
        logic [28:0] u24;
        logic [4:0]  seg;
        logic [15:0] frac_h, k0, k1, dy, res;
        grid48       delta;

        sign = v[15];
        if (&v[14:10])
            return {sign, 15'h3c00};
        ax24 = unpack24({1'b0, v[14:0]});
        if (ax24 >= (47'sd4 <<< 24))
            return {sign, 15'h3c00};
        // u = |v| * 8.0 in units of 2^-24 (range [0, 32))
        u24    = 29'(ax24 <<< 3);
        seg    = u24[28:24];
        frac_h = frac24_to_half({1'b0, u24[23:0]});
        k0     = TANH_KNOTS[{1'b0, seg}];
        k1     = TANH_KNOTS[{1'b0, seg} + 6'd1];
        dy     = pack24_poszero(unpack24(k1) - unpack24(k0));
        delta  = mul11_grid48(frac_h, dy);
        res    = pack48(unpack48(k0) + delta);
        if (res == 16'h0000)
            return 16'h0000;
        return {sign, res[14:0]};
    endfunction

    logic [15:0] t2, t4, t6, t7, t8, t10;
    always_comb begin
        t2  = mul_ext_away(x, x);
        t4  = mul_ext_away(mul_ext_away(t2, 16'h29b9), x);
        t6  = mul_ext_away(add_fp16_poszero(x, t4), 16'h3a62);
        t7  = tanh_lut(t6);
        t8  = add_fp16_poszero(t7, 16'h3c00);
        t10 = mul_ext_away(mul_ext_away(x, 16'h3800), t8);
        y   = (t10 == 16'h8000) ? 16'h0000 : t10;
    end
endmodule
