// Measured base-M1 H13 33-knot 2^x LUT (from softmax_12_32_forward __KERN_0).
// Domain [-25.0, +16.0]: splits x = k + f (k = floor(x), f in [0, 1)),
// interpolates 2^f via 33 knots at step 1/32 (shift=5) using unclamped 11-bit
// ties-away product delta on a 2^-48 integer grid, then scales by 2^k with
// FP16 ties-away rounding (including subnormal rounding for k <= -15).
module h13_exp2(
    input  logic [15:0] x,
    output logic [15:0] y
);
    typedef logic signed [71:0] grid48;
    typedef logic [71:0]        ugrid48;
    typedef logic signed [46:0] grid24;

    localparam logic [15:0] KNOTS [0:32] = '{
        16'h3c00, 16'h3c16, 16'h3c2d, 16'h3c45, 16'h3c5d, 16'h3c75, 16'h3c8e, 16'h3ca8,
        16'h3cc2, 16'h3cdc, 16'h3cf8, 16'h3d14, 16'h3d30, 16'h3d4d, 16'h3d6b, 16'h3d89,
        16'h3da8, 16'h3dc8, 16'h3de8, 16'h3e09, 16'h3e2b, 16'h3e4e, 16'h3e71, 16'h3e95,
        16'h3eba, 16'h3ee0, 16'h3f06, 16'h3f2e, 16'h3f56, 16'h3f7f, 16'h3fa9, 16'h3fd4,
        16'h4000
    };

    function automatic grid24 unpack24(input logic [15:0] v);
        grid24 mag;
        if (v[14:0] == 15'd0) return 47'sd0;
        mag = grid24'({|v[14:10], v[9:0]});
        if (|v[14:10]) mag = mag <<< (v[14:10] - 1);
        return v[15] ? -mag : mag;
    endfunction

    function automatic logic [15:0] pack24(input grid24 v);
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

    function automatic grid48 unpack48(input logic [15:0] v);
        return grid48'(unpack24(v)) <<< 24;
    endfunction

    // Exact round_11bit_ties_away((f24 * 2^-24) * dy) placed onto the 2^-48 integer grid.
    function automatic grid48 mul_frac24_grid48(input logic [23:0] f24, input logic [15:0] b);
        logic        sign_r;
        logic [23:0] sig_a;
        logic [10:0] sig_b;
        logic [34:0] product;
        logic [11:0] rounded;
        integer      ea, eb, ep, msb, shift48;
        ugrid48      mag;

        if (f24 == 24'd0 || b[14:0] == 15'd0)
            return 72'sd0;
        sign_r = b[15];

        // Normalize f24 into [2^23, 2^24 - 1] * 2^(ea - 23)
        msb = 0;
        for (int i = 0; i < 24; i++)
            if (f24[i]) msb = i;
        ea    = msb - 24;
        sig_a = f24 << (23 - msb);

        if (b[14:10] != 5'd0) begin
            eb    = int'(b[14:10]) - 15;
            sig_b = {1'b1, b[9:0]};
        end else begin
            eb    = -14;
            sig_b = {1'b0, b[9:0]};
            for (int i = 0; i < 10; i++)
                if (!sig_b[10]) begin sig_b = sig_b << 1; eb = eb - 1; end
        end

        // product in [2^33, 2^35 - 1] represents value * 2^(ea + eb - 33)
        product = sig_a * sig_b;
        ep      = ea + eb;
        if (product[34]) begin
            ep      = ep + 1;
            rounded = {1'b0, product[34:24]} + {11'd0, product[23]};
        end else begin
            rounded = {1'b0, product[33:23]} + {11'd0, product[22]};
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

    // Scale positive normal FP16 m in [1.0, 2.0] by 2^k, rounding ties-away to FP16.
    function automatic logic [15:0] ldexp_half_away(input logic [15:0] m, input integer k);
        integer      eb;
        logic [11:0] sig, sub;
        eb  = int'(m[14:10]) + k;
        sig = {1'b0, 1'b1, m[9:0]};
        if (eb >= 31)
            return 16'h7c00;
        if (eb >= 1)
            return {1'b0, eb[4:0], m[9:0]};
        if (eb < -10)
            return 16'h0000;
        sub = (sig >> (-eb)) + 12'd1;
        return {5'd0, sub[11:1]};
    endfunction

    grid24       x24;
    integer      k_int;
    logic [23:0] f24;
    logic [28:0] u24;
    logic [4:0]  seg;
    logic [15:0] k0, k1, dy, m_val;
    grid48       delta;

    always_comb begin
        x24    = unpack24(x);
        k_int  = 0;
        f24    = 24'd0;
        u24    = 29'd0;
        seg    = 5'd0;
        k0     = 16'h3c00;
        k1     = 16'h3c00;
        dy     = 16'h0000;
        delta  = 72'sd0;
        m_val  = 16'h3c00;

        if (&x[14:10]) begin
            y = x[15] ? 16'h0000 : 16'h7c00;
        end else if (x24 <= -(47'sd25 <<< 24)) begin
            y = 16'h0000;
        end else if (x24 >= (47'sd16 <<< 24)) begin
            y = 16'h7c00;
        end else begin
            k_int = int'(x24 >>> 24);
            f24   = x24[23:0];
            u24   = {f24, 5'd0};
            seg   = u24[28:24];
            k0    = KNOTS[{1'b0, seg}];
            k1    = KNOTS[{1'b0, seg} + 6'd1];
            dy    = pack24(unpack24(k1) - unpack24(k0));
            delta = mul_frac24_grid48(u24[23:0], dy);
            m_val = pack48(unpack48(k0) + delta);
            y     = ldexp_half_away(m_val, k_int);
        end
    end
endmodule
