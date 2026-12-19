// Measured base-M1 standalone FP16 Sigmoid (65,536/65,536 encodings exact).
// Implements Apple H13 33-knot LUT with outward indexing from zero, linear tails,
// and unclamped 11-bit ties-away product delta on an exact 2^-48 integer grid.
module pe_sigmoid(
    input  logic [15:0] x,
    output logic [15:0] y
);
    typedef logic signed [71:0] grid48;
    typedef logic [71:0]        ugrid48;
    typedef logic signed [46:0] grid24;

    localparam logic [15:0] KNOTS [0:32] = '{
        16'h0d7f, 16'h1087, 16'h1377, 16'h1626, 16'h1910, 16'h1c2b, 16'h1eda, 16'h21a0,
        16'h249b, 16'h2781, 16'h2a12, 16'h2cdb, 16'h2fa1, 16'h31d6, 16'h344e, 16'h360a,
        16'h3800, 16'h38fb, 16'h39d9, 16'h3a8a, 16'h3b0c, 16'h3b65, 16'h3b9f, 16'h3bc4,
        16'h3bdb, 16'h3be9, 16'h3bf2, 16'h3bf8, 16'h3bfb, 16'h3bfd, 16'h3bfe, 16'h3bff,
        16'h3bff
    };

    localparam logic [15:0] S_LO = 16'h09ac;
    localparam logic [15:0] B_LO = 16'h170c;
    localparam logic [15:0] S_HI = 16'h163e;
    localparam logic [15:0] B_HI = 16'h3be6;

    // Exact signed 2^-24 integer value of finite FP16.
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

    // Exact signed 2^-48 integer value of finite FP16.
    function automatic grid48 unpack48(input logic [15:0] v);
        return grid48'(unpack24(v)) <<< 24;
    endfunction

    // Unclamped round_11bit_ties_away(a * b) placed onto the 2^-48 integer grid.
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

        // Value is rounded * 2^(ep - 10). In units of 2^-48, shift left by (ep + 38).
        shift48 = ep + 38;
        if (shift48 >= 0)
            mag = ugrid48'(rounded) << shift48;
        else if (shift48 > -12)
            mag = ugrid48'(rounded) >> (-shift48);
        else
            mag = 72'd0;
        return sign_r ? -grid48'(mag) : grid48'(mag);
    endfunction

    // Round signed 2^-48 integer to FP16 ties away from zero.
    function automatic logic [15:0] pack48(input grid48 v);
        logic   sign;
        ugrid48 mag;
        integer shift, rshift;
        if (v == 72'sd0)
            return 16'h0000;
        sign  = v[71];
        mag   = sign ? ugrid48'(-v) : ugrid48'(v);
        shift = 0;
        // FP16 normal threshold: 2^11 units of 2^-24 = bit 35 in units of 2^-48.
        for (int i = 35; i < 70; i++)
            if (mag[i]) shift = i - 34;
        rshift = shift + 24;
        mag    = (mag + (72'd1 << (rshift - 1))) >> rshift;
        if (shift > 29 || (shift == 29 && mag >= 72'd2048))
            return {sign, 15'h7c00};
        return {sign, (15'(shift) << 10) + mag[14:0]};
    endfunction

    // Convert unsigned integer in units of 2^-24 (in [0, 1)) to exact FP16.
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

    grid24       x24;
    logic [27:0] u24;
    logic [3:0]  seg;
    logic [15:0] frac_h, k0, k1, dy;
    grid48       delta;

    always_comb begin
        x24    = unpack24(x);
        u24    = 28'd0;
        seg    = 4'd0;
        frac_h = 16'h0000;
        k0     = 16'h0000;
        k1     = 16'h0000;
        dy     = 16'h0000;
        delta  = 72'sd0;

        if (&x[14:10]) begin
            // Exponent 31 (+inf/+NaN -> 1.0, -inf/-NaN -> 0.0)
            y = x[15] ? 16'h0000 : 16'h3c00;
        end else if (x24 <= unpack24(16'hc8f8)) begin
            // x <= -9.9375
            y = 16'h0000;
        end else if (x24 >= unpack24(16'h4829)) begin
            // x >= +8.3203125
            y = 16'h3c00;
        end else if (x24 <= -(47'sd8 <<< 24)) begin
            // Left linear tail: (-9.9375, -8.0]
            y = pack48(unpack48(B_LO) + mul11_grid48(x, S_LO));
        end else if (x24 >= (47'sd8 <<< 24)) begin
            // Right linear tail: [+8.0, +8.3203125)
            y = pack48(unpack48(B_HI) + mul11_grid48(x, S_HI));
        end else begin
            // Interior (-8.0, +8.0): outward indexing u = |x| * 2.0 in units of 2^-24.
            u24    = 28'(x24 < 0 ? (-x24) <<< 1 : x24 <<< 1);
            seg    = u24[27:24];
            frac_h = frac24_to_half({1'b0, u24[23:0]});
            if (x24 < 0) begin
                k0 = KNOTS[6'd16 - {2'd0, seg}];
                k1 = KNOTS[6'd15 - {2'd0, seg}];
            end else begin
                k0 = KNOTS[6'd16 + {2'd0, seg}];
                k1 = KNOTS[6'd17 + {2'd0, seg}];
            end
            dy    = pack24(unpack24(k1) - unpack24(k0));
            delta = mul11_grid48(frac_h, dy);
            y     = pack48(unpack48(k0) + delta);
        end
    end
endmodule
