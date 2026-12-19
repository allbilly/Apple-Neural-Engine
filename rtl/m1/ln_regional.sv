// Measured base-M1 GPT-2 LayerNorm regional 24-bit reduction tree (Tree 108578).
// Reduces 24 raw FP16 octet values in 3 consecutive 8-octet regions using
// even/odd 24-bit ties-away accumulators, merges (reg0 + reg1) + reg2, then
// divides exactly by 768 and rounds ties-away to FP16.
// Exact integer arithmetic in units of 2^-24.
module ln_regional(
    input  logic [383:0] x,
    output logic [15:0]  y
);
    typedef logic signed [51:0] grid;
    typedef logic [51:0]        ugrid;

    function automatic grid unpack_half(input logic [15:0] v);
        grid mag;
        if (v[14:0] == 15'd0) return 52'sd0;
        if (&v[14:10]) return v[15] ? -(52'sd1 <<< 40) : (52'sd1 <<< 40);
        mag = grid'({|v[14:10], v[9:0]});
        if (|v[14:10]) mag = mag <<< (v[14:10] - 1);
        return v[15] ? -mag : mag;
    endfunction

    // Round magnitude ties outward to `bits` significant bits on 2^-24 grid.
    function automatic grid add_24(input grid lhs, input grid rhs);
        grid  s;
        ugrid mag;
        integer shift;
        s     = lhs + rhs;
        mag   = s < 0 ? ugrid'(-s) : ugrid'(s);
        shift = 0;
        for (int i = 24; i < 51; i++)
            if (mag[i]) shift = i - 23;
        if (shift > 0)
            mag = ((mag + (52'd1 << (shift - 1))) >> shift) << shift;
        return s < 0 ? -grid'(mag) : grid'(mag);
    endfunction

    // Exact round_fp16_ties_away(v / 768) where v is in units of 2^-24.
    function automatic logic [15:0] div768_pack_half(input grid v);
        logic   sign;
        ugrid   mag, q0, r0, q, q0_low, rem, denom_half, rounded;
        integer shift;
        if (v == 52'sd0)
            return 16'h0000;
        sign = v[51];
        mag  = sign ? ugrid'(-v) : ugrid'(v);
        q0   = mag / 52'd768;
        r0   = mag - (q0 * 52'd768);

        shift = 0;
        for (int i = 11; i < 46; i++)
            if (q0[i]) shift = i - 10;

        q = q0 >> shift;
        if (shift == 0) begin
            rem        = r0;
            denom_half = 52'd384;
        end else begin
            q0_low     = q0 & ((52'd1 << shift) - 52'd1);
            rem        = r0 + (q0_low * 52'd768);
            denom_half = 52'd384 << shift;
        end

        rounded = q + ((rem >= denom_half) ? 52'd1 : 52'd0);
        if (shift > 29 || (shift == 29 && rounded >= 52'd2048))
            return {sign, 15'h7c00};
        return {sign, (15'(shift) << 10) + rounded[14:0]};
    endfunction

    grid o   [0:23];
    grid reg_sum [0:2];
    grid even_acc, odd_acc, total;

    always_comb begin
        for (int i = 0; i < 24; i++)
            o[i] = unpack_half(x[i*16 +: 16]);
        for (int r = 0; r < 3; r++) begin
            even_acc   = add_24(add_24(add_24(o[8*r+0], o[8*r+2]), o[8*r+4]), o[8*r+6]);
            odd_acc    = add_24(add_24(add_24(o[8*r+1], o[8*r+3]), o[8*r+5]), o[8*r+7]);
            reg_sum[r] = add_24(even_acc, odd_acc);
        end
        total = add_24(add_24(reg_sum[0], reg_sum[1]), reg_sum[2]);
        y     = div768_pack_half(total);
    end
endmodule
