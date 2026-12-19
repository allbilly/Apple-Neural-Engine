// Numerical reference for axis-2 GPT-2 sums of raw FP16 words.
// Exact integer units of 2^-24. This does not model timing or physical widths.
module sum32(input logic [511:0] x, output logic [15:0] y);
    // 32 * 65536 in grid units needs 46 magnitude bits plus sign.
    typedef logic signed [46:0] grid;
    function automatic grid unpack_half(input logic [15:0] v);
        grid mag;
        if (&v[14:10]) return v[15] ? -(47'sd1 <<< 40) : (47'sd1 <<< 40);
        mag = grid'({|v[14:10], v[9:0]});
        if (|v[14:10]) mag = mag <<< (v[14:10]-1);
        return v[15] ? -mag : mag;
    endfunction

    function automatic logic [15:0] pack_half(input grid v);
        logic [46:0] mag;
        integer shift;
        mag = v < 0 ? -v : v;
        shift = 0;
        for (int i = 11; i < 46; i++)
            if (mag[i]) shift = i-10;
        if (shift > 0)
            mag = (mag + (47'd1 << (shift-1))) >> shift;
        if (shift > 29 || (shift == 29 && mag >= 2048))
            return {v[46], 15'h7c00};
        // Including the implicit leading bit makes rounding carry into exponent.
        return {v[46], (15'(shift) << 10) + mag[14:0]};
    endfunction

    // Round magnitude ties outward, retaining enough range for cancellation.
    function automatic grid rounded_add(input grid lhs, rhs, input integer bits);
        grid s, mag;
        integer shift;
        s = lhs + rhs;
        mag = s < 0 ? -s : s;
        shift = 0;
        for (int i = bits; i < 46; i++)
            if (mag[i]) shift = i-bits+1;
        if (shift > 0)
            mag = ((mag + (47'sd1 <<< (shift-1))) >>> shift) <<< shift;
        return s < 0 ? -mag : mag;
    endfunction

    function automatic grid add_11(input grid lhs, rhs);
        return rounded_add(lhs, rhs, 11);
    endfunction

    grid lane [0:31];
    grid partial [0:3];
    grid a, b, c;
    always_comb begin
        for (int i = 0; i < 32; i++)
            lane[i] = unpack_half(x[i*16 +: 16]);
        for (int i = 0; i < 32; i+=8) begin
            a = add_11(add_11(lane[i], lane[i+1]), lane[i+2]);
            b = add_11(add_11(lane[i+3], lane[i+4]), lane[i+5]);
            c = add_11(lane[i+6], lane[i+7]);
            partial[i/8] = add_11(add_11(a, b), c);
        end
        y = pack_half(rounded_add(rounded_add(partial[0], partial[2], 24),
                                  rounded_add(partial[1], partial[3], 24), 24));
    end
endmodule
