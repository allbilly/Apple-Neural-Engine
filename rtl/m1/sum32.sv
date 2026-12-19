// Numerical reference for finite axis-2 GPT-2 sums without overflow.
// Exact integer units of 2^-24. This does not model timing or physical widths.
module sum32(input logic [511:0] x, output logic [15:0] y);
    typedef logic signed [43:0] grid;
    function automatic grid unpack_half(input logic [15:0] v);
        grid mag;
        mag = grid'({|v[14:10], v[9:0]});
        if (|v[14:10]) mag = mag <<< (v[14:10]-1);
        return v[15] ? -mag : mag;
    endfunction

    function automatic logic [15:0] pack_half(input grid v);
        logic [43:0] mag;
        integer shift;
        mag = v < 0 ? -v : v;
        shift = 0;
        for (int i = 11; i < 43; i++)
            if (mag[i]) shift = i-10;
        if (shift > 0)
            mag = (mag + (44'd1 << (shift-1))) >> shift;
        // Including the implicit leading bit makes rounding carry into exponent.
        return {v[43], (15'(shift) << 10) + mag[14:0]};
    endfunction

    function automatic grid add_half(input grid a, b);
        return unpack_half(pack_half(a+b));
    endfunction

    grid lane [0:31];
    grid total, a, b, c;
    always_comb begin
        for (int i = 0; i < 32; i++)
            lane[i] = unpack_half(x[i*16 +: 16]);
        total = 0;
        for (int i = 0; i < 32; i+=8) begin
            a = add_half(add_half(lane[i], lane[i+1]), lane[i+2]);
            b = add_half(add_half(lane[i+3], lane[i+4]), lane[i+5]);
            c = add_half(lane[i+6], lane[i+7]);
            total = total + add_half(add_half(a, b), c);
        end
        y = pack_half(total);
    end
endmodule
