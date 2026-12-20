// Numerical reference, one input per clock. Hold controls through last.
// Zero-pad incomplete octets; width is the unpadded divisor.
module h13_reduce(
    input logic clk, first, last, direct, folded,
    input logic [1:0] op, // sum, mean, max
    input logic [15:0] x, width,
    output logic [15:0] y
);
    typedef logic signed [63:0] grid; // units of 2^-24

    function automatic grid unpack(input logic [15:0] v);
        grid m;
        m = grid'({|v[14:10], v[9:0]});
        if (&v[14:10] && !direct) m = 1024;
        if (|v[14:10]) m = m <<< (v[14:10]-1);
        return v[15] ? -m : m;
    endfunction

    function automatic grid rnd(input grid value, input int bits);
        grid m;
        int shift;
        m = value < 0 ? -value : value;
        shift = 0;
        for (int i = bits; i < 63; i++)
            if (m[i]) shift = i-bits+1;
        if (shift > 0)
            m = ((m + (64'sd1 <<< (shift-1))) >>> shift) <<< shift;
        return value < 0 ? -m : m;
    endfunction

    function automatic logic [15:0] pack_half(input grid value);
        grid m;
        int shift;
        m = value < 0 ? -value : value;
        // Keep half a subnormal unit through division for ties away.
        m = (m <<< 1) / (op == 1 ? grid'(width) : 64'sd1);
        shift = 0;
        for (int i = 12; i < 63; i++)
            if (m[i]) shift = i-11;
        m = (m + (64'sd1 <<< shift)) >>> (shift+1);
        if (shift > 29 || (shift == 29 && m >= 2048))
            return {value[63], 15'h7c00};
        return {value[63] && |m, (15'(shift) << 10) + m[14:0]};
    endfunction

    grid partial, group_sum, even, odd, maximum;
    logic [5:0] position;
    always_ff @(posedge clk) begin
        grid a, b, p, g, v, mx;
        int i, lane;
        logic finish_group, finish_tile, parity;
        i = first ? 0 : int'(position);
        lane = folded ? i % 32 : i % 8;
        parity = folded ? i[5] : i[3];
        a = first ? 0 : even;
        b = first ? 0 : odd;
        v = unpack(x);
        mx = first || v > maximum ? v : maximum;
        maximum <= mx;
        g = first ? 0 : group_sum;
        p = rnd((first ? 0 : partial) + v, 11);
        finish_tile = lane == (folded ? 31 : 7);
        if (folded)
            finish_group = lane % 3 == 2 || finish_tile;
        else if (width > 256)
            finish_group = lane == 3 || finish_tile;
        else
            finish_group = lane == 2 || lane == 5 || finish_tile;
        if (finish_group) begin
            g = !folded && width > 256 ? g+p : rnd(g+p, 11);
            p = 0;
        end
        if (finish_tile) begin
            if (parity) b = rnd(b+g, 24);
            else a = rnd(a+g, 24);
            g = 0;
        end
        position <= 6'(i+1);
        partial <= p;
        group_sum <= g;
        even <= a;
        odd <= b;
        if (last) y <= pack_half(op == 2 ? mx : rnd(a+b, 24));
    end
endmodule
