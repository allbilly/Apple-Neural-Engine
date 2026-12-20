// Streaming numerical reference. Folded inputs arrive as four interleaved
// octets per tile. Pad the last tile with zeros (negative infinity for max).
module h13_reduce(
    input logic clk, first, last, direct, folded, layernorm,
    input logic [1:0] op, // sum, mean, max, fused mean-square -> gain
    input logic [15:0] x, width,
    output logic [15:0] y
);
    typedef logic signed [95:0] grid; // 2^-48, including subnormal squares
    logic [15:0] gain_rom [0:2047];
    initial $readmemh("build/h13-gain.hex", gain_rom);

    function automatic grid unpack(input logic [15:0] v);
        grid m;
        m = grid'({|v[14:10], v[9:0]});
        if (&v[14:10] && !direct) m = 1024;
        if (|v[14:10]) m = m <<< (v[14:10]-1);
        return v[15] ? -m : m;
    endfunction

    function automatic int topbit(input grid m);
        int n;
        n = 0;
        for (int i = 64; i > 0; i = i>>1)
            if ((m >> i) != 0) begin
                n += i;
                m = m >> i;
            end
        return n;
    endfunction

    function automatic grid rnd(input grid value, input int bits);
        grid m;
        int shift;
        m = value < 0 ? -value : value;
        shift = topbit(m)-bits+1;
        if (shift > 0)
            m = ((m + (96'sd1 <<< (shift-1))) >>> shift) <<< shift;
        return value < 0 ? -m : m;
    endfunction

    function automatic logic [15:0] pack_half(input grid value);
        grid m;
        int shift;
        m = value < 0 ? -value : value;
        m = (m + (96'sd1 << 23)) >> 24;
        shift = topbit(m)-10;
        if (shift < 0) shift = 0;
        if (shift > 29) return {value[95], 15'h7c00};
        m = m >> shift;
        return {value[95] && |m, (15'(shift) << 10) + m[14:0]};
    endfunction

    function automatic logic [15:0] finish(input grid total);
        grid t, arg, norm, gain;
        int e;
        logic [15:0] word_in;
        t = rnd(op[0] ? total / grid'(width) : total, 11);
        if (op != 3) return pack_half(t);
        arg = rnd(t + (grid'(layernorm ? 168 : 17) <<< 24), 11);
        e = topbit(arg)-48;
        if (e >= 32) return 0;
        norm = arg >> (e+38);
        word_in = gain_rom[{e[0], norm[9:0]}];
        gain = unpack(word_in) <<< (24 - (e >>> 1));
        return pack_half(gain);
    endfunction

    // Each nibble is the number of rounded binary merges triggered by
    // incoming lane i (lane 0 in the low nibble). Derived from triple probes.
    localparam logic [127:0] WIDE = 128'h30110310210110310210110210210110;
    localparam logic [127:0] FOLD = 128'h20410110211021003101102020210110;
    localparam logic [127:0] SMALL = 128'h20210110;
    grid stack [0:7];
    grid even, odd, maximum, patches;
    int depth, position;
    always_ff @(posedge clk) begin
        grid a, b, v, mx, sum;
        int i, lane, sp, merges, size, span;
        logic [127:0] tree;
        i = first ? 0 : position;
        span = folded ? 256 : 512;
        size = folded || int'(width)-(i/512)*512 > 256 ? 32 : 8;
        lane = i % size;
        tree = folded ? FOLD : size == 8 ? SMALL : WIDE;
        merges = int'(tree[lane*4 +: 4]);
        sp = lane == 0 ? 0 : depth;
        a = i % span == 0 ? 0 : even;
        b = i % span == 0 ? 0 : odd;
        sum = first ? 0 : patches;
        v = unpack(x);
        v = op == 3 ? rnd(v*v, 11) : v <<< 24;
        mx = first || v > maximum ? v : maximum;
        maximum <= mx;
        for (int j = 0; j < 4; j++) begin
            if (j < merges) begin
                sp--;
                v = rnd(stack[sp] + v, 11);
            end
        end
        stack[sp] <= v;
        depth <= sp+1;
        if (lane == size-1) begin
            if ((i/size)%2 == 1) b = rnd(b+v, 24);
            else a = rnd(a+v, 24);
        end
        if (last || i%span == span-1)
            sum = rnd(sum + rnd(a+b, 24), 24);
        position <= i+1;
        patches <= sum;
        even <= a;
        odd <= b;
        if (last) y <= finish(op == 2 ? mx : sum);
    end
endmodule
