// Time-share scalar units across the 32 lanes. This tests arithmetic, not timing.
module softmax_raw_tb;
    logic [31:0] pair;
    logic [15:0] scaled [0:31];
    logic [15:0] expected [0:31];
    logic [511:0] exps;
    logic [15:0] peak, lane, centered, shifted, exponential, total, inv, product, result;
    integer fd, rows;
    pe_affine scale(.z(pair[31:16]), .gain(16'h3000), .bias(16'h0), .y(product));
    pe_affine subtract(.z(lane), .gain(16'h3c00), .bias(peak ^ 16'h8000), .y(centered));
    pe_affine log2e(.z(centered), .gain(16'h3dc5), .bias(16'h0), .y(shifted));
    h13_exp2 exp2(.x(shifted), .y(exponential));
    sum32 reduce_sum(.x(exps), .y(total));
    softmax_rcp reciprocal(.x(total), .y(inv));
    pe_affine multiply(.z(lane), .gain(inv), .bias(16'h0), .y(result));

    function automatic logic [15:0] ordered(input logic [15:0] v);
        return v[15] ? ~v : v ^ 16'h8000;
    endfunction

    initial begin
        fd = $fopen("build/softmax_raw.hex", "r");
        if (fd == 0) $fatal(1, "missing softmax inputs");
        rows = 0;
        while ($fscanf(fd, "%h", pair) == 1) begin
            peak = 16'hfc00;
            for (int i=0; i<32; i++) begin
                if (i != 0) begin
                    if ($fscanf(fd, "%h", pair) != 1) $fatal(1, "short row");
                end
                #1;
                scaled[i] = product;
                expected[i] = pair[15:0];
                if (ordered(product) > ordered(peak)) peak = product;
            end
            for (int i=0; i<32; i++) begin
                lane = scaled[i];
                #1;
                exps[i*16 +: 16] = exponential;
            end
            #1;
            if (total < 16'h3c00 || total > 16'h5000) $fatal(1, "sum outside ROM domain");
            for (int i=0; i<32; i++) begin
                lane = exps[i*16 +: 16];
                #1;
                if (result !== expected[i])
                    $fatal(1, "row=%0d lane=%0d sum=%h inv=%h got=%h expected=%h",
                           rows, i, total, inv, result, expected[i]);
            end
            rows++;
        end
        $fclose(fd);
        if (rows != 1536) $fatal(1, "unexpected row count %0d", rows);
        $display("M1 GPT-2 raw softmax: %0d/%0d exact, no per-row scale inputs", rows*32, rows*32);
        $finish;
    end
endmodule
