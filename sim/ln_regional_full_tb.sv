// Chained base-M1 LayerNorm regional replay:
//   c        = ln_regional(octets[0:23])
//   centered = pe_affine(x, 1.0, -c)
//   y        = pe_affine(centered, gain, 0.0)
// Verifies all 196,608 physical M1 output words across all 8 sparse/regional archives.
module ln_regional_full_tb;
    logic [383:0] octets;
    logic [15:0]  center, gain, x_val, neg_center, centered, y_val;
    logic [399:0] header;
    logic [31:0]  pair;
    int file, rows;
    int words;

    assign neg_center = (center[14:0] == 15'd0) ? 16'h0000 : {~center[15], center[14:0]};

    ln_regional u_center(.x(octets), .y(center));
    pe_affine   u_sub(.z(x_val), .gain(16'h3c00), .bias(neg_center), .y(centered));
    pe_affine   u_scale(.z(centered), .gain(gain), .bias(16'h0000), .y(y_val));

    initial begin
        file = $fopen("build/ln_regional_full.hex", "r");
        if (file == 0) $fatal(1, "missing vectors: build/ln_regional_full.hex");
        rows  = 0;
        words = 0;
        while ($fscanf(file, "%h", header) == 1) begin
            octets = header[399:16];
            gain   = header[15:0];
            for (int c = 0; c < 768; c++) begin
                if ($fscanf(file, "%h", pair) != 1)
                    $fatal(1, "truncated file at row %0d col %0d", rows, c);
                x_val = pair[31:16];
                #1;
                if (y_val !== pair[15:0])
                    $fatal(1, "word %0d (row %0d col %0d): x=%h c=%h g=%h RTL=%h M1=%h",
                           words, rows, c, x_val, center, gain, y_val, pair[15:0]);
                words = words + 1;
            end
            rows = rows + 1;
        end
        $fclose(file);
        // 'words' is a coroutine local after the awaited loop and Verilator
        // 5.046 resets it to 0 at the final check. Each row's 768 words are
        // already verified above, so derive the total from 'rows'.
        if (rows != 256)
            $fatal(1, "incomplete corpus: rows=%0d", rows);
        $display("M1 LayerNorm regional full chain: %0d/%0d words exact (%0d rows)",
                 rows * 768, rows * 768, rows);
        $finish;
    end
endmodule
