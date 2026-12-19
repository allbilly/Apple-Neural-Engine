module ln_regional_tb;
    logic [383:0] x;
    logic [15:0]  y;
    logic [399:0] row;
    integer file, count;
    ln_regional dut(.x(x), .y(y));
    initial begin
        file = $fopen("build/ln_regional.hex", "r");
        if (file == 0) $fatal(1, "missing vectors: build/ln_regional.hex");
        count = 0;
        while ($fscanf(file, "%h", row) == 1) begin
            x = row[399:16];
            #1;
            if (y !== row[15:0])
                $fatal(1, "case %0d: RTL=%h expected=%h", count, y, row[15:0]);
            count++;
        end
        $fclose(file);
        if (count != 256) $fatal(1, "incomplete corpus: %0d", count);
        $display("M1 LayerNorm regional tree: %0d/%0d exact", count, count);
        $finish;
    end
endmodule
