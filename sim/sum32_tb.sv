module sum32_tb;
    logic [511:0] x;
    logic [15:0] y;
    logic [527:0] row;
    integer file, count;
    sum32 dut(.x(x), .y(y));
    initial begin
        file = $fopen("build/sum32.hex", "r");
        if (file == 0) $fatal(1, "missing vectors");
        count = 0;
        while ($fscanf(file, "%h", row) == 1) begin
            x = row[527:16];
            #1;
            if (y !== row[15:0])
                $fatal(1, "case %d RTL=%h M1=%h", count, y, row[15:0]);
            count++;
        end
        if (count != 34560) $fatal(1, "incomplete corpus: %d", count);
        $display("M1 axis-2 sum: %0d exact", count);
        $finish;
    end
endmodule
