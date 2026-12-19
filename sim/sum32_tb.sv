module sum32_tb;
    logic [511:0] x;
    logic [15:0] y;
    logic [527:0] row;
    integer file, count;
    sum32 dut(.x(x), .y(y));
    task automatic replay(input string path, input integer expected);
        file = $fopen(path, "r");
        if (file == 0) $fatal(1, "missing vectors");
        count = 0;
        while ($fscanf(file, "%h", row) == 1) begin
            x = row[527:16];
            #1;
            if (y !== row[15:0])
                $fatal(1, "case %d RTL=%h M1=%h", count, y, row[15:0]);
            count++;
        end
        $fclose(file);
        if (count != expected) $fatal(1, "incomplete corpus: %d", count);
        $display("M1 axis-2 sum %s: %0d exact", path, count);
    endtask
    initial begin
        replay("build/sum32.hex", 34560);
        replay("build/sum32-extremes.hex", 3840);
        replay("build/sum32-merge.hex", 5376);
        replay("build/sum32-special.hex", 6144);
        replay("build/sum32-cancellation.hex", 3840);
        replay("build/sum32-scratch.hex", 11520);
        replay("build/sum32-softmax-readout.hex", 384);
        $finish;
    end
endmodule
