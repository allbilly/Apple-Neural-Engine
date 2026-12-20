module h13_reduce_tb;
    logic clk, first, last, direct, folded;
    logic layernorm = 0;
    logic [15:0] row_data [0:4095];
    logic [1:0] op;
    logic [15:0] x, width, y, expected;
    h13_reduce dut(.*);
    initial begin
        int fd, padded;
        fd = $fopen("build/h13-reduce.txt", "r");
        if (fd == 0) $fatal(1, "missing reduction vectors");
        for (int row = 0; row < 5072; row++) begin
            if ($fscanf(fd, "%d %d %d %d %h", width, op, direct, folded, expected) != 5)
                $fatal(1, "header row %d", row);
            padded = (int'(width)+7) & ~7;
            if (folded || (int'(width)%512 > 256))
                padded = (int'(width)+31) & ~31;
            for (int j = 0; j < width; j++)
                if ($fscanf(fd, "%h", row_data[j]) != 1) $fatal(1, "short row");
            for (int i = 0; i < padded; i++) begin
                first = i == 0;
                last = i == padded-1;
                if (i < width) begin
                    x = row_data[folded ? (i/8%4)*(int'(width)/4)+i/32*8+i%8 : i];
                end else x = op == 2 ? 16'hfc00 : 0;
                #1; clk = 1; #1; clk = 0;
            end
            if (y !== expected)
                $fatal(1, "row %d width %d got %h expected %h", row, width, y, expected);
        end
        if ($fscanf(fd, "%h", x) == 1) $fatal(1, "extra rows");
        $display("Batch B PASS: 162 graphs, 5072 words");
        $finish;
    end
endmodule
