module h13_norm_stage_tb;
    logic [3:0] op;
    logic [15:0] x, b, y, expected;
    logic [51:0] vectors [0:1956023];
    h13_norm_stage dut(.*);
    initial begin
        $readmemh("build/norm.hex", vectors);
        for (int i = 0; i < $size(vectors); i++) begin
            {op, x, b, expected} = vectors[i];
            #1;
            if (y !== expected)
                $fatal(1, "word %d op=%d x=%h b=%h got=%h expected=%h", i, op, x, b, y, expected);
        end
        $display("Batch D isolated stages PASS: %d words", $size(vectors));
        $finish;
    end
endmodule
