module gpt2_gelu_tb;
    logic [15:0] x, y;
    logic [31:0] row;
    integer file, count;
    gpt2_gelu dut(.x(x), .y(y));
    initial begin
        file = $fopen("build/gpt2_gelu.hex", "r");
        if (file == 0) $fatal(1, "missing vectors: build/gpt2_gelu.hex");
        count = 0;
        while ($fscanf(file, "%h", row) == 1) begin
            x = row[31:16];
            #1;
            if (y !== row[15:0])
                $fatal(1, "case %0d: x=%h RTL=%h M1=%h", count, x, y, row[15:0]);
            count++;
        end
        $fclose(file);
        if (count != 98304) $fatal(1, "incomplete corpus: %0d", count);
        $display("M1 GPT-2 tanh-GELU: %0d/%0d exact", count, count);
        $finish;
    end
endmodule
