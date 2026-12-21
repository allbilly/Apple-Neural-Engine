module m2_activation_tb;
    logic [15:0] x, y;
    logic [2:0] op;
    logic fused;
    logic [15:0] expected [0:1048575];
    m2_activation_table dut(.*);
    initial begin
        $readmemh("build/m2-act-expected.hex", expected);
        for (int i = 0; i < 1048576; i++) begin
            x = i[15:0];
            op = i[18:16];
            fused = i[19];
            #1;
            if (y !== expected[i])
                $fatal(1, "table=%d x=%h got=%h expected=%h", i>>16, x, y, expected[i]);
        end
        $display("M2 activation PASS: 16 tables, 1048576 words");
        $finish;
    end
endmodule
