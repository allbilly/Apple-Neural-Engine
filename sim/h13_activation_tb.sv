module h13_activation_tb;
    logic [15:0] x, y;
    logic [2:0] op;
    logic fused;
    logic [15:0] expected [0:1703935];
    h13_activation dut(.*);
    initial begin
        $readmemh("build/act-expected.hex", expected);
        for (int i = 0; i < 1703936; i++) begin
            x = i[15:0];
            op = i[20:18];
            fused = i[17] || op == 6;
            #1;
            if (y !== expected[i])
                $fatal(1, "graph=%d x=%h got=%h expected=%h", i>>16, x, y, expected[i]);
        end
        $display("Batch C PASS: 26 graphs, 1703936 words");
        $finish;
    end
endmodule
