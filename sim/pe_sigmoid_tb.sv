module pe_sigmoid_tb;
    logic [15:0] x, y;
    logic [15:0] expected [0:65535];
    pe_sigmoid dut(.x(x), .y(y));
    initial begin
        $readmemh("build/pe_sigmoid.hex", expected);
        for (int i = 0; i < 65536; i++) begin
            x = i[15:0];
            #1;
            if (y !== expected[i])
                $fatal(1, "x=%h RTL=%h M1=%h", x, y, expected[i]);
        end
        $display("M1 Sigmoid: 65536/65536 exact");
        $finish;
    end
endmodule
