module h13_exp2_tb;
    logic [15:0] x, y;
    logic [15:0] s_in, s_inv, s_e, s_y;
    logic [15:0] expected [0:65535];
    logic [47:0] row;
    integer file, count;

    h13_exp2 dut_exp(.x(x), .y(y));
    h13_exp2 dut_sm_exp(.x(s_in), .y(s_e));
    pe_affine dut_sm_mul(.z(s_e), .gain(s_inv), .bias(16'h0000), .y(s_y));

    initial begin
        $readmemh("build/h13_exp2.hex", expected);
        for (int i = 0; i < 65536; i++) begin
            x = i[15:0];
            #1;
            if (y !== expected[i])
                $fatal(1, "exp2 x=%h RTL=%h expected=%h", x, y, expected[i]);
        end
        $display("M1 H13 exp2 LUT: 65536/65536 exact");

        file = $fopen("build/gpt2_softmax_exp.hex", "r");
        if (file == 0) $fatal(1, "missing vectors: build/gpt2_softmax_exp.hex");
        count = 0;
        while ($fscanf(file, "%h", row) == 1) begin
            s_in  = row[47:32];
            s_inv = row[31:16];
            #1;
            if (s_y !== row[15:0])
                $fatal(1, "softmax case %0d: shifted=%h inv=%h e=%h RTL=%h M1=%h",
                       count, s_in, s_inv, s_e, s_y, row[15:0]);
            count++;
        end
        $fclose(file);
        if (count != 12288) $fatal(1, "incomplete softmax corpus: %0d", count);
        $display("M1 GPT-2 softmax exp2+mul (per-row rcp): %0d/%0d exact", count, count);
        $finish;
    end
endmodule
