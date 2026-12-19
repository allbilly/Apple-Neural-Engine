module pe_affine_tb;
    logic [15:0] z, gain, bias, y;
    logic [63:0] row;
    integer file, count;
    pe_affine dut(.z(z), .gain(gain), .bias(bias), .y(y));
    task automatic replay(input string path, input integer expected);
        file = $fopen(path, "r");
        if (file == 0) $fatal(1, "missing vectors: %s", path);
        count = 0;
        while ($fscanf(file, "%h", row) == 1) begin
            z    = row[63:48];
            gain = row[47:32];
            bias = row[31:16];
            #1;
            if (y !== row[15:0])
                $fatal(1, "%s case %0d: z=%h g=%h b=%h RTL=%h M1=%h",
                       path, count, z, gain, bias, y, row[15:0]);
            count++;
        end
        $fclose(file);
        if (count != expected) $fatal(1, "incomplete corpus %s: %0d", path, count);
        $display("M1 affine %s: %0d/%0d exact", path, count, expected);
    endtask
    initial begin
        replay("build/pe_affine_discovery.hex", 24576);
        replay("build/pe_affine_holdout.hex", 24576);
        $finish;
    end
endmodule
