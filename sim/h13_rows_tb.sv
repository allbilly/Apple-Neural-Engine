// Chained row replay. Reference words are consulted only at comparisons.
module h13_rows_tb;
    logic clk, first, last, direct, folded, layernorm;
    logic [1:0] op;
    logic [15:0] x, width, y;
    h13_reduce reducer(.*);
    logic [15:0] src [0:4095], aa [0:4095], bb [0:4095];
    logic [15:0] ref_y [0:4095], extra [0:4095], work [0:4095];
    logic [15:0] scalar, mean, scale, rcp, in_a, in_b, out_s, affine, mul, bias;
    logic [3:0] stage;
    h13_norm_stage pe(.op(stage), .x(in_a), .b(in_b), .y(out_s));
    pe_affine af(.z(in_a), .gain(mul), .bias(bias), .y(affine));
    softmax_rcp reciprocal(.x(y), .y(rcp));
    int mode, w, row, checked;

    task automatic reduce_row(input logic [1:0] operation, input logic fold);
        int padded, index;
        op = operation;
        folded = fold;
        padded = (w+7) & ~7;
        if (fold || w%512 > 256) padded = (w+31) & ~31;
        for (int i=0; i<padded; i++) begin
            index = fold ? (i/8%4)*(w/4)+i/32*8+i%8 : i;
            first = i == 0;
            last = i == padded-1;
            x = i<w ? work[index] : op == 2 ? 16'hfc00 : 0;
            #1; clk = 1; #1; clk = 0;
        end
    endtask

    task automatic compare(input logic [15:0] actual, expected, input int col);
        if (actual !== expected)
            $fatal(1, "mode %d row %d col %d width %d got %h expected %h",
                   mode, row, col, w, actual, expected);
        checked++;
    endtask

    initial begin
        int fd, idx;
        fd = $fopen("build/h13-rows.txt", "r");
        if (fd == 0) $fatal(1, "missing rows");
        direct = 1;
        forever begin
            if ($fscanf(fd, "%d %d %h", mode, w, scalar) != 3) $fatal(1, "short header");
            if (mode == -1) break;
            if (w<=0 || w>4096 || mode<0 || mode>14) $fatal(1, "invalid row");
            if (mode >= 12) begin
                for (int j=0; j<768; j++) work[j] = 0;
                for (int j=0; j<w; j++) begin
                    if ($fscanf(fd, "%d", idx)!=1 || idx<0 || idx>=768) $fatal(1, "index");
                    if ($fscanf(fd, "%h", work[idx])!=1) $fatal(1, "value");
                end
                row++;
                width = 768;
                w = 768;
                layernorm = 0;
                reduce_row(mode == 14 ? 3 : 1, mode == 13);
                compare(mode == 13 && y != 0 ? y ^ 16'h8000 : y, scalar, -1);
                continue;
            end
            width = 16'(w);
            row++;
            layernorm = mode inside {2,5,8,9,10};
            for (int j=0; j<w; j++) begin
                if ($fscanf(fd, "%h %h %h %h %h", src[j], aa[j], bb[j], ref_y[j], extra[j]) != 5)
                    $fatal(1, "short row");
                if (mode == 10 || mode == 11) begin
                    in_a = src[j]; mul = 16'h3c00; bias = aa[j]; #1;
                    src[j] = affine;
                end
                work[j] = src[j];
            end
            if (mode < 2) begin
                reduce_row(mode == 0 ? 1 : 2, 0);
                compare(y, scalar, -1);
                continue;
            end
            if (mode == 11) begin
                for (int j=0; j<w; j++) begin
                    in_a = src[j]; mul = bb[j]; bias = 0; #1;
                    compare(affine, ref_y[j], j);
                end
                continue;
            end
            if (layernorm || mode == 4 || mode == 7) begin
                reduce_row(layernorm ? 1 : 2, layernorm && mode != 10);
                mean = y;
                if (mode == 4) compare(mean, extra[0], -2);
                for (int j=0; j<w; j++) begin
                    stage = 9; in_a = src[j]; in_b = mean; #1;
                    if (mode == 2) compare(out_s, ref_y[j], j);
                    if (!layernorm) begin
                        in_a = out_s; stage = 7; #1;
                    end
                    work[j] = out_s;
                end
            end
            if (mode == 4 || mode == 7) begin
                reduce_row(0, mode == 7 && w inside {128,768,1024});
                if (mode == 4) compare(y, scalar, -1);
                scale = mode == 7 ? rcp : y;
            end else if (mode == 2 || mode == 3) begin
                for (int j=0; j<w; j++) begin
                    stage = 3; in_a = work[j]; #1;
                    work[j] = out_s;
                end
                reduce_row(1, 0);
                compare(y, scalar, -1);
                if (mode == 2) continue;
                stage = 6; in_a = y; in_b = 17; #1;
                stage = 0; in_a = out_s; #1;
                scale = out_s;
            end else begin
                reduce_row(3, layernorm && mode != 10);
                scale = y;
            end
            for (int j=0; j<w; j++) begin
                in_a = mode == 9 ? aa[j] : mode == 3 ? src[j] : work[j];
                stage = mode == 4 ? 4 : w <= 5 ? 8 : 5;
                in_b = scale; #1;
                if (mode == 8) begin
                    in_a = out_s; mul = aa[j]; bias = bb[j]; #1;
                    compare(affine, ref_y[j], j);
                end else compare(out_s, ref_y[j], j);
            end
        end
        if (row != 44379 || checked != 5187794) $fatal(1, "counts %d %d", row, checked);
        $display("H13 chained replay PASS: %d rows, %d checks", row, checked);
        $finish;
    end
endmodule
