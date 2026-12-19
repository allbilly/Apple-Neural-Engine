// Streaming verification of m1_epilogue_pipe:
//   - Initial synchronous reset clears out_valid
//   - Back-to-back mixed-op streaming of 4,096 real hardware oracle vectors
//   - Seeded random input bubbles with garbage payloads on invalid cycles
//   - Mid-stream synchronous reset pulse and clean recovery
module m1_epilogue_pipe_tb;
    localparam integer N = 4096;

    logic        clk, rst_n, in_valid, out_valid;
    logic [2:0]  in_op;
    logic [15:0] in_a, in_b, in_c, out_y;
    logic [67:0] vecs [0:N-1]; // {op[3:0], a[15:0], b[15:0], c[15:0], exp_y[15:0]}

    m1_epilogue_pipe dut(
        .clk(clk), .rst_n(rst_n),
        .in_valid(in_valid), .in_op(in_op),
        .in_a(in_a), .in_b(in_b), .in_c(in_c),
        .out_valid(out_valid), .out_y(out_y)
    );

    initial clk = 1'b0;
    always #5 clk = ~clk;

    logic        exp_v1, exp_v2;
    logic [15:0] exp_y1, exp_y2;
    integer      sent, checked, bubbles, lfsr;

    task automatic step_and_check(input logic v, input logic [2:0] op,
                                  input logic [15:0] a, input logic [15:0] b,
                                  input logic [15:0] c, input logic [15:0] ey);
        @(negedge clk);
        in_valid = v;
        in_op    = op;
        in_a     = a;
        in_b     = b;
        in_c     = c;
        @(posedge clk);
        #1;
        if (rst_n) begin
            exp_v2 = exp_v1;
            exp_y2 = exp_y1;
            exp_v1 = v;
            exp_y1 = ey;
        end else begin
            exp_v1 = 1'b0;
            exp_v2 = 1'b0;
            exp_y1 = 16'd0;
            exp_y2 = 16'd0;
        end
        if (out_valid !== exp_v2)
            $fatal(1, "valid mismatch: got=%b exp=%b (sent=%0d checked=%0d)",
                   out_valid, exp_v2, sent, checked);
        if (exp_v2) begin
            if (out_y !== exp_y2)
                $fatal(1, "data mismatch at #%0d: got=%h exp=%h", checked, out_y, exp_y2);
            checked++;
        end
    endtask

    initial begin
        $readmemh("build/m1_pipe.hex", vecs);
        rst_n    = 1'b0;
        in_valid = 1'b0;
        in_op    = 3'd0;
        in_a     = 16'hffff;
        in_b     = 16'h5555;
        in_c     = 16'haaaa;
        exp_v1   = 1'b0;
        exp_v2   = 1'b0;
        exp_y1   = 16'd0;
        exp_y2   = 16'd0;
        sent     = 0;
        checked  = 0;
        bubbles  = 0;
        lfsr     = 32'h20261220;

        // 1. Initial reset check
        repeat (4) begin
            step_and_check(1'b0, 3'd0, 16'hffff, 16'h5555, 16'haaaa, 16'd0);
            if (out_valid !== 1'b0) $fatal(1, "out_valid asserted during reset");
        end
        rst_n = 1'b1;

        // 2. Back-to-back streaming for first 2,048 mixed-op oracle vectors
        for (int i = 0; i < 2048; i++) begin
            step_and_check(1'b1, vecs[i][66:64], vecs[i][63:48],
                           vecs[i][47:32], vecs[i][31:16], vecs[i][15:0]);
            sent++;
        end

        // 3. Mid-stream synchronous reset pulse & verify pipeline flushes cleanly
        @(negedge clk);
        rst_n = 1'b0;
        step_and_check(1'b1, 3'd7, 16'hffff, 16'hffff, 16'hffff, 16'd0);
        if (out_valid !== 1'b0) $fatal(1, "mid-stream reset failed to clear out_valid");
        rst_n = 1'b1;

        // 4. Restart with seeded bubbles and garbage payloads on invalid cycles
        sent = 0;
        checked = 0;
        for (int i = 0; i < N; i++) begin
            lfsr = (lfsr >> 1) ^ (-(lfsr & 1) & 32'hd0000001);
            if ((lfsr & 3) == 0) begin
                bubbles++;
                step_and_check(1'b0, 3'd7, 16'hffff, 16'h5555, 16'haaaa, 16'd0);
                i--; // re-send vector on next valid cycle
            end else begin
                step_and_check(1'b1, vecs[i][66:64], vecs[i][63:48],
                               vecs[i][47:32], vecs[i][31:16], vecs[i][15:0]);
                sent++;
            end
        end
        // Drain pipeline
        repeat (3)
            step_and_check(1'b0, 3'd0, 16'h5555, 16'haaaa, 16'hffff, 16'd0);

        if (checked != N)
            $fatal(1, "expected %0d outputs after drain, got %0d", N, checked);
        $display("M1 epilogue pipe: %0d/%0d streamed exact (%0d bubbles, mid-stream reset OK)",
                 checked, N, bubbles);
        $finish;
    end
endmodule
