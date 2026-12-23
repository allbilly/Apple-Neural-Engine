// Four-state check of mac_engine's sticky rejection of unsupported encodings.
`timescale 1ns/1ps
module tb_mac_config;
    logic clk = 0, rst_n = 0;
    always #10 clk = ~clk;

    logic valid_in = 0, in_last = 0, ready_in;
    logic [63:0] x_in = 0, w_fp16_in = 0;
    logic [15:0] w_nibble_in = 0;
    logic [3:0] sparse_mask_in = 4'hf;
    logic [1:0] weight_fmt = 0, act_mode = 0;
    logic [15:0] lut [0:15];
    logic [15:0] gain_in = 16'h3c00, bias_in = 0, lut_scale = 16'h3c00, lut_offset = 0;
    logic [15:0] knots [0:32];
    logic [15:0] mac_result;
    logic mac_valid, mac_last, cfg_error;

    mac_engine dut (
        .clk, .rst_n, .valid_in, .ready_in, .in_last,
        .x_in, .w_fp16_in, .w_nibble_in, .sparse_mask_in, .weight_fmt, .lut,
        .gain_in, .bias_in, .act_mode, .lut_scale, .lut_offset, .knots,
        .mac_result, .mac_valid, .mac_last, .cfg_error
    );

    task automatic beat(input [1:0] fmt, input [1:0] act, input [3:0] mask = 4'hf);
        weight_fmt = fmt; act_mode = act; sparse_mask_in = mask;
        @(negedge clk);
        valid_in = 1; in_last = 1;
        @(posedge clk);
        while (!ready_in) @(posedge clk);
        @(negedge clk);
        valid_in = 0; in_last = 0;
        repeat (2) @(posedge clk);
    endtask

    always @(negedge clk)
        if (cfg_error && (mac_valid !== 0 || mac_last !== 0))
            $fatal(1, "rejected input produced output");

    initial begin
        for (int i = 0; i < 16; i++) lut[i] = 0;
        for (int i = 0; i < 33; i++) knots[i] = 0;
        repeat (3) @(posedge clk);
        rst_n = 1;
        @(negedge clk);

        if (cfg_error !== 1'b0) $fatal(1, "error set after reset");

        beat(2'd0, 2'd0);
        if (cfg_error !== 1'b0) $fatal(1, "valid config rejected");

        beat(2'd3, 2'd0);
        if (cfg_error !== 1'b1) $fatal(1, "bad weight_fmt not rejected");

        // The rejection is sticky even after a following valid beat.
        beat(2'd0, 2'd0);
        if (cfg_error !== 1'b1) $fatal(1, "error not sticky");

        rst_n = 0; @(negedge clk); rst_n = 1;
        if (cfg_error !== 1'b0) $fatal(1, "reset did not clear error");

        beat(2'd0, 2'd3);
        if (cfg_error !== 1'b1) $fatal(1, "bad act_mode not rejected");

        rst_n = 0; @(negedge clk); rst_n = 1;
        beat(2'd0, 2'd0, 4'h0);
        if (cfg_error !== 1'b1) $fatal(1, "mask outside sparse format not rejected");

        rst_n = 0; @(negedge clk); rst_n = 1;
        beat(2'd2, 2'd0, 4'h0);
        if (cfg_error !== 1'b0) $fatal(1, "sparse mask rejected");

        rst_n = 0; @(negedge clk); rst_n = 1;
        beat(2'd1, 2'd2);
        if (cfg_error !== 1'b0) $fatal(1, "supported config rejected");

        $display("M1 configuration rejection passed");
        $finish;
    end
endmodule
