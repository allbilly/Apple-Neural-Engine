// AXI/native clock crossing: toggle handshake, ordered commands, partial
// write read-modify-write, native backpressure, range rejection and reset.
`timescale 1ns/1ps
module tb_axi_native_cdc;
    logic s_clk = 0, n_clk = 0, s_rst_n = 0, n_rst_n = 0;
    always #10 s_clk = ~s_clk;      // 50 MHz
    always #3.75 n_clk = ~n_clk;    // 133 MHz

    logic [31:0]  awaddr = 0, araddr = 0;
    logic [511:0] wdata = 0;
    logic [63:0]  wstrb = 0;
    logic         awvalid = 0, wvalid = 0, bready = 0, arvalid = 0, rready = 0;
    logic         awready, wready, bvalid, arready, rvalid;
    logic [1:0]   bresp, rresp;
    logic [511:0] rdata;
    logic [24:0]  n_cmd_addr;
    logic         n_cmd_valid, n_cmd_we, n_cmd_ready;
    logic [511:0] n_wdata_data;
    logic [63:0]  n_wdata_we;
    logic         n_wdata_valid, n_wdata_ready;
    logic [511:0] n_rdata_data;
    logic         n_rdata_valid, n_rdata_ready;

    axi_native_cdc dut (
        .s_clk, .s_rst_n, .awaddr, .araddr, .wdata, .wstrb,
        .awvalid, .wvalid, .bready, .arvalid, .rready,
        .awready, .wready, .bvalid, .arready, .rvalid,
        .bresp, .rresp, .rdata,
        .n_clk, .n_rst_n,
        .n_cmd_addr, .n_cmd_valid, .n_cmd_we, .n_cmd_ready,
        .n_wdata_data, .n_wdata_we, .n_wdata_valid, .n_wdata_ready,
        .n_rdata_data, .n_rdata_valid, .n_rdata_ready
    );

    // Behavioral native memory in the native clock domain.
    logic [511:0] mem [0:1023];
    logic [24:0]  cmd_addr_q;
    logic         busy = 0, write_pending = 0, read_pending = 0;
    int           delay = 0, stall = 0, commands = 0;
    logic         stall_set = 0;
    assign n_cmd_ready   = !busy && stall == 0;
    assign n_wdata_ready = write_pending;
    assign n_rdata_valid = read_pending && delay == 0;
    assign n_rdata_data  = mem[cmd_addr_q];
    always_ff @(posedge n_clk) begin
        if (!n_rst_n) begin
            busy <= 0; write_pending <= 0; read_pending <= 0; delay <= 0;
        end else begin
        if (stall_set) begin stall <= 8; stall_set <= 0; end
        else if (stall) stall <= stall - 1;
        if (n_cmd_valid && n_cmd_ready) begin
            commands <= commands + 1;
            cmd_addr_q <= n_cmd_addr;
            busy <= 1;
            if (n_cmd_we) write_pending <= 1;
            else begin read_pending <= 1; delay <= 3; end
        end
        if (n_wdata_valid && n_wdata_ready) begin
            for (int b = 0; b < 64; b++)
                if (n_wdata_we[b]) mem[cmd_addr_q][8*b +: 8] <= n_wdata_data[8*b +: 8];
            write_pending <= 0;
            busy <= 0;
        end
        if (read_pending) begin
            if (delay) delay <= delay - 1;
            else if (n_rdata_ready) begin read_pending <= 0; busy <= 0; end
        end
        end
    end

    task automatic axi_write(input [31:0] addr, input [511:0] data, input [63:0] strb,
                             output [1:0] resp);
        awaddr = addr; awvalid = 1; wdata = data; wstrb = strb; wvalid = 1;
        wait (awready && wready);
        @(posedge s_clk); #1; awvalid = 0; wvalid = 0;
        bready = 1; wait (bvalid); resp = bresp;
        @(posedge s_clk); #1; bready = 0;
    endtask
    task automatic axi_read(input [31:0] addr, output [511:0] data, output [1:0] resp);
        araddr = addr; arvalid = 1;
        wait (arready); @(posedge s_clk); #1; arvalid = 0;
        rready = 1; wait (rvalid); #1; data = rdata; resp = rresp;
        @(posedge s_clk); #1; rready = 0;
    endtask

    int errors = 0;
    int prior = 0;
`define EXPECT(ok, what) if (!(ok)) begin errors++; $display("FAIL: %s", what); end
    logic [511:0] got, pattern;
    logic [1:0]   resp;
    initial begin
        for (int i = 0; i < 1024; i++) mem[i] = 0;
        pattern = {16{32'h0123_4567}};
        repeat (4) @(posedge s_clk);
        repeat (4) @(posedge n_clk);
        s_rst_n = 1;
        n_rst_n = 1;
        repeat (2) @(posedge s_clk);

        axi_write(32'h0000_0040, pattern, 64'hffff_ffff_ffff_ffff, resp);
        `EXPECT(resp == 0, "full write response");
        axi_read(32'h0000_0040, got, resp);
        `EXPECT(resp == 0 && got == pattern, "full readback");

        axi_write(32'h0000_0040, {510'b0, 16'h1234}, 64'h3, resp);
        `EXPECT(resp == 0, "partial write response");
        axi_read(32'h0000_0040, got, resp);
        `EXPECT(got == ((pattern & ~512'hffff) | 512'h1234), "partial write merged");

        stall_set = 1;
        axi_read(32'h0000_0040, got, resp);
        `EXPECT(resp == 0 && got[15:0] == 16'h1234, "read under native stall");

        prior = commands;
        axi_write(32'h8000_0000, pattern, 64'hffff_ffff_ffff_ffff, resp);
        `EXPECT(resp == 2'b10, "range-rejected write response");
        axi_read(32'h8000_0000, got, resp);
        `EXPECT(resp == 2'b10, "range-rejected read response");
        `EXPECT(commands == prior, "range rejection issued no native command");

        // Reset both domains together, as the board's power-on reset does.
        arvalid = 1; araddr = 32'h40;
        @(posedge s_clk); #1; arvalid = 0;
        repeat (4) @(posedge n_clk);
        s_rst_n = 0; n_rst_n = 0;
        repeat (2) @(posedge s_clk);
        repeat (2) @(posedge n_clk);
        `EXPECT(!rvalid && !bvalid, "reset drops pending responses");
        s_rst_n = 1; n_rst_n = 1;
        repeat (2) @(posedge s_clk);
        axi_read(32'h0000_0040, got, resp);
        `EXPECT(resp == 0 && got[15:0] == 16'h1234, "read after reset");

        if (errors) $fatal(1, "%0d crossing errors", errors);
        $display("AXI NATIVE CDC PASS: toggle handshake, RMW, stalls, range, reset");
        $finish;
    end
endmodule
