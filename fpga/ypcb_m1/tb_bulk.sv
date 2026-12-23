// Board-level wiring test for ypcb_bulk: a stub JTAG-to-AXI master loads a
// zero tile, starts it, and reads the interface ID and pass counters.
`timescale 1ns/1ps
module jtag_axi_0 (
    input  logic aclk, aresetn,
    output logic [31:0] m_axi_awaddr, m_axi_wdata, m_axi_araddr,
    output logic [2:0]  m_axi_awprot, m_axi_arprot,
    output logic [3:0]  m_axi_wstrb,
    output logic        m_axi_awvalid, m_axi_wvalid, m_axi_bready,
    output logic        m_axi_arvalid, m_axi_rready,
    input  logic        m_axi_awready, m_axi_wready, m_axi_bvalid,
    input  logic        m_axi_arready, m_axi_rvalid,
    input  logic [1:0]  m_axi_bresp, m_axi_rresp,
    input  logic [31:0] m_axi_rdata
);
    task automatic axi_write(input [31:0] addr, input [31:0] data);
        m_axi_awaddr = addr; m_axi_awvalid = 1;
        m_axi_wdata = data; m_axi_wstrb = 4'hf; m_axi_wvalid = 1;
        wait (m_axi_awready && m_axi_wready);
        @(posedge aclk); #1; m_axi_awvalid = 0; m_axi_wvalid = 0;
        m_axi_bready = 1; wait (m_axi_bvalid);
        @(posedge aclk); #1; m_axi_bready = 0;
    endtask
    task automatic axi_read(input [31:0] addr, output [31:0] data);
        m_axi_araddr = addr; m_axi_arvalid = 1;
        wait (m_axi_arready); @(posedge aclk); #1; m_axi_arvalid = 0;
        m_axi_rready = 1; wait (m_axi_rvalid); #1; data = m_axi_rdata;
        @(posedge aclk); #1; m_axi_rready = 0;
    endtask
    initial begin
        m_axi_awaddr = 0; m_axi_wdata = 0; m_axi_araddr = 0;
        m_axi_awprot = 0; m_axi_arprot = 0; m_axi_wstrb = 0;
        m_axi_awvalid = 0; m_axi_wvalid = 0; m_axi_bready = 0;
        m_axi_arvalid = 0; m_axi_rready = 0;
        wait (aresetn);
        repeat (2) @(posedge aclk);
        // 2 rows x 2 columns, K = 4.
        axi_write(32'h00000004, 32'h0004_0202);
        // Zero X, even/odd weights and reference: every product is zero.
        for (int row = 0; row < 2; row++)
            for (int i = 0; i < 2; i++) begin
                axi_write(32'h00040000 + 8192*row + 4*i, 0);
                axi_write(32'h00040004 + 8192*row + 4*i, 0);
            end
        for (int i = 0; i < 2; i++) begin
            axi_write(32'h00080000 + 4*i, 0);
            axi_write(32'h00080004 + 4*i, 0);
            axi_write(32'h000c0000 + 4*i, 0);
            axi_write(32'h000c0004 + 4*i, 0);
        end
        for (int row = 0; row < 2; row++)
            axi_write(32'h00100000 + 64*row, 0);
        axi_write(32'h00000000, 1);
        begin
            logic [31:0] status, id, passed, failed;
            do axi_read(32'h00000000, status); while (!status[1]);
            axi_read(32'h0000001c, id);
            axi_read(32'h0000000c, passed);
            axi_read(32'h00000010, failed);
            if (id !== 32'h414e4501 || failed !== 0 || passed !== 4)
                $fatal(1, "bulk board wiring: id=%08x passed=%0d failed=%0d", id, passed, failed);
            $display("BULK BOARD PASS: id=%08x passed=%0d failed=%0d", id, passed, failed);
            $finish;
        end
    end
endmodule

module tb_bulk;
    logic clk = 0;
    wire [2:0] led;
    ypcb_bulk board(.SYS_CLK(clk), .led(led));
    always #5 clk = ~clk;
    initial #200000 $fatal(1, "bulk board timeout");
endmodule
