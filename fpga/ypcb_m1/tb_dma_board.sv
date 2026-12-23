// Host-side integration test for ypcb_dma: load a one-row, two-dot M1 batch
// through the AXI-Lite port, start the DMA, and check the physical surface.
`timescale 1ns/1ps
module BUFG(input logic I, output logic O);
    assign O = I;
endmodule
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
    task automatic wr(input [31:0] addr, input [31:0] data);
        m_axi_awaddr = addr; m_axi_awvalid = 1;
        m_axi_wdata = data; m_axi_wstrb = 4'hf; m_axi_wvalid = 1;
        wait (m_axi_awready && m_axi_wready);
        @(posedge aclk); #1; m_axi_awvalid = 0; m_axi_wvalid = 0;
        m_axi_bready = 1; wait (m_axi_bvalid);
        @(posedge aclk); #1; m_axi_bready = 0;
    endtask
    task automatic rd(input [31:0] addr, output [31:0] data);
        m_axi_araddr = addr; m_axi_arvalid = 1;
        wait (m_axi_arready); @(posedge aclk); #1; m_axi_arvalid = 0;
        m_axi_rready = 1; wait (m_axi_rvalid); #1; data = m_axi_rdata;
        @(posedge aclk); #1; m_axi_rready = 0;
    endtask
    task automatic load(input [31:0] addr, input int words, input [31:0] first);
        for (int i = 0; i < words; i++) wr(addr + 4*i, first + i);
    endtask
    initial begin
        m_axi_awaddr = 0; m_axi_wdata = 0; m_axi_araddr = 0;
        m_axi_awprot = 0; m_axi_arprot = 0; m_axi_wstrb = 0;
        m_axi_awvalid = 0; m_axi_wvalid = 0; m_axi_bready = 0;
        m_axi_arvalid = 0; m_axi_rready = 0;
        wait (aresetn);
        repeat (2) @(posedge aclk);
        // Descriptor: one line, X 0x01000000, W 0x02000000, dst 0x03000040,
        // gain 1.0, bias 0, no ReLU, no chain.  Two dots (n=2).
        wr(32'h00000000, 32'h31454e41);
        wr(32'h00000004, 32'h01000000);
        wr(32'h00000008, 32'h02000000);
        wr(32'h0000000c, 32'h03000040);
        wr(32'h00000010, 32'h00000001);
        wr(32'h00000014, 32'h00003c00);
        wr(32'h00000018, 32'h00000002);   // flags: continue at the next record
        wr(32'h0000001c, 32'h00000000);
        for (int i = 8; i < 16; i++) wr(32'h00000000 + 4*i, 32'h00000000);
        // Second record at 0x40, destination two bytes later.
        wr(32'h00000040, 32'h31454e41);
        wr(32'h00000044, 32'h01000000);
        wr(32'h00000048, 32'h02000000);
        wr(32'h0000004c, 32'h03000042);
        wr(32'h00000050, 32'h00000001);
        wr(32'h00000054, 32'h00003c00);
        wr(32'h00000058, 32'h00000000);
        wr(32'h0000005c, 32'h00000000);
        for (int i = 8; i < 16; i++) wr(32'h00000040 + 4*i, 32'h00000000);
        // X and W: 32 fp16 ones each.
        for (int i = 0; i < 16; i++) begin
            wr(32'h01000000 + 4*i, 32'h3c003c00);
            wr(32'h02000000 + 4*i, 32'h3c003c00);
        end
        // Destination surface: 192 bytes of 0xa5.
        for (int i = 0; i < 48; i++) wr(32'h03000000 + 4*i, 32'ha5a5a5a5);
        // Read the first descriptor words back before starting.
        begin
            logic [31:0] check;
            for (int i = 0; i < 8; i++) begin
                rd(32'h00000000 + 4*i, check);
                $display("desc[%0d] = %08x", i, check);
            end
            rd(32'h01000000, check); $display("X[0] = %08x", check);
            rd(32'h02000000, check); $display("W[0] = %08x", check);
            rd(32'h03000000, check); $display("D[0] = %08x", check);
        end
        // Start with descriptor address 0.
        wr(32'h40000004, 32'h00000000);
        wr(32'h40000000, 32'h00000001);
        begin
            logic [31:0] status, committed, got;
            do rd(32'h40000000, status); while (!status[1] && !status[2]);
            rd(32'h40000008, committed);
            if (status[2] || !status[1]) begin
                $display("state=%b kind=%b pc=%08x x=%08x w=%08x dst=%08x remaining=%0d rresp=%b bresp=%b",
                    board.u_dma.state, board.u_dma.kind, board.u_dma.pc, board.u_dma.x,
                    board.u_dma.w, board.u_dma.dst, board.u_dma.remaining,
                    board.u_dma.rresp, board.u_dma.bresp);
                $fatal(1, "DMA did not complete: %08x", status);
            end
            if (committed != 2) $fatal(1, "committed=%0d, expected 2", committed);
            for (int i = 0; i < 16; i++) begin
                rd(32'h03000040 + 4*i, got);
                if (i == 0 && got[15:0] != 16'h5000) $fatal(1, "dot 0 = %04x", got[15:0]);
                if (i == 0 && got[31:16] != 16'h5000) $fatal(1, "dot 1 = %04x", got[31:16]);
                if (i > 0 && got != 32'ha5a5a5a5) $fatal(1, "guard %0d = %08x", i, got);
            end
            $display("DMA BOARD PASS: 2 dots = 32.0 (0x5000), committed=%0d, guards intact", committed);
            $finish;
        end
    end
endmodule

module tb_dma_board;
    logic clk = 0;
    wire [2:0] led;
    ypcb_dma board(.SYS_CLK(clk), .led(led));
    always #10 clk = ~clk;
    initial #500000 $fatal(1, "DMA board timeout");
endmodule
