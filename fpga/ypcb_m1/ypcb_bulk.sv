// Same clock, pins and power-on reset interval as the YPCB smoke bitstream.
module ypcb_bulk(input logic SYS_CLK, output logic [2:0] led);
    logic [1:0] divider = 0;
    always_ff @(posedge SYS_CLK) divider <= divider + 1;
    wire clk;
    BUFG u_bufg (.I(divider[1]), .O(clk));
    logic [7:0] por = 0;
    always_ff @(posedge clk) if (!(&por)) por <= por + 1;
    wire rst_n = &por;
    wire [31:0] awaddr, wdata, araddr, rdata;
    wire [3:0] wstrb;
    wire [1:0] bresp, rresp;
    wire awvalid, awready, wvalid, wready, bvalid, bready;
    wire arvalid, arready, rvalid, rready, busy, done, fault;
    assign led = {fault, done, busy};
    bulk_axi slave (.*);
    jtag_axi_0 bridge (
        .aclk(clk), .aresetn(rst_n),
        .m_axi_awaddr(awaddr), .m_axi_awvalid(awvalid), .m_axi_awready(awready),
        .m_axi_wdata(wdata), .m_axi_wstrb(wstrb), .m_axi_wvalid(wvalid), .m_axi_wready(wready),
        .m_axi_bresp(bresp), .m_axi_bvalid(bvalid), .m_axi_bready(bready),
        .m_axi_araddr(araddr), .m_axi_arvalid(arvalid), .m_axi_arready(arready),
        .m_axi_rdata(rdata), .m_axi_rresp(rresp), .m_axi_rvalid(rvalid), .m_axi_rready(rready)
    );
endmodule
