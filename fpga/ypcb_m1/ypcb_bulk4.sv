// YPCB (XC7K480T) bulk matrix replay over a burst-capable JTAG-to-AXI bridge.
//
// The Xilinx JTAG-to-AXI master is AXI4 (32-bit data, INCR bursts); bulk_axi4
// keeps the bulk_axi register map but streams whole bank rows per hw_axi
// transaction.  The host loads matrix tiles and reads results back over
// DLC10, with no soft CPU.
module ypcb_bulk4 (
    input  logic       SYS_CLK,
    output logic [2:0] led
);
    logic [7:0] por = 8'd0;
    logic       rst_n = 1'b0;
    always_ff @(posedge SYS_CLK) begin
        if (por != 8'hFF) begin por <= por + 8'd1; rst_n <= 1'b0; end
        else rst_n <= 1'b1;
    end

    logic [31:0] awaddr, wdata, araddr;
    logic [2:0]  awprot, arprot;
    logic [7:0]  awlen, arlen;
    logic [2:0]  awsize, arsize;
    logic [1:0]  awburst, arburst;
    logic [3:0]  awcache, arcache;
    logic [3:0]  awqos, arqos;
    logic        awlock, arlock;
    logic [0:0]  awid, arid;
    logic [3:0]  wstrb;
    logic        wlast, wvalid, wready, awvalid, awready;
    logic [0:0]  bid;
    logic [1:0]  bresp;
    logic        bvalid, bready;
    logic        arvalid, arready;
    logic [0:0]  rid;
    logic [31:0] rdata;
    logic [1:0]  rresp;
    logic        rlast, rvalid, rready;

    jtag_axi_0 u_jtag_axi (
        .aclk(SYS_CLK), .aresetn(rst_n),
        .m_axi_awid(awid), .m_axi_awaddr(awaddr), .m_axi_awlen(awlen),
        .m_axi_awsize(awsize), .m_axi_awburst(awburst), .m_axi_awlock(awlock),
        .m_axi_awcache(awcache), .m_axi_awprot(awprot), .m_axi_awqos(awqos),
        .m_axi_awvalid(awvalid), .m_axi_awready(awready),
        .m_axi_wdata(wdata), .m_axi_wstrb(wstrb), .m_axi_wlast(wlast),
        .m_axi_wvalid(wvalid), .m_axi_wready(wready),
        .m_axi_bid(bid), .m_axi_bresp(bresp), .m_axi_bvalid(bvalid), .m_axi_bready(bready),
        .m_axi_arid(arid), .m_axi_araddr(araddr), .m_axi_arlen(arlen),
        .m_axi_arsize(arsize), .m_axi_arburst(arburst), .m_axi_arlock(arlock),
        .m_axi_arcache(arcache), .m_axi_arprot(arprot), .m_axi_arqos(arqos),
        .m_axi_arvalid(arvalid), .m_axi_arready(arready),
        .m_axi_rid(rid), .m_axi_rdata(rdata), .m_axi_rresp(rresp),
        .m_axi_rlast(rlast), .m_axi_rvalid(rvalid), .m_axi_rready(rready)
    );

    logic busy, done, fault;
    bulk_axi4 u_bulk (
        .clk(SYS_CLK), .rst_n(rst_n),
        .awaddr(awaddr), .awlen(awlen), .awvalid(awvalid), .awready(awready),
        .wdata(wdata), .wstrb(wstrb), .wlast(wlast), .wvalid(wvalid), .wready(wready),
        .bresp(bresp), .bvalid(bvalid), .bready(bready),
        .araddr(araddr), .arlen(arlen), .arvalid(arvalid), .arready(arready),
        .rdata(rdata), .rresp(rresp), .rvalid(rvalid), .rlast(rlast), .rready(rready),
        .busy(busy), .done(done), .fault(fault)
    );

    assign bid = 1'b0;
    assign rid = 1'b0;
    assign led = {fault, done, busy};
endmodule
