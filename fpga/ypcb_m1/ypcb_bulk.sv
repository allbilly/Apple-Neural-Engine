// YPCB (XC7K480T) bulk matrix replay over the JTAG-to-AXI bridge.
//
// The Xilinx JTAG-to-AXI master (m_axi, AXI4-Lite) drives the bulk_axi
// register/bank slave.  Vivado's hardware manager exposes the master as
// hw_axi, so replay_axi.tcl can write the matrix tiles and read the results
// back over the DLC10 without a soft CPU or a UART.
module ypcb_bulk (
    input  logic       SYS_CLK,
    output logic [2:0] led
);
    // Power-on reset: hold the AXI fabric in reset for 256 board clocks.
    logic [7:0] por = 8'd0;
    logic       rst_n = 1'b0;
    always_ff @(posedge SYS_CLK) begin
        if (por != 8'hFF) begin
            por   <= por + 8'd1;
            rst_n <= 1'b0;
        end else begin
            rst_n <= 1'b1;
        end
    end

    // JTAG-to-AXI master, AXI4-Lite, 32-bit address and data.
    logic [31:0] m_axi_awaddr, m_axi_wdata, m_axi_araddr;
    logic [2:0]  m_axi_awprot, m_axi_arprot;
    logic [3:0]  m_axi_wstrb;
    logic        m_axi_awvalid, m_axi_awready;
    logic        m_axi_wvalid,  m_axi_wready;
    logic [1:0]  m_axi_bresp;
    logic        m_axi_bvalid,  m_axi_bready;
    logic        m_axi_arvalid, m_axi_arready;
    logic [31:0] m_axi_rdata;
    logic [1:0]  m_axi_rresp;
    logic        m_axi_rvalid,  m_axi_rready;

    jtag_axi_0 u_jtag_axi (
        .aclk           (SYS_CLK),
        .aresetn        (rst_n),
        .m_axi_awaddr   (m_axi_awaddr),
        .m_axi_awprot   (m_axi_awprot),
        .m_axi_awvalid  (m_axi_awvalid),
        .m_axi_awready  (m_axi_awready),
        .m_axi_wdata    (m_axi_wdata),
        .m_axi_wstrb    (m_axi_wstrb),
        .m_axi_wvalid   (m_axi_wvalid),
        .m_axi_wready   (m_axi_wready),
        .m_axi_bresp    (m_axi_bresp),
        .m_axi_bvalid   (m_axi_bvalid),
        .m_axi_bready   (m_axi_bready),
        .m_axi_araddr   (m_axi_araddr),
        .m_axi_arprot   (m_axi_arprot),
        .m_axi_arvalid  (m_axi_arvalid),
        .m_axi_arready  (m_axi_arready),
        .m_axi_rdata    (m_axi_rdata),
        .m_axi_rresp    (m_axi_rresp),
        .m_axi_rvalid   (m_axi_rvalid),
        .m_axi_rready   (m_axi_rready)
    );

    logic busy, done, fault;
    bulk_axi u_bulk (
        .clk      (SYS_CLK),
        .rst_n    (rst_n),
        .awaddr   (m_axi_awaddr),
        .wdata    (m_axi_wdata),
        .araddr   (m_axi_araddr),
        .wstrb    (m_axi_wstrb),
        .awvalid  (m_axi_awvalid),
        .wvalid   (m_axi_wvalid),
        .bready   (m_axi_bready),
        .arvalid  (m_axi_arvalid),
        .rready   (m_axi_rready),
        .awready  (m_axi_awready),
        .wready   (m_axi_wready),
        .bvalid   (m_axi_bvalid),
        .arready  (m_axi_arready),
        .rvalid   (m_axi_rvalid),
        .bresp    (m_axi_bresp),
        .rresp    (m_axi_rresp),
        .rdata    (m_axi_rdata),
        .busy     (busy),
        .done     (done),
        .fault    (fault)
    );

    assign led = {fault, done, busy};
endmodule
