// YPCB (XC7K480T) DDR3 bring-up over the JTAG-to-AXI bridge.
//
// The generated LiteDRAM core (both DDR3 channels, ECC, BIST, self-calibration
// CPU) lives in ~/openTPU/boards/ypcb-00338/litedram.  Its AXI-Lite CSR port is
// driven by the Xilinx JTAG-to-AXI master so the host can run the per-channel
// BIST and read the error counters over DLC10.  The core's 512-bit native
// ports are tied off: this image qualifies the external memory itself, not an
// accelerator path into it.
module ypcb_ddr (
    input  logic        SYS_CLK,
    output logic [2:0]  led,
    // DDR3 channel 0
    inout  wire  [71:0]  ddram0_dq,
    inout  wire  [8:0]   ddram0_dqs_p,
    inout  wire  [8:0]   ddram0_dqs_n,
    output wire  [14:0]  ddram0_a,
    output wire  [2:0]   ddram0_ba,
    output wire         ddram0_ras_n,
    output wire         ddram0_cas_n,
    output wire         ddram0_we_n,
    output wire         ddram0_reset_n,
    output wire         ddram0_clk_p,
    output wire         ddram0_clk_n,
    output wire         ddram0_cke,
    output wire         ddram0_cs_n,
    output wire         ddram0_odt,
    // DDR3 channel 1
    inout  wire  [71:0]  ddram1_dq,
    inout  wire  [8:0]   ddram1_dqs_p,
    inout  wire  [8:0]   ddram1_dqs_n,
    output wire  [14:0]  ddram1_a,
    output wire  [2:0]   ddram1_ba,
    output wire         ddram1_ras_n,
    output wire         ddram1_cas_n,
    output wire         ddram1_we_n,
    output wire         ddram1_reset_n,
    output wire         ddram1_clk_p,
    output wire         ddram1_clk_n,
    output wire         ddram1_cke,
    output wire         ddram1_cs_n,
    output wire         ddram1_odt
);
    // Power-on reset for the board clock domain.
    logic clk;
    BUFG u_bufg (.I(SYS_CLK), .O(clk));
    logic [7:0] por = 8'd0;
    logic       rst_n = 1'b0;
    always_ff @(posedge clk) begin
        if (por != 8'hFF) begin
            por   <= por + 8'd1;
            rst_n <= 1'b0;
        end else begin
            rst_n <= 1'b1;
        end
    end

    // The JTAG AXI master and LiteDRAM's CSR port run on LiteDRAM's own
    // system clock, so the CSR bridge has no 133 MHz <-> 50 MHz crossing.
    logic       ld_sys_clk, ld_sys_rst;
    logic [1:0] rst_sync = 2'b0;
    always_ff @(posedge ld_sys_clk) rst_sync <= {rst_sync[0], rst_n};
    wire rst_n_sys = rst_sync[1];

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
        .aclk           (ld_sys_clk),
        .aresetn        (rst_n_sys),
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

    logic          ctl_awready, ctl_wready, ctl_bvalid, ctl_arready, ctl_rvalid;
    logic [1:0]    ctl_bresp, ctl_rresp;
    logic [31:0]   ctl_rdata;

    otpu_litedram u_ld (
        .clk50g       (clk),
        .rst          (1'b0),
        .sys_clk      (ld_sys_clk),
        .sys_rst      (ld_sys_rst),
        .ctl_clk      (ld_sys_clk),
        .ctl_rst      (!rst_n_sys),
        .ctl_awaddr   (m_axi_awaddr[15:0]),
        .ctl_awvalid  (m_axi_awvalid),
        .ctl_awready  (ctl_awready),
        .ctl_wdata    (m_axi_wdata),
        .ctl_wstrb    (m_axi_wstrb),
        .ctl_wvalid   (m_axi_wvalid),
        .ctl_wready   (ctl_wready),
        .ctl_bresp    (ctl_bresp),
        .ctl_bvalid   (ctl_bvalid),
        .ctl_bready   (m_axi_bready),
        .ctl_araddr   (m_axi_araddr[15:0]),
        .ctl_arvalid  (m_axi_arvalid),
        .ctl_arready  (ctl_arready),
        .ctl_rdata    (ctl_rdata),
        .ctl_rresp    (ctl_rresp),
        .ctl_rvalid   (ctl_rvalid),
        .ctl_rready   (m_axi_rready),
        .c0_cmd_addr  ('0), .c0_cmd_valid (1'b0), .c0_cmd_we (1'b0),
        .c0_wdata_data('0), .c0_wdata_valid(1'b0), .c0_wdata_we('0),
        .c0_rdata_ready(1'b1),
        .c0b_cmd_addr ('0), .c0b_cmd_valid(1'b0), .c0b_cmd_we(1'b0),
        .c0b_wdata_data('0), .c0b_wdata_valid(1'b0), .c0b_wdata_we('0),
        .c0b_rdata_ready(1'b1),
        .c1_cmd_addr  ('0), .c1_cmd_valid (1'b0), .c1_cmd_we (1'b0),
        .c1_wdata_data('0), .c1_wdata_valid(1'b0), .c1_wdata_we('0),
        .c1_rdata_ready(1'b1),
        .c1b_cmd_addr ('0), .c1b_cmd_valid(1'b0), .c1b_cmd_we(1'b0),
        .c1b_wdata_data('0), .c1b_wdata_valid(1'b0), .c1b_wdata_we('0),
        .c1b_rdata_ready(1'b1),
        .ddram0_a       (ddram0_a),
        .ddram0_ba      (ddram0_ba),
        .ddram0_cas_n   (ddram0_cas_n),
        .ddram0_cke     (ddram0_cke),
        .ddram0_clk_n   (ddram0_clk_n),
        .ddram0_clk_p   (ddram0_clk_p),
        .ddram0_cs_n    (ddram0_cs_n),
        .ddram0_dq      (ddram0_dq),
        .ddram0_dqs_n   (ddram0_dqs_n),
        .ddram0_dqs_p   (ddram0_dqs_p),
        .ddram0_odt     (ddram0_odt),
        .ddram0_ras_n   (ddram0_ras_n),
        .ddram0_reset_n (ddram0_reset_n),
        .ddram0_we_n    (ddram0_we_n),
        .ddram1_a       (ddram1_a),
        .ddram1_ba      (ddram1_ba),
        .ddram1_cas_n   (ddram1_cas_n),
        .ddram1_cke     (ddram1_cke),
        .ddram1_clk_n   (ddram1_clk_n),
        .ddram1_clk_p   (ddram1_clk_p),
        .ddram1_cs_n    (ddram1_cs_n),
        .ddram1_dq      (ddram1_dq),
        .ddram1_dqs_n   (ddram1_dqs_n),
        .ddram1_dqs_p   (ddram1_dqs_p),
        .ddram1_odt     (ddram1_odt),
        .ddram1_ras_n   (ddram1_ras_n),
        .ddram1_reset_n (ddram1_reset_n),
        .ddram1_we_n    (ddram1_we_n)
    );

    // The CSR AXI-Lite port is a single-outstanding slave; complete it here.
    assign m_axi_awready = ctl_awready;
    assign m_axi_wready  = ctl_wready;
    assign m_axi_bvalid  = ctl_bvalid;
    assign m_axi_bresp   = ctl_bresp;
    assign m_axi_arready = ctl_arready;
    assign m_axi_rvalid  = ctl_rvalid;
    assign m_axi_rdata   = ctl_rdata;
    assign m_axi_rresp   = ctl_rresp;

    assign led = {1'b0, ~ld_sys_rst, 1'b0};
endmodule
