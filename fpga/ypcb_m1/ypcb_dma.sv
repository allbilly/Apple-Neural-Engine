// YPCB (XC7K480T) M1 DMA over JTAG AXI.
//
// The host (JTAG-to-AXI, AXI4-Lite 32-bit) loads descriptors, X, W and the
// initial destination surface into a 512 KiB dual-port memory, starts
// m1_dma and reads the surface back.  The DMA's 512-bit AXI master has the
// second memory port.  This puts the local replay DMA and the M1 datapath on
// the board without claiming a DDR path.
module ypcb_dma (
    input  logic       SYS_CLK,
    output logic [2:0] led
);
    // 50 MHz / 4 = 12.5 MHz: the M1 datapath's verified board clock.  The
    // JTAG AXI, the memory ports and the DMA all run in this domain.
    logic [1:0] div = 2'd0;
    logic       clk_raw = 1'b0;
    always_ff @(posedge SYS_CLK) begin
        div     <= div + 2'd1;
        clk_raw <= div[1];
    end
    logic clk;
    BUFG u_bufg (.I(clk_raw), .O(clk));

    logic [7:0] por = 8'd0;
    logic       rst_n = 1'b0;
    always_ff @(posedge clk) begin
        if (por != 8'hFF) begin por <= por + 8'd1; rst_n <= 1'b0; end
        else rst_n <= 1'b1;
    end

    // ---- host side: JTAG-to-AXI master ----
    logic [31:0] h_awaddr, h_wdata, h_araddr;
    logic [2:0]  h_awprot, h_arprot;
    logic [3:0]  h_wstrb;
    logic        h_awvalid, h_awready, h_wvalid, h_wready;
    logic [1:0]  h_bresp;
    logic        h_bvalid, h_bready, h_arvalid, h_arready;
    logic [31:0] h_rdata;
    logic [1:0]  h_rresp;
    logic        h_rvalid, h_rready;

    jtag_axi_0 u_jtag_axi (
        .aclk(clk), .aresetn(rst_n),
        .m_axi_awaddr(h_awaddr), .m_axi_awprot(h_awprot), .m_axi_awvalid(h_awvalid), .m_axi_awready(h_awready),
        .m_axi_wdata(h_wdata), .m_axi_wstrb(h_wstrb), .m_axi_wvalid(h_wvalid), .m_axi_wready(h_wready),
        .m_axi_bresp(h_bresp), .m_axi_bvalid(h_bvalid), .m_axi_bready(h_bready),
        .m_axi_araddr(h_araddr), .m_axi_arprot(h_arprot), .m_axi_arvalid(h_arvalid), .m_axi_arready(h_arready),
        .m_axi_rdata(h_rdata), .m_axi_rresp(h_rresp), .m_axi_rvalid(h_rvalid), .m_axi_rready(h_rready)
    );

    // ---- 512 KiB memory, two 512-bit byte-enabled ports ----
    (* ram_style="block" *) logic [511:0] mem [0:8191];
    logic         a_we, a_re;
    logic [12:0]  a_addr;
    logic [511:0] a_wdata, a_rdata;
    logic [63:0]  a_mask;
    logic         b_we, b_re;
    logic [12:0]  b_addr;
    logic [511:0] b_wdata, b_rdata;
    logic [63:0]  b_mask;

    always_ff @(posedge clk) begin
        if (a_we) for (int i = 0; i < 64; i++)
            if (a_mask[i]) mem[a_addr][8*i +: 8] <= a_wdata[8*i +: 8];
        if (a_re) a_rdata <= mem[a_addr];
    end
    always_ff @(posedge clk) begin
        if (b_we) for (int i = 0; i < 64; i++)
            if (b_mask[i]) mem[b_addr][8*i +: 8] <= b_wdata[8*i +: 8];
        if (b_re) b_rdata <= mem[b_addr];
    end

    // Address map shared by host and DMA: 0x00, 0x01, 0x02, 0x03 windows of
    // 128 KiB each (descriptor, X, W, destination).  Control is 0x40000000.
    function automatic logic mapped(input logic [31:0] addr);
        return addr[31:26] == 0 && addr[23:17] == 0;
    endfunction
    function automatic logic [18:0] offset(input logic [31:0] addr);
        return {addr[25:24], addr[16:0]};
    endfunction

    // ---- host AXI4-Lite slave: control registers and memory ----
    logic [31:0] descriptor, committed;
    logic        start, busy, done, fault;
    typedef enum logic [2:0] {H_IDLE, H_WRITE, H_BRESP, H_RADDR, H_RWAIT, H_RCAP, H_RRESP} h_state_t;
    h_state_t h_state;
    logic [31:0]  h_addr_q, h_data_q, h_read_q;
    logic [3:0]   h_strb_q;
    logic [18:0]  h_off;
    logic         h_ok, h_control;
    logic [4:0]   h_lane;
    logic [31:0]  h_rdata_mem;

    assign h_awready = h_state == H_IDLE;
    assign h_wready  = h_state == H_IDLE;
    assign h_arready = h_state == H_IDLE && !h_awvalid && !h_wvalid;
    assign h_bvalid  = h_state == H_BRESP;
    assign h_rvalid  = h_state == H_RRESP;
    assign h_bresp   = h_control ? 2'b00 : (h_ok ? 2'b00 : 2'b10);
    assign h_rresp   = h_control ? 2'b00 : (h_ok ? 2'b00 : 2'b10);
    assign h_rdata   = h_control ? h_read_q : h_rdata_mem;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            h_state <= H_IDLE;
            h_addr_q <= 0; h_data_q <= 0; h_strb_q <= 0; h_read_q <= 0;
            h_off <= 0; h_ok <= 0; h_control <= 0; h_lane <= 0;
            descriptor <= 0; start <= 0;
            a_we <= 0; a_re <= 0; a_addr <= 0; a_wdata <= 0; a_mask <= 0;
            h_rdata_mem <= 0;
        end else begin
            a_we <= 0;
            a_re <= 0;
            start <= 0;
            case (h_state)
                H_IDLE: if (h_awvalid && h_wvalid) begin
                    h_addr_q <= h_awaddr;
                    h_data_q <= h_wdata;
                    h_strb_q <= h_wstrb;
                    h_off <= offset(h_awaddr);
                    h_ok <= mapped(h_awaddr);
                    h_control <= h_awaddr[30];
                    h_state <= H_WRITE;
                end else if (h_arvalid) begin
                    h_addr_q <= h_araddr;
                    h_off <= offset(h_araddr);
                    h_ok <= mapped(h_araddr);
                    h_control <= h_araddr[30];
                    h_state <= H_RADDR;
                end
                H_WRITE: begin
                    if (h_control) begin
                        if (h_off[3:2] == 0) start <= h_data_q[0];
                        if (h_off[3:2] == 1) descriptor <= h_data_q;
                    end else if (h_ok) begin
                        a_we <= 1;
                        a_addr <= h_off[18:6];
                        h_lane <= h_off[5:2];
                        a_mask <= 64'hf << (4*h_off[5:2]);
                        a_wdata <= {16{h_data_q}};
                    end
                    h_state <= H_BRESP;
                end
                H_BRESP: if (h_bready) h_state <= H_IDLE;
                H_RADDR: begin
                    if (h_control) begin
                        case (h_off[3:2])
                            0: h_read_q <= {29'b0, fault, done, busy};
                            1: h_read_q <= descriptor;
                            2: h_read_q <= committed;
                            default: h_read_q <= 0;
                        endcase
                        h_state <= H_RRESP;
                    end else if (h_ok) begin
                        a_re <= 1;
                        a_addr <= h_off[18:6];
                        h_lane <= h_off[5:2];
                        h_state <= H_RWAIT;
                    end else h_state <= H_RRESP;
                end
                H_RWAIT: h_state <= H_RCAP;      // a_rdata appears at this edge
                H_RCAP: begin
                    h_rdata_mem <= a_rdata[32*h_lane +: 32];
                    h_state <= H_RRESP;
                end
                H_RRESP: if (h_rready) h_state <= H_IDLE;
                default: h_state <= H_IDLE;
            endcase
        end
    end

    // ---- DMA side: 512-bit AXI4 slave ----
    logic [31:0]  d_awaddr, d_araddr;
    logic [511:0] d_wdata;
    logic [63:0]  d_wstrb;
    logic         d_awvalid, d_awready, d_wvalid, d_wready;
    logic [1:0]   d_bresp;
    logic         d_bvalid, d_bready, d_arvalid, d_arready;
    logic [511:0] d_rdata;
    logic [1:0]   d_rresp;
    logic         d_rvalid, d_rready, d_rlast;
    logic         d_have_addr, d_have_data, d_write_bad, d_read_bad;
    logic [1:0]   d_read_wait;
    logic         d_read_busy;
    logic [18:0]  d_off_q;
    logic [511:0] d_read_q;

    wire d_aw_ok = mapped(d_awaddr);
    wire d_ar_ok = mapped(d_araddr);

    assign d_awready = rst_n && !d_have_addr && !d_bvalid;
    assign d_wready  = rst_n && !d_have_data && !d_bvalid;
    assign d_arready = rst_n && !d_rvalid && !d_read_busy;
    assign d_bresp = d_write_bad ? 2'b10 : 2'b00;
    assign d_rresp = d_read_bad ? 2'b10 : 2'b00;
    assign d_rdata = d_read_q;
    assign d_rlast = 1'b1;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            d_have_addr <= 0; d_have_data <= 0; d_write_bad <= 0; d_read_bad <= 0;
            d_read_wait <= 0; d_read_busy <= 0;
            d_bvalid <= 0; d_rvalid <= 0; d_off_q <= 0; d_read_q <= 0;
            b_we <= 0; b_re <= 0; b_addr <= 0; b_wdata <= 0; b_mask <= 0;
        end else begin
            b_we <= 0;
            b_re <= 0;
            if (d_awvalid && d_awready) begin
                d_off_q <= offset(d_awaddr);
                d_write_bad <= !d_aw_ok;
                d_have_addr <= 1;
            end
            if (d_wvalid && d_wready) begin
                b_wdata <= d_wdata;
                b_mask  <= d_wstrb;
                d_have_data <= 1;
            end
            if (d_have_addr && d_have_data) begin
                if (!d_write_bad) begin
                    b_we <= 1;
                    b_addr <= d_off_q[18:6];
                end
                d_have_addr <= 0; d_have_data <= 0;
                d_bvalid <= 1;
            end
            if (d_bvalid && d_bready) d_bvalid <= 0;
            if (d_arvalid && d_arready) begin
                d_read_bad <= !d_ar_ok;
                d_read_busy <= 1;
                if (d_ar_ok) begin
                    b_re <= 1;
                    b_addr <= offset(d_araddr)[18:6];
                    d_read_wait <= 2;
                end else begin
                    d_read_q <= 0;
                    d_rvalid <= 1;
                end
            end
            // b_rdata appears one cycle after b_re; capture it one cycle later.
            if (d_read_wait) begin
                d_read_wait <= d_read_wait - 1;
                if (d_read_wait == 1) begin
                    d_read_q <= b_rdata;
                    d_rvalid <= 1;
                end
            end
            if (d_rvalid && d_rready) begin
                d_rvalid <= 0;
                d_read_busy <= 0;
            end
        end
    end

    // ---- the M1 DMA ----
    m1_dma u_dma (
        .clk(clk), .rst_n(rst_n), .start(start), .descriptor(descriptor),
        .busy(busy), .done(done), .fault(fault), .committed(committed),
        .araddr(d_araddr), .awaddr(d_awaddr),
        .arvalid(d_arvalid), .rready(d_rready), .awvalid(d_awvalid),
        .wvalid(d_wvalid), .bready(d_bready),
        .arready(d_arready), .rvalid(d_rvalid), .rlast(d_rlast),
        .awready(d_awready), .wready(d_wready), .bvalid(d_bvalid),
        .rresp(d_rresp), .bresp(d_bresp), .rdata(d_rdata),
        .wdata(d_wdata), .wstrb(d_wstrb)
    );

    assign led = {fault, done, busy};
endmodule
