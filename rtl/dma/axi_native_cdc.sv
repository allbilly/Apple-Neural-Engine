// AXI4 (512-bit) to LiteDRAM native port across two clock domains.
//
// The AXI side (s_clk, e.g. the 50 MHz board clock) and the native side
// (n_clk, LiteDRAM's sys clock) exchange one transaction at a time with a
// toggle request/acknowledge handshake.  The payload is held stable from the
// request edge until the acknowledge, so only the toggles are synchronized.
//
// On the native side a partial write is a read-modify-write, as in
// axi_native: the YPCB DDR3 has no data-mask pins and LiteDRAM's ECC port
// rejects partial writes.  Addresses are byte addresses below 2 GiB; a higher
// address gets SLVERR on the AXI side without crossing.
module axi_native_cdc (
    // AXI4 slave, s_clk
    input  logic         s_clk, s_rst_n,
    input  logic [31:0]  awaddr, araddr,
    input  logic [511:0] wdata,
    input  logic [63:0]  wstrb,
    input  logic         awvalid, wvalid, bready, arvalid, rready,
    output logic         awready, wready, bvalid, arready, rvalid,
    output logic [1:0]   bresp, rresp,
    output logic [511:0] rdata,
    // native master, n_clk
    input  logic         n_clk, n_rst_n,
    output logic [24:0]  n_cmd_addr,
    output logic         n_cmd_valid, n_cmd_we,
    input  logic         n_cmd_ready,
    output logic [511:0] n_wdata_data,
    output logic [63:0]  n_wdata_we,
    output logic         n_wdata_valid,
    input  logic         n_wdata_ready,
    input  logic [511:0] n_rdata_data,
    input  logic         n_rdata_valid,
    output logic         n_rdata_ready
);
    // ---- AXI side ----
    typedef enum logic [1:0] {S_IDLE, S_WAIT, S_WRITE, S_READ} s_state_t;
    s_state_t s_state;
    logic         req_toggle, ack_toggle;
    logic [31:0]  addr_s;
    logic [511:0] data_s;
    logic [63:0]  strb_s;
    logic         kind_s;              // 0 write, 1 read
    logic [1:0]   resp_n_s;
    logic [511:0] rdata_n_s;

    (* ASYNC_REG = "TRUE" *) logic [1:0] ack_sync;
    always_ff @(posedge s_clk or negedge s_rst_n)
        if (!s_rst_n) ack_sync <= 2'b0;
        else ack_sync <= {ack_sync[0], ack_toggle};

    wire write = awvalid && wvalid;
    wire read  = !write && arvalid;
    assign awready = s_state == S_IDLE && wvalid;
    assign wready  = s_state == S_IDLE && awvalid;
    assign arready = s_state == S_IDLE && !write;

    always_ff @(posedge s_clk or negedge s_rst_n) begin
        if (!s_rst_n) begin
            s_state <= S_IDLE;
            req_toggle <= 0; addr_s <= 0; data_s <= 0; strb_s <= 0; kind_s <= 0;
            bvalid <= 0; rvalid <= 0; bresp <= 0; rresp <= 0; rdata <= 0;
        end else case (s_state)
            S_IDLE: begin
                bvalid <= 0;
                rvalid <= 0;
                if (write) begin
                    addr_s <= awaddr;
                    data_s <= wdata;
                    strb_s <= wstrb;
                    kind_s <= 0;
                    if (awaddr[31]) begin bresp <= 2'b10; bvalid <= 1; s_state <= S_WRITE; end
                    else begin req_toggle <= ~req_toggle; s_state <= S_WAIT; end
                end else if (read) begin
                    addr_s <= araddr;
                    kind_s <= 1;
                    if (araddr[31]) begin rresp <= 2'b10; rvalid <= 1; s_state <= S_READ; end
                    else begin req_toggle <= ~req_toggle; s_state <= S_WAIT; end
                end
            end
            S_WAIT: if (ack_sync[1] == req_toggle) begin
                if (kind_s) begin rdata <= rdata_n_s; rresp <= resp_n_s; rvalid <= 1; s_state <= S_READ; end
                else begin bresp <= resp_n_s; bvalid <= 1; s_state <= S_WRITE; end
            end
            S_WRITE: if (bready) begin bvalid <= 0; s_state <= S_IDLE; end
            S_READ: if (rready) begin rvalid <= 0; s_state <= S_IDLE; end
            default: s_state <= S_IDLE;
        endcase
    end

    // ---- native side ----
    typedef enum logic [3:0] {N_IDLE, N_RCMD, N_RDATA,
                              N_RMW_WCMD, N_RMW_WDATA,
                              N_WCMD, N_WDATA, N_ACK_WRITE, N_ACK_READ} n_state_t;
    n_state_t n_state;
    logic [31:0]  addr_n;
    logic [511:0] data_n, old_n, merged_n, rd_n;
    logic [63:0]  mask_n, byte_mask_n;
    logic         kind_n;

    (* ASYNC_REG = "TRUE" *) logic [1:0] req_sync;
    always_ff @(posedge n_clk or negedge n_rst_n)
        if (!n_rst_n) req_sync <= 2'b0;
        else req_sync <= {req_sync[0], req_toggle};

    // The request is pending until this side acknowledges it.
    wire pending = req_sync[1] != ack_toggle;
    always_comb
        for (int b = 0; b < 64; b++) byte_mask_n[8*b +: 8] = {8{mask_n[b]}};

    assign n_cmd_addr   = addr_n[30:6];
    assign n_cmd_valid  = n_state == N_RCMD || n_state == N_WCMD ||
                          n_state == N_RMW_WCMD;
    assign n_cmd_we     = n_state == N_WCMD || n_state == N_RMW_WCMD;
    assign n_wdata_data = n_state == N_RMW_WDATA ? merged_n : data_n;
    assign n_wdata_we   = n_state == N_RMW_WDATA ? 64'hffff_ffff_ffff_ffff : mask_n;
    assign n_wdata_valid = n_state == N_WDATA || n_state == N_RMW_WDATA;
    assign n_rdata_ready = n_state == N_RDATA;

    always_ff @(posedge n_clk or negedge n_rst_n) begin
        if (!n_rst_n) begin
            n_state <= N_IDLE;
            ack_toggle <= 0;
            addr_n <= 0; data_n <= 0; mask_n <= 0;
            old_n <= 0; merged_n <= 0; rd_n <= 0;
            kind_n <= 0;
        end else case (n_state)
            N_IDLE: if (pending) begin
                addr_n <= addr_s;
                data_n <= data_s;
                mask_n <= strb_s;
                kind_n <= kind_s;
                if (kind_s) n_state <= N_RCMD;
                else if (strb_s == 64'hffff_ffff_ffff_ffff) n_state <= N_WCMD;
                else n_state <= N_RCMD;
            end
            // kind_n 0 with rmw: a read first; kind_n 1: a plain read.
            N_RCMD: if (n_cmd_ready) n_state <= N_RDATA;
            N_RDATA: if (n_rdata_valid) begin
                rd_n <= n_rdata_data;
                if (kind_n) n_state <= N_ACK_READ;
                else begin
                    merged_n <= (n_rdata_data & ~byte_mask_n) | (data_n & byte_mask_n);
                    n_state <= N_RMW_WCMD;
                end
            end
            N_RMW_WCMD: if (n_cmd_ready) n_state <= N_RMW_WDATA;
            N_RMW_WDATA: if (n_wdata_ready) n_state <= N_ACK_WRITE;
            N_WCMD: if (n_cmd_ready) n_state <= N_WDATA;
            N_WDATA: if (n_wdata_ready) n_state <= N_ACK_WRITE;
            N_ACK_WRITE: begin ack_toggle <= ~ack_toggle; n_state <= N_IDLE; end
            N_ACK_READ: begin ack_toggle <= ~ack_toggle; n_state <= N_IDLE; end
            default: n_state <= N_IDLE;
        endcase
    end

    // Read data and response held stable until the AXI side consumes the ack.
    always_ff @(posedge n_clk or negedge n_rst_n)
        if (!n_rst_n) begin rdata_n_s <= 0; resp_n_s <= 0; end
        else if (n_state == N_RDATA && n_rdata_valid && kind_n) begin
            rdata_n_s <= n_rdata_data;
            resp_n_s  <= 2'b00;
        end
endmodule
