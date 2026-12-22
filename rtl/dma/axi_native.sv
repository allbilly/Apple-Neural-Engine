// Single-outstanding AXI4 (512-bit) to LiteDRAM native port.
//
// One command at a time, in order.  A write with a partial strobe mask is a
// read-modify-write: the beat is read first, the strobed bytes are merged, and
// the whole beat is written back.  The YPCB DDR3 has no data-mask pins and
// LiteDRAM's ECC port rejects partial writes, so this is required for the M1
// DMA's two-byte output stores.
//
// Addresses are byte addresses below 2 GiB, mapped one-to-one onto the
// channel's 64-byte beats.  A higher address gets SLVERR and is not issued.
module axi_native (
    input logic clk, rst_n,
    // AXI4 slave (no ID signals: one outstanding transaction)
    input  logic [31:0]  awaddr, araddr,
    input  logic [511:0] wdata,
    input  logic [63:0]  wstrb,
    input  logic         awvalid, wvalid, bready, arvalid, rready,
    output logic         awready, wready, bvalid, arready, rvalid,
    output logic [1:0]   bresp, rresp,
    output logic [511:0] rdata,
    // LiteDRAM native port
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
    typedef enum logic [3:0] {IDLE,
        W_CMD, W_DATA, W_RESP,
        RMW_CMD, RMW_DATA, RMW_WRITE_CMD, RMW_WRITE_DATA, RMW_RESP,
        R_CMD, R_DATA, R_RESP} state_t;
    state_t state;
    logic [31:0]  address;
    logic [511:0] beat;
    logic [63:0]  mask;
    logic [511:0] merged, byte_mask;
    logic [1:0]   response;

    wire write = awvalid && wvalid;
    wire read  = !write && arvalid;
    assign awready = state == IDLE && wvalid;
    assign wready  = state == IDLE && awvalid;
    assign arready = state == IDLE && !write;

    assign n_cmd_addr  = address[30:6];
    assign n_cmd_valid = state == W_CMD || state == RMW_CMD ||
                         state == RMW_WRITE_CMD || state == R_CMD;
    assign n_cmd_we    = state == W_CMD || state == RMW_WRITE_CMD;
    assign n_wdata_data = state == RMW_WRITE_DATA ? merged : beat;
    assign n_wdata_we   = state == RMW_WRITE_DATA ? 64'hffff_ffff_ffff_ffff : mask;
    assign n_wdata_valid = state == W_DATA || state == RMW_WRITE_DATA;
    assign n_rdata_ready = state == RMW_DATA || state == R_DATA;

    // AXI WSTRB is one bit per byte; the native port's write mask is a bit
    // per data bit, so each strobe bit expands to its whole byte.
    always_comb
        for (int b = 0; b < 64; b++) byte_mask[8*b +: 8] = {8{mask[b]}};

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
            address <= 0; beat <= 0; mask <= 0; merged <= 0;
            bvalid <= 0; rvalid <= 0; bresp <= 0; rresp <= 0; rdata <= 0;
            response <= 0;
        end else case (state)
            IDLE: begin
                bvalid <= 0;
                rvalid <= 0;
                if (write) begin
                    address <= awaddr;
                    beat <= wdata;
                    mask <= wstrb;
                    response <= awaddr[31] ? 2'b10 : 2'b00;
                    if (awaddr[31]) begin
                        bvalid <= 1;
                        state <= W_RESP;
                    end else begin
                        if (&wstrb) state <= W_CMD;
                        else state <= RMW_CMD;
                    end
                end else if (read) begin
                    address <= araddr;
                    response <= araddr[31] ? 2'b10 : 2'b00;
                    if (araddr[31]) begin
                        rvalid <= 1;
                        state <= R_RESP;
                    end else begin
                        state <= R_CMD;
                    end
                end
            end
            W_CMD: if (n_cmd_ready) state <= W_DATA;
            W_DATA: if (n_wdata_ready) begin bvalid <= 1; state <= W_RESP; end
            W_RESP: if (bready) begin bvalid <= 0; state <= IDLE; end
            RMW_CMD: if (n_cmd_ready) state <= RMW_DATA;
            RMW_DATA: if (n_rdata_valid) begin
                merged <= (n_rdata_data & ~byte_mask) | (beat & byte_mask);
                state <= RMW_WRITE_CMD;
            end
            RMW_WRITE_CMD: if (n_cmd_ready) state <= RMW_WRITE_DATA;
            RMW_WRITE_DATA: if (n_wdata_ready) begin bvalid <= 1; state <= RMW_RESP; end
            RMW_RESP: if (bready) begin bvalid <= 0; state <= IDLE; end
            R_CMD: if (n_cmd_ready) state <= R_DATA;
            R_DATA: if (n_rdata_valid) begin
                rdata <= n_rdata_data;
                rvalid <= 1;
                state <= R_RESP;
            end
            R_RESP: if (rready) begin rvalid <= 0; state <= IDLE; end
            default: state <= IDLE;
        endcase
    end
    always_comb begin
        bresp = response;
        rresp = response;
    end
endmodule
