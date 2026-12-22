// Single-outstanding AXI4 slave with INCR bursts, 32-bit data, for bulk_replay.
//
// Same register map as bulk_axi.  A write burst streams bank words in order:
// each 64-bit bank word is still committed by its low/high 32-bit pair.  A
// read burst returns consecutive words: the status registers at 0x0..0x1c
// and result pairs above 0x1000.  One address channel is active at a time.
module bulk_axi4 (
    input logic clk, rst_n,
    // write address
    input  logic [31:0] awaddr,
    input  logic [7:0]  awlen,
    input  logic        awvalid,
    output logic        awready,
    // write data
    input  logic [31:0] wdata,
    input  logic [3:0]  wstrb,
    input  logic        wlast,
    input  logic        wvalid,
    output logic        wready,
    // write response
    output logic [1:0]  bresp,
    output logic        bvalid,
    input  logic        bready,
    // read address
    input  logic [31:0] araddr,
    input  logic [7:0]  arlen,
    input  logic        arvalid,
    output logic        arready,
    // read data
    output logic [31:0] rdata,
    output logic [1:0]  rresp,
    output logic        rvalid,
    output logic        rlast,
    input  logic        rready,
    output logic busy, done, fault
);
    // ---- replay engine and register file ----
    logic pending;
    logic [31:0] w_addr, low;
    logic [17:0] low_addr;
    logic [5:0] rows, columns;
    logic [12:0] pitch_k;
    logic invalid, result_valid;
    logic [31:0] result_bits, result_index, cycles, passed, failed, first_index;
    logic [15:0] expected, actual;
    assign fault = invalid || failed != 0;

    (* ram_style="block" *) logic [31:0] results [0:511];

    // ---- write channel ----
    logic        aw_active, w_bad;
    logic [7:0]  w_len, w_count;
    logic        write_word;
    wire allowed = !busy && wstrb == 4'hf && w_addr[1:0] == 0;
    wire wide = (w_addr >= 'h40000 && w_addr < 'hA0000) ||
                (w_addr >= 'hC0000 && w_addr < 'hE0000);
    wire reference = w_addr >= 'h100000 && w_addr < 'h100800;
    wire match_high = pending && w_addr[2] && w_addr[20:3] == low_addr;
    wire load = write_word && allowed && (reference || (wide && match_high));
    wire start = write_word && allowed && w_addr == 0 && wdata == 1 && !pending;
    wire [1:0] bank = w_addr[19:18] - 2'd1;

    assign awready = rst_n && !aw_active && !bvalid;
    assign wready  = rst_n && aw_active && !bvalid;
    assign write_word = wvalid && wready;

    // ---- read channel ----
    logic        r_active, r_pair;
    logic [7:0]  r_len, r_count;
    logic [31:0] r_addr;
    logic [31:0] pair_q, r_data_q;
    logic [1:0]  r_resp_q;
    logic        r_phase;              // 0: request the memory word, 1: return it
    assign arready = rst_n && !r_active && !rvalid;
    assign rvalid = r_active && r_phase;
    assign rlast = rvalid && r_count == r_len;

    bulk_replay replay (
        .clk, .rst_n, .start, .load, .bank,
        .addr(reference ? {6'b0, w_addr[10:2]} : w_addr[17:3]),
        .data(reference ? {32'b0, wdata} : {wdata, low}),
        .pitch_k, .columns({9'b0, columns}), .rows, .busy, .done, .invalid,
        .result_valid, .result_bits, .result_index,
        .cycles, .passed, .failed, .first_index, .expected, .actual
    );

    always_ff @(posedge clk) begin
        if (result_valid) results[result_index[9:1]] <= result_bits;
        if (r_active && !r_phase) pair_q <= results[r_addr[10:2]];
    end

    function automatic logic [31:0] register_value(input logic [31:0] a);
        case (a)
            0:  return {29'b0, invalid, done, busy};
            4:  return {3'b0, pitch_k, 2'b0, columns, 2'b0, rows};
            8:  return cycles;
            12: return passed;
            16: return failed;
            20: return first_index;
            24: return {actual, expected};
            28: return 32'h414e4501;
            default: return 0;
        endcase
    endfunction

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            pending <= 0;
            aw_active <= 0; bvalid <= 0; bresp <= 0;
            w_len <= 0; w_count <= 0; w_addr <= 0; w_bad <= 0;
            rows <= 0; columns <= 0; pitch_k <= 0;
            r_active <= 0; r_phase <= 0; r_len <= 0; r_count <= 0;
            r_addr <= 0; r_data_q <= 0; r_resp_q <= 0; r_pair <= 0;
        end else begin
            // ---- write address ----
            if (awvalid && awready) begin
                w_addr <= awaddr;
                w_len <= awlen;
                w_count <= 0;
                w_bad <= 0;
                aw_active <= 1;
            end
            // ---- write data ----
            if (write_word) begin
                pending <= 0;
                w_addr <= w_addr + 4;
                w_count <= w_count + 1;
                if (allowed) begin
                    if (w_addr == 4 && (wdata & 32'he000c0c0) == 0) begin
                        rows <= wdata[5:0];
                        columns <= wdata[13:8];
                        pitch_k <= wdata[28:16];
                    end else if (wide && !w_addr[2]) begin
                        low <= wdata;
                        low_addr <= w_addr[20:3];
                        pending <= 1;
                    end
                end else w_bad <= 1;
                if (wlast || w_count == w_len) begin
                    aw_active <= 0;
                    bvalid <= 1;
                    bresp <= (w_bad || !allowed) ? 2'b10 : 2'b00;
                end
            end
            if (bvalid && bready) bvalid <= 0;

            // ---- read address ----
            if (arvalid && arready) begin
                r_addr <= araddr;
                r_len <= arlen;
                r_count <= 0;
                r_active <= 1;
                r_phase <= 0;
            end
            // ---- read data: one memory cycle, then one returned word ----
            if (r_active && !r_phase) begin
                r_phase <= 1;
                if (r_addr[31:11] == 2 && r_addr[1:0] == 0 && done &&
                    {22'b0, r_addr[10:2], 1'b0} < passed + failed) begin
                    r_pair <= 1;
                    r_resp_q <= 2'b00;
                end else begin
                    r_pair <= 0;
                    r_resp_q <= 2'b00;
                    r_data_q <= 0;
                    if (r_addr < 32'h1000 && r_addr[1:0] == 0) r_data_q <= register_value(r_addr);
                    else r_resp_q <= 2'b10;
                end
            end
            if (rvalid && rready) begin
                r_phase <= 0;
                if (r_count == r_len) r_active <= 0;
                else begin
                    r_addr <= r_addr + 4;
                    r_count <= r_count + 1;
                end
            end
        end
    end

    assign rdata = r_pair ? pair_q : r_data_q;
    assign rresp = r_resp_q;
endmodule
