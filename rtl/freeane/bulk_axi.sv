// Single-outstanding AXI4-Lite slave. Byte addresses, full 32-bit writes.
// A 64-bit bank word is committed only by a matching low/high write pair.
module bulk_axi (
    input logic clk, rst_n,
    input logic [31:0] awaddr, wdata, araddr,
    input logic [3:0] wstrb,
    input logic awvalid, wvalid, bready, arvalid, rready,
    output logic awready, wready, bvalid, arready, rvalid,
    output logic [1:0] bresp, rresp,
    output logic [31:0] rdata,
    output logic busy, done, fault
);
    logic have_addr, have_data, pending;
    logic [31:0] address, value, low;
    logic [3:0] strobes;
    logic [17:0] low_addr;
    logic [5:0] rows, columns;
    logic [12:0] pitch_k;
    logic invalid, result_valid;
    logic [31:0] result_bits, result_index, cycles, passed, failed, first_index;
    logic [15:0] expected, actual;
    assign fault = invalid || failed != 0;
    assign awready = rst_n && !have_addr && !bvalid;
    assign wready = rst_n && !have_data && !bvalid;
    assign arready = rst_n && !rvalid;
    wire write = have_addr && have_data;
    wire allowed = !busy && strobes == 4'hf && address[1:0] == 0;
    wire wide = (address >= 'h40000 && address < 'hA0000) ||
                (address >= 'hC0000 && address < 'hE0000);
    wire reference = address >= 'h100000 && address < 'h100800;
    wire match_high = pending && address[2] && address[20:3] == low_addr;
    wire load = write && allowed && (reference || (wide && match_high));
    wire start = write && allowed && address == 0 && value == 1 && !pending;
    wire [1:0] bank = address[19:18] - 2'd1;
    bulk_replay replay (
        .clk, .rst_n, .start, .load, .bank,
        .addr(reference ? {6'b0, address[10:2]} : address[17:3]),
        .data(reference ? {32'b0, value} : {value, low}),
        .pitch_k, .columns({9'b0, columns}), .rows, .busy, .done, .invalid,
        .result_valid, .result_bits, .result_index,
        .cycles, .passed, .failed, .first_index, .expected, .actual
    );

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            have_addr <= 0;
            have_data <= 0;
            pending <= 0;
            bvalid <= 0;
            bresp <= 0;
            rows <= 0;
            columns <= 0;
            pitch_k <= 0;
        end else begin
            if (awvalid && awready) begin
                address <= awaddr;
                have_addr <= 1;
            end
            if (wvalid && wready) begin
                value <= wdata;
                strobes <= wstrb;
                have_data <= 1;
            end
            if (bvalid && bready) bvalid <= 0;
            if (write) begin
                have_addr <= 0;
                have_data <= 0;
                bvalid <= 1;
                bresp <= 2'b10;
                pending <= 0;
                if (allowed) begin
                    if (address == 4 && (value & 32'he000c0c0) == 0) begin
                        rows <= value[5:0];
                        columns <= value[13:8];
                        pitch_k <= value[28:16];
                        bresp <= 0;
                    end else if (wide && !address[2]) begin
                        low <= value;
                        low_addr <= address[20:3];
                        pending <= 1;
                        bresp <= 0;
                    end else if (load || start) bresp <= 0;
                end
            end
        end
    end

    // Synchronous result RAM; never expose stale pairs outside a completed tile.
    (* ram_style="block" *) logic [31:0] results [0:511];
    logic [31:0] pair_q, reg_q;
    logic read_pair;
    assign rdata = read_pair ? pair_q : reg_q;
    always_ff @(posedge clk) begin
        if (result_valid) results[result_index[9:1]] <= result_bits;
        if (arvalid && arready) pair_q <= results[araddr[10:2]];
    end
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            rvalid <= 0;
            rresp <= 0;
            read_pair <= 0;
            reg_q <= 0;
        end else begin
            if (rvalid && rready) rvalid <= 0;
            if (arvalid && arready) begin
                rvalid <= 1;
                rresp <= 0;
                read_pair <= 0;
                case (araddr)
                    0: reg_q <= {29'b0, invalid, done, busy};
                    4: reg_q <= {3'b0, pitch_k, 2'b0, columns, 2'b0, rows};
                    8: reg_q <= cycles;
                    12: reg_q <= passed;
                    16: reg_q <= failed;
                    20: reg_q <= first_index;
                    24: reg_q <= {actual, expected};
                    28: reg_q <= 32'h414e4501;
                    default: begin
                        reg_q <= 0;
                        if (araddr[31:11] == 2 && araddr[1:0] == 0 && done &&
                            {22'b0, araddr[10:2], 1'b0} < passed + failed)
                            read_pair <= 1;
                        else rresp <= 2'b10;
                    end
                endcase
            end
        end
    end
endmodule
