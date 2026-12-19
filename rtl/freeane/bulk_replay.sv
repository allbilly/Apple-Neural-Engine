// Reloadable matrix tile. Write banks while idle, then hold dimensions
// stable through done. One synchronous read per two controller clocks.
module bulk_replay (
    input logic clk, rst_n, start, load,
    input logic [1:0] bank,
    input logic [14:0] addr,
    input logic [63:0] data,
    input logic [12:0] pitch_k,
    input logic [14:0] columns,
    input logic [5:0] rows,
    output logic busy, done, invalid,
    output logic result_valid,
    output logic [31:0] result_bits, result_index,
    output logic [31:0] cycles, passed, failed, first_index,
    output logic [15:0] expected, actual
);
    // Fixed stride of 1024 beats per row or column pair.
    (* ram_style="block" *) logic [63:0] inputs_mem [0:32767];
    (* ram_style="block" *) logic [63:0] even_mem [0:16383];
    (* ram_style="block" *) logic [63:0] odd_mem [0:16383];
    (* ram_style="block" *) logic [31:0] reference_mem [0:511];
    logic [63:0] x, w0, w1;
    logic [31:0] ref_pair, result, index_q;
    logic [15:0] y [0:1];
    logic [12:0] k;
    logic [14:0] col, out_col;
    logic [5:0] row, out_row;
    logic reading, writing, finished, valid, compare;
    wire legal = rows > 0 && rows <= 32 && columns > 0 && columns <= 32
                 && !columns[0] && pitch_k > 0 && pitch_k <= 4096 && pitch_k[1:0] == 0;
    wire go = start && !busy && legal && !load;
    linear_engine engine (
        .clk, .rst_n, .start(go), .data_valid(valid), .pitch_k, .columns, .rows,
        .x, .w0, .w1, .reading, .writing, .done(finished),
        .k, .col, .out_col, .row, .out_row, .y
    );
    always_ff @(posedge clk) begin
        if (load && !busy) begin
            case (bank)
                0: inputs_mem[addr] <= data;
                1: even_mem[addr[13:0]] <= data;
                2: odd_mem[addr[13:0]] <= data;
                3: reference_mem[addr[8:0]] <= data[31:0];
            endcase
        end
        x <= inputs_mem[{row[4:0], k[11:2]}];
        w0 <= even_mem[{col[4:1], k[11:2]}];
        w1 <= odd_mem[{col[4:1], k[11:2]}];
        ref_pair <= reference_mem[{out_row[4:0], out_col[4:1]}];
        result <= {y[1], y[0]};
        index_q <= 32'(out_row)*32'(columns) + 32'(out_col);
    end
    wire bad0 = result[15:0] != ref_pair[15:0];
    assign result_valid = busy && compare;
    assign result_bits = result;
    assign result_index = index_q;
    wire bad1 = result[31:16] != ref_pair[31:16];
    wire [31:0] errors = 32'(bad0) + 32'(bad1);
    always_ff @(posedge clk) begin
        if (!rst_n || (start && !busy)) begin
            busy <= rst_n && go;
            done <= 0;
            invalid <= rst_n && !go;
            valid <= 0;
            compare <= 0;
            cycles <= 0;
            passed <= 0;
            failed <= 0;
            first_index <= '1;
            expected <= 0;
            actual <= 0;
        end else if (busy) begin
            valid <= reading && !valid;
            compare <= writing;
            cycles <= cycles + 1;
            if (compare) begin
                passed <= passed + 2 - errors;
                failed <= failed + errors;
                if (failed == 0 && errors != 0) begin
                    first_index <= index_q + 32'(!bad0);
                    expected <= bad0 ? ref_pair[15:0] : ref_pair[31:16];
                    actual <= bad0 ? result[15:0] : result[31:16];
                end
            end
            if (finished) begin
                busy <= 0;
                done <= 1;
            end
        end
    end
endmodule
