// One padded FreeANE submission. Read ports specify a row, K beat and
// adjacent columns in the transposed [K,N] matrix. Write port always ready.
module linear_engine (
    input logic clk, rst_n, start, data_valid,
    input logic [12:0] pitch_k,
    input logic [14:0] columns,
    input logic [5:0] rows,
    input logic [63:0] x, w0, w1,
    output logic reading, writing, done,
    output logic [12:0] k,
    output logic [14:0] col, out_col,
    output logic [5:0] row, out_row,
    output logic [15:0] y [0:1]
);
    logic [1:0] ready, valid, last;
    wire issue = reading && data_valid && (&ready);
    wire final_beat = k + 13'd4 == pitch_k;
    logic [15:0] lut [0:15], knots [0:32];
    assign lut = '{default:0};
    assign knots = '{default:0};
    for (genvar i=0; i<2; i++) begin : engines
        mac_engine #(.FREEANE_LINEAR(1)) mac (
            .clk, .rst_n, .valid_in(issue), .ready_in(ready[i]),
            .in_last(final_beat), .x_in(x), .w_fp16_in(i==0 ? w0 : w1),
            .w_nibble_in('0), .sparse_mask_in('1), .weight_fmt('0), .lut,
            .gain_in(16'h3c00), .bias_in('0), .act_mode('0),
            .lut_scale('0), .lut_offset('0), .knots,
            .mac_result(y[i]), .mac_valid(valid[i]), .mac_last(last[i])
        );
    end
    assign writing = (&valid) && (&last);
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            k <= 0; col <= 0; row <= 0; out_col <= 0; out_row <= 0;
            reading <= 0;
            done <= 0;
        end else if (start) begin
            k <= 0; col <= 0; row <= 0; out_col <= 0; out_row <= 0;
            reading <= 1;
            done <= 0;
        end else begin
            if (issue) begin
                k <= final_beat ? 0 : k + 4;
                if (final_beat) begin
                    if (col + 2 == columns) begin
                        col <= 0;
                        row <= row + 1;
                        if (row + 1 == rows) reading <= 0;
                    end else col <= col + 2;
                end
            end
            if (writing) begin
                if (out_col + 2 == columns) begin
                    out_col <= 0;
                    out_row <= out_row + 1;
                    if (out_row + 1 == rows) done <= 1;
                end else out_col <= out_col + 2;
            end
        end
    end
endmodule
