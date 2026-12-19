module ane_fp16_unpack (
    input  logic        clk,
    input  logic        rst_n,

    // Upstream handshake & data (From Memory/DMA)
    input  logic        valid_in,
    output logic        ready_in,
    input  logic [15:0] x_in,
    input  logic [15:0] w_fp16_in,
    input  logic [3:0]  w_nibble_in,
    input  logic        sparse_mask_in,
    input  logic [1:0]  weight_fmt,      
    input  logic        op_is_mac,      
    input  logic [15:0] lut [0:15],      


    output logic        valid_out,
    input  logic        ready_out,
    output logic [15:0] x_out,
    output logic [15:0] w_out
);


    logic [15:0] raw_w;
    logic [15:0] x_clean;
    logic [15:0] w_clean;

    always_comb begin
        unique case(weight_fmt)
        0: raw_w = w_fp16_in;
        1: raw_w = lut[w_nibble_in];
        2: raw_w = sparse_mask_in ? w_fp16_in : 16'h0000;
        default: raw_w = 16'h0000;
        endcase
    end


    function automatic logic [15:0] clean_fp16(input logic [15:0] val, input logic mac_mode);


        if (val[14:10] == 5'b11111 && val[9:0] != 0) return 16'h7C00;
        if (val[14:10] == 5'b00000 && val[9:0] != 0 && mac_mode) return 16'h0000;
        return val;
    endfunction


    always_comb begin
        x_clean = clean_fp16(x_in, op_is_mac);
        w_clean = clean_fp16(raw_w, op_is_mac);
    end


    assign ready_in = ready_out || !valid_out;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin

            valid_out <= 1'b0;
        end else begin


if(ready_in)begin
            x_out <= x_clean;
            w_out <= w_clean;
            valid_out <= valid_in;
end
        end
    end
endmodule
