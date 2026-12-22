
module mac_engine (
    input  logic        clk,
    input  logic        rst_n,


    input  logic        valid_in,
    output logic        ready_in,
    input  logic        in_last,         // 1 on the final 4-lane beat of a dot product
    input  logic [63:0] x_in,            // 4 x fp16 activations
    input  logic [63:0] w_fp16_in,       // 4 x fp16 weights
    input  logic [15:0] w_nibble_in,     // 4 x 4-bit palette indices
    input  logic [3:0]  sparse_mask_in,  // 4 x 1-bit sparsity keep masks
    input  logic [1:0]  weight_fmt,      // 0=fp16, 1=int4 LUT, 2=sparse
    input  logic [15:0] lut [0:15],      // 16-entry fp16 weight palette

    // Epilogue (GOC + Activation / 33-Knot LUT) configuration
    input  logic [15:0] gain_in,
    input  logic [15:0] bias_in,
    input  logic [1:0]  act_mode,        // 0=Bypass, 1=ReLU, 2=33-Knot LUT
    input  logic [15:0] lut_scale,
    input  logic [15:0] lut_offset,
    input  logic [15:0] knots [0:32],

    // Downstream accumulated output
    output logic [15:0] mac_result,      // Post-epilogue fp16 output
    output logic        mac_valid,       // High when accumulator updated this cycle
    output logic        mac_last,        // High when `mac_result` is the final dot-product sum
    output logic        cfg_error        // Sticky: an unsupported configuration was accepted
);


    logic [3:0]  lane_valid_out;
    logic [3:0]  lane_ready_in;
    logic [63:0] clean_x_bus;
    logic [63:0] clean_w_bus;
    logic        s0_valid;
    logic        s0_last;

    assign ready_in = &lane_ready_in;
    assign s0_valid = &lane_valid_out;

    // Unsupported encodings must fail explicitly instead of silently executing
    // as zero weights or a bypass activation.  The flag is sticky until reset.
    logic cfg_invalid;
    // A keep mask has no meaning outside sparse format; a caller that supplies
    // one there expects masking that this engine will not perform.
    always_comb begin
        cfg_invalid = 1;
        case (act_mode)
            0,1,2: case (weight_fmt)
                0,1: if (sparse_mask_in == 4'hf) cfg_invalid = 0;
                2: cfg_invalid = 0;
                default: cfg_invalid = 1;
            endcase
            default: cfg_invalid = 1;
        endcase
    end
    wire issue = valid_in && !cfg_invalid && !cfg_error;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) cfg_error <= 1'b0;
        else if (valid_in && ready_in && cfg_invalid) cfg_error <= 1'b1;
    end

    genvar i;
    generate
        for (i = 0; i < 4; i++) begin : gen_unpack
            ane_fp16_unpack u_unpack (
                .clk           (clk),
                .rst_n         (rst_n),
                .valid_in      (issue),
                .ready_in      (lane_ready_in[i]),
                .x_in          (x_in[16*i +: 16]),
                .w_fp16_in     (w_fp16_in[16*i +: 16]),
                .w_nibble_in   (w_nibble_in[4*i +: 4]),
                .sparse_mask_in(sparse_mask_in[i]),
                .weight_fmt    (weight_fmt),
                .op_is_mac     (1'b1),
                .lut           (lut),
                .valid_out     (lane_valid_out[i]),
                .ready_out     (1'b1),
                .x_out         (clean_x_bus[16*i +: 16]),
                .w_out         (clean_w_bus[16*i +: 16])
            );
        end
    endgenerate


    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s0_last <= 1'b0;
        end else if (ready_in) begin
            s0_last <= issue && in_last;
        end
    end


    logic [16:0] tile_sum_17b;
    logic [31:0] tile_fp32;

    ane_radix4_mac_tile u_tile (
        .x_bus   (clean_x_bus),
        .w_bus   (clean_w_bus),
        .tile_sum(tile_sum_17b)
    );

    ane_fp16_to_fp32 #(
        .FRAC_BITS(11)
    ) u_upcast (
        .fp16_in (tile_sum_17b),
        .fp32_out(tile_fp32)
    );


    logic        clear_next;
    logic [31:0] acc_fp32;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            clear_next <= 1'b1;
            mac_last   <= 1'b0;
        end else if (s0_valid) begin
            clear_next <= s0_last;
            mac_last   <= s0_last;
        end else begin
            mac_last   <= 1'b0;
        end
    end

    ane_wide_accum u_accum (
        .clk      (clk),
        .rst_n    (rst_n),
        .valid_in (s0_valid),
        .clear    (clear_next),
        .fp32_in  (tile_fp32),
        .valid_out(mac_valid),
        .fp32_out (acc_fp32)
    );


    logic [15:0] round_fp16;

    ane_out_round u_round (
        .fp32_in (acc_fp32),
        .fp16_out(round_fp16)
    );

    ane_epilogue_goc u_epilogue (
        .x_in      (round_fp16),
        .gain_in   (gain_in),
        .bias_in   (bias_in),
        .act_mode  (act_mode),
        .lut_scale (lut_scale),
        .lut_offset(lut_offset),
        .knots     (knots),
        .y_out     (mac_result)
    );

endmodule
