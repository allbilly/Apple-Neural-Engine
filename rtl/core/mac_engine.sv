// Pipelined M2 ANE 4-Lane MAC Engine (PLAN.md Section 2)
//   S0: Unpack & weight decode (`ane_fp16_unpack`)
//   S1: 4x lane `m2_prod` + bias `m2_prod(bias_in, 1.0)` (registered)
//   S2: Fixed-point integer accumulator (`m2_accum`, registered feedback loop)
//   S3: Fixed-point -> fp16 output converter (`m2_to_fp16`, registered)
//   S4: Post-conversion scale + ReLU/LUT epilogue (`ane_epilogue_goc`, registered output)
module mac_engine #(
    parameter bit FREEANE_LINEAR = 0
) (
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

    // Epilogue & bias configuration
    input  logic [15:0] gain_in,         // Post-conversion scale (Rule 9; 0x3C00 = 1.0)
    input  logic [15:0] bias_in,         // Loaded into accumulator on first beat (Rule 5)
    input  logic [1:0]  act_mode,        // 0=Bypass, 1=ReLU, 2=33-Knot LUT
    input  logic [15:0] lut_scale,
    input  logic [15:0] lut_offset,
    input  logic [15:0] knots [0:32],

    // Downstream accumulated output
    output logic [15:0] mac_result,      // Post-epilogue fp16 output
    output logic        mac_valid,       // High when output beat is valid
    output logic        mac_last         // High when `mac_result` is the final dot-product result
);

    // -------------------------------------------------------------------------
    // Stage S0: 4-Lane Weight Decode & Input Unpack (1 cycle)
    // -------------------------------------------------------------------------
    logic [3:0]  lane_valid_out;
    logic [3:0]  lane_ready_in;
    logic [63:0] s0_x_bus;
    logic [63:0] s0_w_bus;
    logic        s0_valid;
    logic        s0_last;
    logic [15:0] s0_bias;

    assign ready_in = &lane_ready_in;
    assign s0_valid = &lane_valid_out;

    genvar i;
    generate
        for (i = 0; i < 4; i++) begin : gen_unpack
            ane_fp16_unpack u_unpack (
                .clk           (clk),
                .rst_n         (rst_n),
                .valid_in      (valid_in),
                .ready_in      (lane_ready_in[i]),
                .x_in          (x_in[16*i +: 16]),
                .w_fp16_in     (w_fp16_in[16*i +: 16]),
                .w_nibble_in   (w_nibble_in[4*i +: 4]),
                .sparse_mask_in(sparse_mask_in[i]),
                .weight_fmt    (weight_fmt),
                .lut           (lut),
                .valid_out     (lane_valid_out[i]),
                .ready_out     (1'b1),
                .x_out         (s0_x_bus[16*i +: 16]),
                .w_out         (s0_w_bus[16*i +: 16])
            );
        end
    endgenerate

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s0_last <= 1'b0;
            s0_bias <= 16'h0000;
        end else if (ready_in) begin
            s0_last <= valid_in ? in_last : 1'b0;
            if (valid_in) begin
                s0_bias <= bias_in;
            end
        end
    end

    // -------------------------------------------------------------------------
    // Stage S1: 4x Lane `m2_prod` + Bias `m2_prod(bias, 1.0)` (1 cycle)
    // -------------------------------------------------------------------------
    logic signed [33:0] comb_p [4];
    logic [3:0]         comb_inf;
    logic [3:0]         comb_inf_neg;
    logic signed [33:0] comb_bias_units;
    logic               comb_bias_inf;
    logic               comb_bias_inf_neg;

    generate
        for (i = 0; i < 4; i++) begin : gen_prod
            m2_prod u_prod (
                .x      (s0_x_bus[16*i +: 16]),
                .w      (s0_w_bus[16*i +: 16]),
                .p      (comb_p[i]),
                .inf    (comb_inf[i]),
                .inf_neg(comb_inf_neg[i])
            );
        end
    endgenerate

    m2_prod u_bias_prod (
        .x      (s0_bias),
        .w      (16'h3C00),     // fp16 1.0
        .p      (comb_bias_units),
        .inf    (comb_bias_inf),
        .inf_neg(comb_bias_inf_neg)
    );

    logic               s1_valid;
    logic               s1_last;
    logic signed [33:0] s1_p [4];
    logic [3:0]         s1_inf;
    logic [3:0]         s1_inf_neg;
    logic signed [33:0] s1_bias_units;
    logic               s1_bias_inf;
    logic               s1_bias_inf_neg;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1_valid        <= 1'b0;
            s1_last         <= 1'b0;
            s1_inf          <= 4'd0;
            s1_inf_neg      <= 4'd0;
            s1_bias_units   <= 34'sd0;
            s1_bias_inf     <= 1'b0;
            s1_bias_inf_neg <= 1'b0;
            for (int k = 0; k < 4; k++) begin
                s1_p[k] <= 34'sd0;
            end
        end else begin
            s1_valid <= s0_valid;
            s1_last  <= s0_valid ? s0_last : 1'b0;
            if (s0_valid) begin
                for (int k = 0; k < 4; k++) begin
                    // A single overflowing product participates in Inf + -Inf
                    // cancellation even when both operands were finite.
                    if (FREEANE_LINEAR && (comb_p[k] >= 34'sd2147483648 ||
                                           comb_p[k] <= -34'sd2147483648)) begin
                        s1_p[k] <= '0;
                        s1_inf[k] <= 1'b1;
                        s1_inf_neg[k] <= comb_p[k][33];
                    end else begin
                        s1_p[k] <= comb_p[k];
                        s1_inf[k] <= comb_inf[k];
                        s1_inf_neg[k] <= comb_inf_neg[k];
                    end
                end
                s1_bias_units   <= comb_bias_units;
                s1_bias_inf     <= comb_bias_inf;
                s1_bias_inf_neg <= comb_bias_inf_neg;
            end
        end
    end

    // -------------------------------------------------------------------------
    // Stage S2: Fixed-Point Accumulator Loop (`m2_accum`, 1 cycle)
    // -------------------------------------------------------------------------
    logic               clear_next;
    logic               s2_valid;
    logic               s2_last;
    logic signed [31:0] acc_units;
    logic [1:0]         acc_st;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            clear_next <= 1'b1;
            s2_valid   <= 1'b0;
            s2_last    <= 1'b0;
        end else begin
            s2_valid <= s1_valid;
            s2_last  <= s1_valid ? s1_last : 1'b0;
            if (s1_valid) begin
                clear_next <= s1_last;
            end
        end
    end

    m2_accum #(.SIGNED_MIN_FINITE(FREEANE_LINEAR)) u_accum (
        .clk         (clk),
        .rst_n       (rst_n),
        .valid       (s1_valid),
        .first       (clear_next),
        .bias_units  (s1_bias_units),
        .bias_inf    (s1_bias_inf),
        .bias_inf_neg(s1_bias_inf_neg),
        .p           (s1_p),
        .inf         (s1_inf),
        .inf_neg     (s1_inf_neg),
        .acc         (acc_units),
        .st          (acc_st)
    );

    // -------------------------------------------------------------------------
    // Stage S3: Fixed-Point -> fp16 Converter (`m2_to_fp16`, 1 cycle)
    // -------------------------------------------------------------------------
    logic [15:0] comb_fp16;
    logic [15:0] s3_fp16;
    logic        s3_valid;
    logic        s3_last;

    m2_to_fp16 u_conv (
        .acc(acc_units),
        .st (acc_st),
        .y  (comb_fp16)
    );

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s3_fp16  <= 16'h0000;
            s3_valid <= 1'b0;
            s3_last  <= 1'b0;
        end else begin
            s3_valid <= s2_valid;
            s3_last  <= s2_last;
            if (s2_valid) begin
                s3_fp16 <= comb_fp16;
            end
        end
    end

    // -------------------------------------------------------------------------
    // Stage S4: Epilogue Scale + Activation (`ane_epilogue_goc`, 1 cycle)
    // -------------------------------------------------------------------------
    logic [15:0] comb_epi_out;

    ane_epilogue_goc u_epilogue (
        .x_in      (s3_fp16),
        .gain_in   (gain_in),
        .act_mode  (act_mode),
        .lut_scale (lut_scale),
        .lut_offset(lut_offset),
        .knots     (knots),
        .y_out     (comb_epi_out)
    );

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            mac_result <= 16'h0000;
            mac_valid  <= 1'b0;
            mac_last   <= 1'b0;
        end else begin
            mac_valid <= s3_valid;
            mac_last  <= s3_last;
            if (s3_valid) begin
                mac_result <= comb_epi_out;
            end
        end
    end

endmodule
