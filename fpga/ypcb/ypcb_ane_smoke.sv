// YPCB (XC7K480T) smoke test for the M2-matched ANE mac_engine.
//
// DLC10 is a Xilinx cable; it cannot program the Tang Nano Gowin .fs.  This
// wrapper runs the same rtl/core RTL on the attached Kintex-7 and exposes the
// result through a VIO so Vivado can read it over JTAG.
//
// Tests (all use four lanes):
//   0: 1 * 1 x4, bias 0, gain 1.0       -> 4.0  (0x4400)
//   1: 2 * 1 x4, bias 0, gain 1.0       -> 8.0  (0x4800)
//   2: 1 * 1 x4, bias 1.0, gain 0.5     -> 2.5  (0x4100)
//   3: 0.5 * 2 x4, bias 0, gain 1.0     -> 4.0  (0x4400)
//   4: -1 * 1 x4, bias 0, gain 1.0      -> -4.0 (0xC400)
//   5: 16384 * 4 x4, bias 0             -> +Inf (0x7C00)
//   6: 20000 * 1 x4 + bias 20000        -> +Inf (0x7C00)
//   7: -1 * 1 x4, ReLU                 -> +0   (0x0000)
//   8: 1 * 1 x4, gain -2.5              -> -10  (0xC900)
module ypcb_ane_smoke (
    input  logic       SYS_CLK,
    output logic [2:0] led
);
    logic [7:0] por = 8'd0;
    logic       rst_n = 1'b0;
    always_ff @(posedge SYS_CLK) begin
        if (por != 8'hFF) begin
            por   <= por + 8'd1;
            rst_n <= 1'b0;
        end else begin
            rst_n <= 1'b1;
        end
    end

    typedef enum logic [1:0] {S_IDLE, S_ISSUE, S_WAIT, S_DONE} state_e;
    state_e      state;
    logic [3:0]  test_idx;
    logic        pass;
    logic        done;
    logic [15:0] last_result;

    logic [15:0] x_lane, w_lane, bias, gain, expected;
    logic [1:0]  act;

    always_comb begin
        x_lane = 16'h3C00; w_lane = 16'h3C00; bias = 16'h0000; gain = 16'h3C00; act = 2'd0; expected = 16'h4400;
        case (test_idx)
            3'd0: begin
                x_lane = 16'h3C00; w_lane = 16'h3C00; bias = 16'h0000; gain = 16'h3C00;
                act = 2'd0; expected = 16'h4400;          // 4.0
            end
            3'd1: begin
                x_lane = 16'h4000; w_lane = 16'h3C00; bias = 16'h0000; gain = 16'h3C00;
                act = 2'd0; expected = 16'h4800;          // 8.0
            end
            3'd2: begin
                x_lane = 16'h3C00; w_lane = 16'h3C00; bias = 16'h3C00; gain = 16'h3800;
                act = 2'd0; expected = 16'h4100;          // (4 + 1) * 0.5 = 2.5
            end
            3'd3: begin
                x_lane = 16'h3800; w_lane = 16'h4000; bias = 16'h0000; gain = 16'h3C00;
                act = 2'd0; expected = 16'h4400;          // 0.5 * 2 * 4 = 4.0
            end
            4'd4: begin
                x_lane = 16'hBC00; w_lane = 16'h3C00; bias = 16'h0000; gain = 16'h3C00;
                act = 2'd0; expected = 16'hC400;          // -1 * 1 * 4 = -4.0
            end
            4'd5: begin
                x_lane = 16'h7000; w_lane = 16'h4400; bias = 16'h0000; gain = 16'h3C00;
                act = 2'd0; expected = 16'h7C00;          // overflow -> +Inf
            end
            4'd6: begin
                x_lane = 16'h74E2; w_lane = 16'h3C00; bias = 16'h74E2; gain = 16'h3C00;
                act = 2'd0; expected = 16'h7C00;          // bias + products overflow -> +Inf
            end
            4'd7: begin
                x_lane = 16'hBC00; w_lane = 16'h3C00; bias = 16'h0000; gain = 16'h3C00;
                act = 2'd1; expected = 16'h0000;          // ReLU(-4) -> +0
            end
            4'd8: begin
                x_lane = 16'h3C00; w_lane = 16'h3C00; bias = 16'h0000; gain = 16'hC100;
                act = 2'd0; expected = 16'hC900;          // 4 * -2.5 = -10
            end
            default: begin
                x_lane = 16'h0000; w_lane = 16'h0000; bias = 16'h0000; gain = 16'h3C00;
                act = 2'd0; expected = 16'h0000;
            end
        endcase
    end

    logic        valid_in, in_last, ready_in;
    logic [15:0] mac_result;
    logic        mac_valid, mac_last;

    logic [15:0] zero_lut [0:15];
    logic [15:0] zero_knots [0:32];
    always_comb begin
        for (int k = 0; k < 16; k++) zero_lut[k] = 16'h0000;
        for (int k = 0; k < 33; k++) zero_knots[k] = 16'h0000;
    end

    mac_engine u_mac (
        .clk          (SYS_CLK),
        .rst_n        (rst_n),
        .valid_in     (valid_in),
        .ready_in     (ready_in),
        .in_last      (in_last),
        .x_in         ({4{x_lane}}),
        .w_fp16_in    ({4{w_lane}}),
        .w_nibble_in  (16'h0000),
        .sparse_mask_in(4'hF),
        .weight_fmt   (2'd0),
        .lut          (zero_lut),
        .gain_in      (gain),
        .bias_in      (bias),
        .act_mode     (act),
        .lut_scale    (16'h3C00),
        .lut_offset   (16'h0000),
        .knots        (zero_knots),
        .mac_result   (mac_result),
        .mac_valid    (mac_valid),
        .mac_last     (mac_last)
    );

    always_ff @(posedge SYS_CLK or negedge rst_n) begin
        if (!rst_n) begin
            state       <= S_IDLE;
            test_idx    <= 4'd0;
            pass        <= 1'b1;
            done        <= 1'b0;
            last_result <= 16'h0000;
            valid_in    <= 1'b0;
            in_last     <= 1'b0;
        end else begin
            valid_in <= 1'b0;
            in_last  <= 1'b0;
            case (state)
                S_IDLE: begin
                    if (test_idx >= 4'd9) begin
                        done  <= 1'b1;
                        state <= S_DONE;
                    end else if (ready_in) begin
                        valid_in <= 1'b1;
                        in_last  <= 1'b1;
                        state    <= S_WAIT;
                    end
                end
                S_WAIT: begin
                    if (mac_valid && mac_last) begin
                        last_result <= mac_result;
                        if (mac_result != expected) pass <= 1'b0;
                        test_idx <= test_idx + 4'd1;
                        state    <= S_IDLE;
                    end
                end
                S_DONE: begin
                    valid_in <= 1'b0;
                    in_last  <= 1'b0;
                end
                default: state <= S_IDLE;
            endcase
        end
    end

    vio_0 u_vio (
        .clk       (SYS_CLK),
        .probe_in0 (pass),
        .probe_in1 (last_result),
        .probe_in2 (test_idx),
        .probe_in3 (done)
    );

    assign led = {done, pass, ~rst_n};
endmodule
