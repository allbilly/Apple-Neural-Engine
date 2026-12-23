// YPCB (XC7K480T) M1/H13 smoke test for the restored 4-lane ANE mac_engine.
//
// The board SYS_CLK is 50 MHz.  The M1 datapath is deeper than M2, so this top
// divides SYS_CLK by 4 and runs the ANE engine at 12.5 MHz.  The VIO is in the
// same 12.5 MHz domain so Vivado can read pass/result over DLC10 JTAG.
module ypcb_m1_smoke (
    input  logic       SYS_CLK,
    output logic [2:0] led
);
    // 50 MHz / 4 = 12.5 MHz core clock, through a global buffer.
    logic [1:0] div = 2'd0;
    logic       clk_core_raw = 1'b0;
    always_ff @(posedge SYS_CLK) begin
        div          <= div + 2'd1;
        clk_core_raw <= div[1];
    end
    logic clk_core;
    BUFG u_bufg (.I(clk_core_raw), .O(clk_core));

    logic [7:0] por = 8'd0;
    logic       rst_n = 1'b0;
    always_ff @(posedge clk_core) begin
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

    logic [63:0] x_bus, w_bus;
`ifdef FREEANE_SMOKE
    // First four terms of m1_raw.npz (remaining weights all zero).
    logic [15:0] bias, gain, expected;
    logic [1:0] act;
    always_comb begin
        x_bus = {4{16'h3c00}};
        w_bus = 64'h0000_f400_7400_7400;
        gain = 16'h3c00; bias = 0; act = 0;
        case (test_idx)
            0: expected = 16'h7c00;
            1: begin x_bus = {4{16'hbc00}}; expected = 16'hf400; end
            2: begin w_bus = 64'h0000_7400_f400_7400; expected = 16'h7400; end
            3: begin x_bus = {4{16'h5c00}}; expected = 0; end
            4: begin w_bus = 64'h0080; expected = 16'h0100; end
            5: begin w_bus = 64'h1000_3c00; expected = 16'h3c01; end
            6: begin w_bus = 64'h9000_bc00; expected = 16'hbc01; end
            7: begin w_bus = 64'h77ff; expected = 16'h77ff; end
            8: begin w_bus = 64'h7800; expected = 16'h7c00; end
            default: expected = 0;
        endcase
    end
`else
    // M1 expected values.  Test 2 differs from M2: M1 adds bias after
    // conversion, so (4 * 0.5) + 1 = 3.0, not (4 + 1) * 0.5 = 2.5.
    logic [15:0] x_lane, w_lane, bias, gain, expected;
    logic [1:0]  act;

    always_comb begin
        x_lane = 16'h3C00; w_lane = 16'h3C00; bias = 16'h0000; gain = 16'h3C00; act = 2'd0; expected = 16'h4400;
        case (test_idx)
            4'd0: begin
                x_lane = 16'h3C00; w_lane = 16'h3C00; bias = 16'h0000; gain = 16'h3C00;
                act = 2'd0; expected = 16'h4400;          // 4.0
            end
            4'd1: begin
                x_lane = 16'h4000; w_lane = 16'h3C00; bias = 16'h0000; gain = 16'h3C00;
                act = 2'd0; expected = 16'h4800;          // 8.0
            end
            4'd2: begin
                x_lane = 16'h3C00; w_lane = 16'h3C00; bias = 16'h3C00; gain = 16'h3800;
                act = 2'd0; expected = 16'h4200;          // 4*0.5 + 1 = 3.0
            end
            4'd3: begin
                x_lane = 16'h3800; w_lane = 16'h4000; bias = 16'h0000; gain = 16'h3C00;
                act = 2'd0; expected = 16'h4400;          // 0.5 * 2 * 4 = 4.0
            end
            4'd4: begin
                x_lane = 16'hBC00; w_lane = 16'h3C00; bias = 16'h0000; gain = 16'h3C00;
                act = 2'd0; expected = 16'hC400;          // -4.0
            end
            4'd5: begin
                x_lane = 16'h7000; w_lane = 16'h4400; bias = 16'h0000; gain = 16'h3C00;
                act = 2'd0; expected = 16'h7C00;          // overflow -> +Inf
            end
            4'd6: begin
                x_lane = 16'h74E2; w_lane = 16'h3C00; bias = 16'h74E2; gain = 16'h3C00;
                act = 2'd0; expected = 16'h7C00;          // dot overflow, then bias -> +Inf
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

    assign x_bus = {4{x_lane}};
    assign w_bus = {4{w_lane}};
`endif
    logic        valid_in, in_last, ready_in;
    logic [15:0] mac_result;
    logic        mac_valid, mac_last;
`ifndef FREEANE_SMOKE
    logic cfg_error;
`endif

    logic [15:0] zero_lut [0:15];
    logic [15:0] zero_knots [0:32];
    always_comb begin
        for (int k = 0; k < 16; k++) zero_lut[k] = 16'h0000;
        for (int k = 0; k < 33; k++) zero_knots[k] = 16'h0000;
    end

`ifdef FREEANE_SMOKE
    mac_engine #(.FREEANE_LINEAR(1)) u_mac (
`else
    mac_engine u_mac (
`endif
        .clk            (clk_core),
        .rst_n          (rst_n),
        .valid_in       (valid_in),
        .ready_in       (ready_in),
        .in_last        (in_last),
        .x_in           (x_bus),
        .w_fp16_in      (w_bus),
        .w_nibble_in    (16'h0000),
        .sparse_mask_in (4'hF),
        .weight_fmt     (2'd0),
        .lut            (zero_lut),
        .gain_in        (gain),
        .bias_in        (bias),
        .act_mode       (act),
        .lut_scale      (16'h3C00),
        .lut_offset     (16'h0000),
        .knots          (zero_knots),
        .mac_result     (mac_result),
        .mac_valid      (mac_valid),
`ifndef FREEANE_SMOKE
        .cfg_error      (cfg_error),
`endif
        .mac_last       (mac_last)
    );

    always_ff @(posedge clk_core or negedge rst_n) begin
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
`ifndef FREEANE_SMOKE
            if (cfg_error) pass <= 0;
`endif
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
        .clk       (clk_core),
        .probe_in0 (pass),
        .probe_in1 (last_result),
        .probe_in2 (test_idx),
        .probe_in3 (done)
    );

    assign led = {done, pass, ~rst_n};
endmodule
