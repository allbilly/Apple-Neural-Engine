// Tang Nano 20K harness: UART <-> mac_engine (rtl/core), everything at the 27 MHz crystal.
//
// Host -> FPGA frames, little-endian:
//   0x01 bias[16] gain[16] act[8]       latch epilogue config (5 payload bytes)
//   0x02 x0..x3[16] w0..w3[16]          one 4-lane beat       (16 payload bytes)
//   0x03 x0..x3[16] w0..w3[16]          last beat of a dot product
// FPGA -> host: the fp16 result, 2 bytes (lo, hi), once per dot product (mac_last).
// The line idle for ~2.4 ms resets the frame parser: the host resyncs by pausing.
// LEDs (active low): 0 = result sent, 4 = bad stop bit seen, 5 = result overwritten before sent.
module top #(
    parameter int C = 18                 // clocks per UART bit: 27 MHz / 18 = 1.5 Mbaud
) (
    input  logic       clk,
    input  logic       uart_rx_in,
    output logic       uart_tx_out,
    output logic [5:0] led
);
    // ponytail: POR counter only (FF init values, as in tiny-gpu). No button reset.
    /* verilator lint_off PROCASSINIT */
    /* verilator lint_off SYNCASYNCNET */
    logic [3:0] por = 4'd0;
    logic [1:0] rx_s = 2'b11;
    /* verilator lint_on PROCASSINIT */
    logic       rst;
    assign rst = ~&por;
    always_ff @(posedge clk) if (rst) por <= por + 4'd1;
    /* verilator lint_on SYNCASYNCNET */

    // ---------------- UART RX: 2-FF sync, sample mid-bit ----------------
    logic [15:0] rcnt;
    logic [3:0]  rbit;                   // 0 idle, 1..8 data, 9 stop
    logic [7:0]  rsh, rx_byte;
    logic        rx_valid, frame_err;

    always_ff @(posedge clk) begin
        rx_s     <= {rx_s[0], uart_rx_in};
        rx_valid <= 1'b0;
        if (rst) begin
            rbit <= 4'd0; frame_err <= 1'b0;
        end else if (rbit == 4'd0) begin
            // edge seen ~2.5 clk late through the sync: first sample lands mid bit 0
            if (!rx_s[1]) begin rbit <= 4'd1; rcnt <= 16'(C + C / 2 - 1); end
        end else if (rcnt != 16'd0) begin
            rcnt <= rcnt - 16'd1;
        end else begin
            rcnt <= 16'(C - 1);
            if (rbit == 4'd9) begin
                rbit <= 4'd0; rx_byte <= rsh; rx_valid <= rx_s[1];
                if (!rx_s[1]) frame_err <= 1'b1;
            end else begin
                rsh <= {rx_s[1], rsh[7:1]}; rbit <= rbit + 4'd1;
            end
        end
    end

    // ---------------- UART TX ----------------
    logic [9:0]  tsh;
    logic [3:0]  tbits;
    logic [15:0] tcnt;
    logic [7:0]  tx_byte;
    logic        tx_start;

    always_ff @(posedge clk) begin
        if (rst) begin
            tbits <= 4'd0; uart_tx_out <= 1'b1;
        end else if (tbits == 4'd0) begin
            uart_tx_out <= 1'b1;
            // 11 steps: start, 8 data, stop, plus one idle step so the stop bit is a full bit
            if (tx_start) begin tsh <= {1'b1, tx_byte, 1'b0}; tbits <= 4'd11; tcnt <= 16'd0; end
        end else if (tcnt != 16'd0) begin
            tcnt <= tcnt - 16'd1;
        end else begin
            uart_tx_out <= tsh[0]; tsh <= {1'b1, tsh[9:1]};
            tbits <= tbits - 4'd1; tcnt <= 16'(C - 1);
        end
    end

    // ---------------- frame parser -> mac_engine ----------------
    logic [7:0]   op;
    logic [3:0]   n;
    logic [119:0] sh;                    // last 15 payload bytes, newest on top
    logic [16:0]  idle;
    logic         valid_in, in_last;
    logic [63:0]  x_in, w_in;
    logic [15:0]  bias, gain;
    logic [1:0]   act;

    always_ff @(posedge clk) begin
        valid_in <= 1'b0;
        if (rst) begin
            op <= 8'd0; idle <= 17'd0;
            bias <= 16'h0000; gain <= 16'h3C00; act <= 2'd0;
        end else if (rx_valid) begin
            idle <= 17'd0;
            if (op == 8'd0) begin
                op <= (rx_byte >= 8'd1 && rx_byte <= 8'd3) ? rx_byte : 8'd0;
                n  <= 4'd0;
            end else begin
                sh <= {rx_byte, sh[119:8]};
                n  <= n + 4'd1;
                if (op == 8'd1 && n == 4'd4) begin
                    {act, gain, bias} <= {rx_byte[1:0], sh[119:88]};
                    op <= 8'd0;
                end else if (op != 8'd1 && n == 4'd15) begin
                    {w_in, x_in} <= {rx_byte, sh};
                    in_last  <= (op == 8'd3);
                    valid_in <= 1'b1;
                    op       <= 8'd0;
                end
            end
        end else if (&idle) begin
            op <= 8'd0;
        end else begin
            idle <= idle + 17'd1;
        end
    end

    logic [15:0] lut   [0:15];
    logic [15:0] knots [0:32];
    assign lut   = '{default: 16'h0000};
    assign knots = '{default: 16'h0000};

    logic [15:0] mac_result;
    logic        mac_valid, mac_last;

    /* verilator lint_off PINCONNECTEMPTY */
    mac_engine u_mac (
        .clk(clk), .rst_n(~rst),
        .valid_in(valid_in), .ready_in(), .in_last(in_last),
        .x_in(x_in), .w_fp16_in(w_in), .w_nibble_in(16'h0000), .sparse_mask_in(4'hF),
        .weight_fmt(2'd0), .lut(lut),
        .gain_in(gain), .bias_in(bias), .act_mode(act),
        .lut_scale(16'h3C00), .lut_offset(16'h0000), .knots(knots),
        .mac_result(mac_result), .mac_valid(mac_valid), .mac_last(mac_last)
    );
    /* verilator lint_on PINCONNECTEMPTY */

    // ---------------- result -> 2 TX bytes ----------------
    logic [15:0] res;
    logic [1:0]  pend;
    logic        ovf, sent;

    always_ff @(posedge clk) begin
        tx_start <= 1'b0;
        if (rst) begin
            pend <= 2'd0; ovf <= 1'b0; sent <= 1'b0;
        end else if (mac_valid && mac_last) begin
            if (pend != 2'd0) ovf <= 1'b1;
            res <= mac_result; pend <= 2'd2;
        end else if (pend != 2'd0 && tbits == 4'd0 && !tx_start) begin
            tx_byte <= res[7:0]; res <= {8'h00, res[15:8]};
            tx_start <= 1'b1; pend <= pend - 2'd1; sent <= 1'b1;
        end
    end

    assign led = ~{ovf, frame_err, 3'b000, sent};
endmodule
