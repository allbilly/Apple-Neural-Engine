module BUFG(input I, output O);
    assign O = I;
endmodule
module vio_0(input clk, probe_in0, input [15:0] probe_in1,
             input [3:0] probe_in2, input probe_in3);
endmodule

`timescale 1ns/1ps
module tb_smoke;
    bit clk;
    always #10 clk = ~clk;
    ypcb_m1_smoke dut(.SYS_CLK(clk), .led());
    integer count = 0;
    initial begin
        repeat (400) begin
            @(negedge dut.clk_core);
            if (dut.rst_n === 0) begin
                if ({dut.done,dut.test_idx,dut.valid_in,dut.mac_valid,dut.mac_last} !== 0)
                    $fatal(1, "reset failed");
            end else begin
                if (^{dut.rst_n,dut.done,dut.pass,dut.test_idx,dut.valid_in,
                      dut.ready_in,dut.mac_valid,dut.mac_last} === 1'bx)
                    $fatal(1, "unknown control");
                if (dut.cfg_error !== 1'b0) $fatal(1, "valid config rejected");
                if (dut.mac_valid) begin
                    if (!dut.mac_last || ^dut.mac_result === 1'bx ||
                        dut.mac_result !== dut.expected || dut.test_idx != count)
                        $fatal(1, "vector %0d: %h", count, dut.mac_result);
                    count++;
                end
                if (dut.done) begin
                    if (!dut.pass || count != 9 || dut.test_idx != 9 ||
                        dut.last_result !== 16'hc900) $fatal(1, "bad completion");
                    $display("M1 four-state smoke passed");
                    $finish;
                end
            end
        end
        $fatal(1, "timeout");
    end
endmodule
