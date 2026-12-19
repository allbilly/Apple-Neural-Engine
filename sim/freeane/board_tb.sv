// Only for RTL simulation: replace Xilinx clock buffer and VIO.
module BUFG(input logic I, output logic O);
    assign O = I;
endmodule
module vio_0(input logic clk, probe_in0, probe_in3,
             input logic [15:0] probe_in1, input logic [3:0] probe_in2);
    always @(posedge clk) if (probe_in3) begin
        if (!probe_in0 || probe_in2 != 9 || probe_in1 != 16'h7c00)
            $fatal(1, "VIO mismatch");
        $display("FreeANE board simulation: 9/9");
        $finish;
    end
endmodule
module board_tb;
    logic clk = 0;
    wire [2:0] led;
    ypcb_m1_smoke board(.SYS_CLK(clk), .led(led));
    always #1 clk = ~clk;
    initial #8000 $fatal(1, "board timeout");
endmodule
