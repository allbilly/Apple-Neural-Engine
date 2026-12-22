`timescale 1ns/1ps
module tb_dma;
    bit clk, rst_n, start, arready, rvalid, awready, wready, bvalid;
    bit rlast=1;
    bit [1:0] rresp, bresp;
    bit [31:0] descriptor;
    logic busy, done, fault, arvalid, rready, awvalid, wvalid, bready;
    logic [31:0] committed, araddr, awaddr;
    logic [511:0] rdata, wdata;
    logic [63:0] wstrb;
    m1_dma dut(.*);
    always #5 clk=~clk;
    initial #100000 $fatal(1,"timeout");
    task automatic tick;
        @(negedge clk);
    endtask
    task automatic launch;
        rst_n=0; tick(); rst_n=1; start=1; tick(); start=0;
    endtask
    task automatic send(input [31:0] addr, input [511:0] data);
        repeat(3) begin
            if (arvalid!==1 || araddr!==addr) $fatal(1,"read %h expected %h",araddr,addr);
            tick();
        end
        arready=1; tick(); arready=0;
        repeat(2) tick();
        if (rready!==1) $fatal(1,"read response");
        rdata=data; rvalid=1; tick(); rvalid=0; rdata='x;
    endtask
    task automatic reject;
        start=1;
        repeat(4) begin
            tick();
            if ({fault,done,busy,arvalid,awvalid,wvalid}!==6'b100000)
                $fatal(1,"non-sticky rejection");
        end
        start=0;
    endtask
    logic [511:0] cmd, bad;
    logic [2047:0] surface, expected;
    task automatic run_dot(input bit data_first);
        send('h01000000,{32{16'h3c00}});
        send('h02000000,{32{16'h3c00}});
        while (!awvalid) tick();
        if (wvalid!==1) $fatal(1,"missing W");
        awready=!data_first; wready=data_first;
        repeat(3) begin
            tick();
            if ({awvalid,wvalid}!=={data_first,!data_first}) $fatal(1,"duplicate transfer");
        end
        awready=data_first; wready=!data_first;
        if (awaddr!=={cmd[127:102],6'b0}) $fatal(1,"address");
        for (integer i=0; i<64; i++)
            if (wstrb[i]) surface[8*(awaddr[7:0]+i)+:8]=wdata[8*i+:8];
        tick(); awready=0; wready=0;
        repeat(3) begin
            if ({bready,done,awvalid,wvalid}!==4'b1000) $fatal(1,"early completion");
            tick();
        end
        bvalid=1; tick(); bvalid=0;
    endtask
    initial begin
        surface={256{8'ha5}}; expected=surface;
        cmd={318'b0,2'b10,16'h3c00,16'h3800,32'd1,32'h0300007e,
             32'h02000000,32'h01000000,32'h31454e41};
        launch(); send(0,cmd); run_dot(0);
        if (committed!==1 || done!==0) $fatal(1,"batch");
        cmd[193]=0; cmd[127:96]='h030000be;
        send(64,cmd); run_dot(1);
        if (committed!==2 || done!==1 || fault!==0) $fatal(1,"commit");
        // 32 * 0.5 + 1 = 17. Check both guards and every padding byte.
        expected[8*126+:16]=16'h4c40; expected[8*190+:16]=16'h4c40;
        if (surface!==expected) $fatal(1,"physical buffer mismatch");
        launch(); send(0,cmd | (512'b1<<194)); reject();
        launch(); send(0,cmd | (512'b1<<96)); reject();
        launch(); rresp=2; send(0,cmd); rresp=0; reject();
        launch(); bresp=2; send(0,cmd); run_dot(1); reject(); bresp=0;
        if (committed!==0) $fatal(1,"failed write counted");
        descriptor=1; launch(); reject();
        // Descriptor-chain and input windows cannot alias the next window.
        bad=cmd; bad[193]=1;
        descriptor='h00ffffc0; launch(); send('h00ffffc0,bad); reject();
        descriptor=0; bad=cmd; bad[193]=0; bad[159:128]=128;
        bad[63:32]='h01ffe040; launch(); send(0,bad); reject();
        bad=cmd; bad[193]=0; bad[159:128]=128;
        bad[95:64]='h02ffe040; launch(); send(0,bad); reject();
        // Reset during independently stalled AW/W clears the transaction and bus.
        launch(); send(0,cmd);
        send(cmd[63:32],{32{16'h3c00}}); send(cmd[95:64],{32{16'h3c00}});
        while (!awvalid) tick();
        if (wvalid!==1 || bready!==0) $fatal(1,"expected stalled store");
        tick(); rst_n=0; tick();
        if ({arvalid,awvalid,wvalid,rready,bready,busy,done,fault,committed} !==
            {1'b0,1'b0,1'b0,1'b0,1'b0,1'b0,1'b0,1'b0,32'd0})
            $fatal(1,"reset did not clear stalled transaction");
        rst_n=1;
        launch(); send(0,cmd); run_dot(0);
        if (committed!==1 || done!==1 || fault!==0 || busy!==0)
            $fatal(1,"post-reset transaction %0d %b %b %b", committed, done, fault, busy);
        $display("DMA PASS: queued dots, 256-byte surface, AW/W stalls, R/B errors, bad/aliased descriptors, reset");
        $finish;
    end
endmodule
