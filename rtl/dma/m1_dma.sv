// Local replay ABI, single ID, single 64-byte INCR beats. Tie AxLEN=0,
// AxSIZE=6, AxBURST=1, WLAST=1 at the AXI4 boundary. Reset with the bus.
module m1_dma (
    input logic clk, rst_n, start,
    input logic [31:0] descriptor,
    output logic busy, done, fault,
    output logic [31:0] committed,
    output logic [31:0] araddr, awaddr,
    output logic arvalid, rready, awvalid, wvalid, bready,
    input logic arready, rvalid, rlast, awready, wready, bvalid,
    input logic [1:0] rresp, bresp,
    input logic [511:0] rdata,
    output logic [511:0] wdata,
    output logic [63:0] wstrb
);
    typedef enum logic [3:0] {IDLE, FETCH, RECEIVE, FEED, WAIT_MAC,
                              STORE, RESPONSE, FAILED} state_t;
    state_t state;
    typedef enum logic [1:0] {CMD, X, W} kind_t;
    kind_t kind;
    logic [31:0] pc, x, w, dst, remaining;
    logic [511:0] samples, weights;
    logic [2:0] lane;
    logic [15:0] gain, bias, result;
    logic relu, ready, valid, last, cfg_error;
    logic [15:0] lut [0:15], knots [0:32];
    for (genvar i=0; i<16; i++) begin : gen_lut assign lut[i]=0; end
    for (genvar i=0; i<33; i++) begin : gen_knots assign knots[i]=0; end
    mac_engine mac (
        .clk, .rst_n, .valid_in(state==FEED), .ready_in(ready),
        .in_last(lane==7 && remaining==1), .x_in(samples[63:0]),
        .w_fp16_in(weights[63:0]), .w_nibble_in(16'b0), .sparse_mask_in(4'hf),
        .weight_fmt(2'b0), .lut, .gain_in(gain), .bias_in(bias),
        .act_mode({1'b0,relu}), .lut_scale(16'h3c00), .lut_offset(16'b0),
        .knots, .mac_result(result), .mac_valid(valid), .mac_last(last), .cfg_error
    );
    // Disjoint 16 MiB windows: descriptors, X, W, output. Up to 128
    // lines per input. Every input beat must stay inside its own window;
    // a second descriptor cannot alias into the next window.
    wire [31:0] dx=rdata[63:32], dw=rdata[95:64], dy=rdata[127:96];
    wire [31:0] lines=rdata[159:128];
    wire [31:0] x_end = {8'b0,dx[23:0]} + (lines << 6);
    wire [31:0] w_end = {8'b0,dw[23:0]} + (lines << 6);
    wire legal = rdata[31:0]==32'h31454e41 && rdata[511:194]==0 &&
        dx[31:24]==1 && dw[31:24]==2 && dy[31:24]==3 &&
        dx[5:0]==0 && dw[5:0]==0 && !dy[0] &&
        x_end <= 32'h01000000 && w_end <= 32'h01000000 &&
        dy[23:0] <= 24'hfffffe &&
        lines>=1 && lines<=128 && (!rdata[193] || pc<32'h00ffffc0);
    assign busy = state!=IDLE && state!=FAILED;
    assign fault = state==FAILED;
    assign arvalid = state==FETCH;
    assign araddr = kind==CMD ? pc : kind==X ? x : w;
    assign rready = state==RECEIVE;
    assign bready = state==RESPONSE;
    assign awaddr = {dst[31:6],6'b0};
    assign wstrb = 64'd3 << dst[5:0];
    logic more;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state<=IDLE; done<=0; committed<=0; awvalid<=0; wvalid<=0;
        end else case (state)
            IDLE: if (start) begin
                done<=0; committed<=0; pc<=descriptor; kind<=CMD;
                if (descriptor[31:24]==0 && descriptor[5:0]==0) state<=FETCH;
                else state<=FAILED;
            end
            FETCH: if (arready) state<=RECEIVE;
            RECEIVE: if (rvalid) begin
                if ({rresp,rlast} !== 3'b001) state<=FAILED;
                else case (kind)
                    CMD: if (legal) begin
                        x<=dx; w<=dw; dst<=dy; remaining<=lines;
                        gain<=rdata[175:160]; bias<=rdata[191:176];
                        relu<=rdata[192]; more<=rdata[193];
                        kind<=X; state<=FETCH;
                    end else state<=FAILED;
                    X: begin samples<=rdata; kind<=W; state<=FETCH; end
                    W: begin weights<=rdata; lane<=0; state<=FEED; end
                    default: state<=FAILED;
                endcase
            end
            FEED: if (ready) begin
                samples<=samples>>64; weights<=weights>>64; lane<=lane+1;
                if (lane==7) begin
                    if (remaining==1) state<=WAIT_MAC;
                    else begin
                        remaining<=remaining-1; x<=x+64; w<=w+64;
                        kind<=X; state<=FETCH;
                    end
                end
            end
            WAIT_MAC: if (cfg_error) state<=FAILED;
                else if (valid && last) begin
                    wdata<={32{result}}; awvalid<=1; wvalid<=1; state<=STORE;
                end
            STORE: begin
                if (awready) awvalid<=0;
                if (wready) wvalid<=0;
                if ((!awvalid || awready) && (!wvalid || wready)) state<=RESPONSE;
            end
            RESPONSE: if (bvalid) begin
                if (bresp==0) begin
                    committed<=committed+1;
                    if (more) begin pc<=pc+64; kind<=CMD; state<=FETCH; end
                    else begin done<=1; state<=IDLE; end
                end else state<=FAILED;
            end
            default: state<=FAILED;
        endcase
    end
endmodule
