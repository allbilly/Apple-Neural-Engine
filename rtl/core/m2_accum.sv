module m2_accum #(
    parameter bit SIGNED_MIN_FINITE = 0
) (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               valid,
    input  logic               first,          // 1 on first beat: load bias before lanes 0..3
    input  logic signed [33:0] bias_units,
    input  logic               bias_inf,
    input  logic               bias_inf_neg,
    input  logic signed [33:0] p [4],          // 4 fixed-point lane products (units of 2^-16)
    input  logic [3:0]         inf,
    input  logic [3:0]         inf_neg,
    output logic signed [31:0] acc,            // |acc| < 2^31
    output logic [1:0]         st              // 0=FIN, 1=+INF, 2=-INF, 3=ZERO
);

    // The M2 accumulator is an ordered running sum: bias, then lanes 0..3.  The
    // first prefix whose magnitude reaches 2^31 sticks at +/-Inf, and a later
    // opposite-sign Inf turns that into the sticky +0 state.  A sequential
    // five-add chain is too slow for the 27 MHz Tang Nano clock, so compute all
    // five prefixes with a parallel prefix tree and pick the first event.

    localparam logic signed [35:0] LIMIT = 36'sd2147483648;
    // Base M1 linear permits the signed minimum as an intermediate sum.
    localparam logic signed [35:0] NEG_LIMIT = -LIMIT - (SIGNED_MIN_FINITE ? 36'sd1 : 36'sd0);

    logic signed [35:0] b;
    logic signed [35:0] p36 [4];

    // Prefix sums in input order: pref[0] = bias, pref[1] = bias + p0, ...
    // A 36-bit intermediate is enough: five products are each <= 2^32.
    logic signed [35:0] pref [5];

    // Parallel prefix network (Hillis-Steele), depth 3 instead of 4-5 adds.
    logic signed [35:0] a1, a2, a3, a4, t5;

    logic st_active;                 // continuing an already-infinite accumulation
    assign st_active = !first && (st != 2'd0);

    // When continuing a finite sum, the current accumulator is the prefix start.
    assign b      = first     ? {{2{bias_units[33]}}, bias_units}
                  : st_active ? 36'sd0
                  : {{4{acc[31]}}, acc};
    assign p36[0] = { {2{p[0][33]}}, p[0] };
    assign p36[1] = { {2{p[1][33]}}, p[1] };
    assign p36[2] = { {2{p[2][33]}}, p[2] };
    assign p36[3] = { {2{p[3][33]}}, p[3] };

    assign a1 = b + p36[0];          // bias + p0
    assign a2 = p36[0] + p36[1];     // p0 + p1
    assign a3 = p36[1] + p36[2];     // p1 + p2
    assign a4 = p36[2] + p36[3];     // p2 + p3
    assign t5 = a2 + a4;             // p0 + p1 + p2 + p3

    assign pref[0] = b;              // bias
    assign pref[1] = a1;             // bias + p0
    assign pref[2] = b + a2;         // bias + p0 + p1
    assign pref[3] = a1 + a3;        // bias + p0 + p1 + p2
    assign pref[4] = b + t5;         // bias + p0 + p1 + p2 + p3

    logic [4:0] item_inf, item_neg, ovf, evt, first_event, event_neg;
    logic [4:0] later_opp;
    logic       selected_neg, zero_hit;
    logic signed [31:0] next_acc;
    logic [1:0]         next_st;

    assign item_inf[0] = first && bias_inf;
    assign item_neg[0] = bias_inf_neg;
    assign item_inf[4:1] = inf;
    assign item_neg[4:1] = inf_neg;

    assign ovf[0] = (pref[0] >= LIMIT) || (pref[0] <= NEG_LIMIT);
    assign ovf[1] = (pref[1] >= LIMIT) || (pref[1] <= NEG_LIMIT);
    assign ovf[2] = (pref[2] >= LIMIT) || (pref[2] <= NEG_LIMIT);
    assign ovf[3] = (pref[3] >= LIMIT) || (pref[3] <= NEG_LIMIT);
    assign ovf[4] = (pref[4] >= LIMIT) || (pref[4] <= NEG_LIMIT);

    assign evt = ovf | item_inf;

    // One-hot priority pick: the first overflow or explicit Inf in input order.
    always_comb begin
        first_event = 5'd0;
        for (int k = 4; k >= 0; k--) begin
            if (evt[k]) begin
                first_event = 5'd0;
                first_event[k] = 1'b1;
            end
        end
    end

    // An explicit Inf uses its own sign; a finite overflow uses the prefix sign.
    assign event_neg[0] = item_inf[0] ? item_neg[0] : pref[0][35];
    assign event_neg[1] = item_inf[1] ? item_neg[1] : pref[1][35];
    assign event_neg[2] = item_inf[2] ? item_neg[2] : pref[2][35];
    assign event_neg[3] = item_inf[3] ? item_neg[3] : pref[3][35];
    assign event_neg[4] = item_inf[4] ? item_neg[4] : pref[4][35];

    assign selected_neg = |(first_event & event_neg);

    // Once infinite, only a later explicit Inf of the opposite sign matters.
    always_comb begin
        for (int k = 0; k < 5; k++) begin
            later_opp[k] = 1'b0;
            for (int j = k + 1; j < 5; j++) begin
                if (item_inf[j] && (item_neg[j] != event_neg[k])) begin
                    later_opp[k] = 1'b1;
                end
            end
        end
    end

    assign zero_hit = |(first_event & later_opp);

    // Already infinite before this beat: finite products are ignored, and only
    // an opposite-sign explicit Inf can still force the sticky +0 state.
    logic existing_opp;
    always_comb begin
        existing_opp = 1'b0;
        for (int j = 0; j < 4; j++) begin
            if (inf[j] && (inf_neg[j] != (st == 2'd2))) begin
                existing_opp = 1'b1;
            end
        end
    end

    always_comb begin
        if (st_active) begin
            next_acc = acc;
            next_st  = (st == 2'd3 || existing_opp) ? 2'd3 : st;
        end else begin
            next_acc = pref[4][31:0];
            next_st  = 2'd0;
            if (|evt) begin
                next_st = selected_neg ? 2'd2 : 2'd1;
                if (zero_hit) begin
                    next_st = 2'd3;
                end
            end
        end
    end

    // Clocked register update
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc <= 32'sd0;
            st  <= 2'd0;
        end else if (valid) begin
            acc <= next_acc;
            st  <= next_st;
        end
    end

endmodule
