// Brick 5a: Epilogue Gain-Offset-Clamp (GOC) + ReLU + 33-Knot Piecewise-Linear LUT
//
// How this module works:
//   1. GOC Stage: computes `goc_x = x_in * gain_in + bias_in` using one
//      `ane_fp16_multiplier` and one `ane_fp16_adder`.
//   2. Domain Mapping Stage (for the 33-point lookup table):
//      Maps `goc_x` onto the 32 table segments `[0.0, 32.0]` via:
//        `u_val = goc_x * lut_scale + lut_offset`
//   3. Segment & Fraction Split (`u_val` in `(0.0, 32.0)`):
//      - `seg_idx` (`0..31`) picks the two neighboring points:
//          `y0 = knots[seg_idx]` and `y1 = knots[seg_idx + 1]`
//      - `frac_fp16` (`[0.0, 1.0)`) is the position between those two points.
//   4. Linear Interpolation ("Connect-the-Dots"):
//      - `dy          = y1 - y0`
//      - `delta       = frac_fp16 * dy`
//      - `lut_interp  = y0 + delta`
//   5. Output Mux (YOUR TURN at the bottom!):
//      Selects between Bypass (`ACT_NONE`), ReLU (`ACT_RELU`), or Clamped LUT (`ACT_LUT`).
module ane_epilogue_goc (
    input  logic [15:0] x_in,
    input  logic [15:0] gain_in,
    input  logic [15:0] bias_in,
    input  logic [1:0]  act_mode,       // 0 = Bypass, 1 = ReLU, 2 = 33-Knot LUT
    input  logic [15:0] lut_scale,      // Affine scale mapping domain -> [0, 32]
    input  logic [15:0] lut_offset,     // Affine offset mapping domain -> [0, 32]
    input  logic [15:0] knots [0:32],   // 33 stored fp16 curve points
    output logic [15:0] y_out
);

    // -------------------------------------------------------------------------
    // 1. GOC Stage: goc_x = (x_in * gain_in) + bias_in
    // -------------------------------------------------------------------------
    logic [15:0] scaled_x;
    logic [15:0] goc_x;

    /* verilator lint_off PINMISSING */
    ane_fp16_multiplier u_goc_mul (
        .a_in (x_in),
        .b_in (gain_in),
        .z_out(scaled_x)
    );
    /* verilator lint_on PINMISSING */

    ane_fp16_adder u_goc_add (
        .a_in      (scaled_x),
        .b_in      (bias_in),
        .add_result(goc_x)
    );

    // -------------------------------------------------------------------------
    // 2. LUT Domain Mapping: u_val = (goc_x * lut_scale) + lut_offset
    // -------------------------------------------------------------------------
    logic [15:0] u_prod;
    logic [15:0] u_val;

    /* verilator lint_off PINMISSING */
    ane_fp16_multiplier u_lut_map_mul (
        .a_in (goc_x),
        .b_in (lut_scale),
        .z_out(u_prod)
    );
    /* verilator lint_on PINMISSING */

    ane_fp16_adder u_lut_map_add (
        .a_in      (u_prod),
        .b_in      (lut_offset),
        .add_result(u_val)
    );

    // -------------------------------------------------------------------------
    // 3. Split `u_val` in (0.0, 32.0) into `seg_idx` (0..31) & `frac_fp16`
    // -------------------------------------------------------------------------
    logic        u_sign;
    logic [4:0]  u_exp;
    logic [9:0]  u_frac;
    logic [14:0] u_shifted;
    logic [4:0]  seg_idx;
    logic [9:0]  rem_frac;
    logic [3:0]  msb_pos;
    logic [15:0] frac_fp16;

    assign u_sign = u_val[15];
    assign u_exp  = u_val[14:10];
    assign u_frac = u_val[9:0];

    always_comb begin
        u_shifted = 15'd0;
        seg_idx   = 5'd0;
        rem_frac  = 10'd0;
        msb_pos   = 4'd0;
        frac_fp16 = 16'h0000;

        if (!u_sign && (u_exp >= 5'd1) && (u_exp < 5'd15)) begin
            // 0.0 < u < 1.0: segment 0, fractional part is u_val itself
            seg_idx   = 5'd0;
            frac_fp16 = u_val;
        end else if (!u_sign && (u_exp >= 5'd15) && (u_exp <= 5'd19)) begin
            // 1.0 <= u < 32.0: shift 11-bit significand left by (u_exp - 15)
            u_shifted = {4'b0000, 1'b1, u_frac} << (u_exp - 5'd15);
            seg_idx   = u_shifted[14:10];
            rem_frac  = u_shifted[9:0];

            if (rem_frac != 10'd0) begin
                for (int i = 0; i < 10; i++) begin
                    if (rem_frac[i] == 1'b1) begin
                        msb_pos = 4'(i);
                    end
                end
                frac_fp16 = {1'b0, 5'd5 + {1'b0, msb_pos}, 10'(rem_frac << (4'd10 - msb_pos))};
            end
        end
    end

    // -------------------------------------------------------------------------
    // 4. Linear Interpolation: lut_interp = y0 + frac_fp16 * (y1 - y0)
    // -------------------------------------------------------------------------
    logic [15:0] y0, y1, neg_y0, dy, delta, lut_interp;

    assign y0     = knots[{1'b0, seg_idx}];
    assign y1     = knots[{1'b0, seg_idx} + 6'd1];
    assign neg_y0 = (y0[14:10] == 5'd0) ? 16'h0000 : {~y0[15], y0[14:0]};

    ane_fp16_adder u_dy_sub (
        .a_in      (y1),
        .b_in      (neg_y0),
        .add_result(dy)
    );

    /* verilator lint_off PINMISSING */
    ane_fp16_multiplier u_interp_mul (
        .a_in (frac_fp16),
        .b_in (dy),
        .z_out(delta)
    );
    /* verilator lint_on PINMISSING */

    ane_fp16_adder u_interp_add (
        .a_in      (y0),
        .b_in      (delta),
        .add_result(lut_interp)
    );

    // =========================================================================
    // 5. YOUR TURN (Final Activation & Table Clamp Mux for `y_out`):
    //    Write an `always_comb` block selecting `y_out` based on `act_mode`:
    //      - If `act_mode == 2'd1` (ReLU):
    //          If `goc_x[15] == 1'b1` (negative), `y_out = 16'h0000;`
    //          else `y_out = goc_x;`
    //      - Else if `act_mode == 2'd2` (33-Knot LUT):
    //          * If `u_sign == 1'b1 || u_exp == 5'd0` (u <= 0.0, past left edge):
    //              `y_out = knots[0];`
    //          * Else if `u_exp >= 5'd20` (u >= 32.0, past right edge):
    //              `y_out = knots[32];`
    //          * Else (inside table domain):
    //              `y_out = lut_interp;`
    //      - Else (`act_mode == 2'd0`, Bypass):
    //          `y_out = goc_x;`
    // =========================================================================
    always_comb begin
       // act_mode. either no acivation function, relu or 33 point approximation table
       if(act_mode == 2'd1) begin
        //inside the relu case, if the sign is negative we throw 0 automaticly
        if(goc_x[15] == 1'b1) begin
            y_out = 16'h0000;
            //else the output is the number itself
        end else begin y_out = goc_x;
        end
       end
       //if the activation function 33 knot table comes from the compiler
       else if(act_mode == 2'd2) begin
        //if the given number falls outside the 33 point table
        if(u_sign == 1'b1 || u_exp == 5'd0) begin
            y_out = knots[0];
        end 
        else if(u_exp >= 5'd20) begin
            //if the number falls outside the 33 point table
            y_out = knots[32];
        end
        else begin
            y_out = lut_interp;
        end
        end
        else begin
            //no activation function. can be on a classifier
            y_out = goc_x;
        end

        



       end



endmodule
