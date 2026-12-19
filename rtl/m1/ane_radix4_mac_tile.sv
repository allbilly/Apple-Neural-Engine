module ane_radix4_mac_tile (
 
    input  logic [63:0] x_bus, 
    input  logic [63:0] w_bus, 
    
    
    output logic [16:0] tile_sum
);


    logic [15:0] mult_out_0, mult_out_1, mult_out_2, mult_out_3;

    /* verilator lint_off PINMISSING */
    ane_fp16_multiplier u_mult0 (.a_in(x_bus[15:0]),  .b_in(w_bus[15:0]),  .z_out(mult_out_0));
    ane_fp16_multiplier u_mult1 (.a_in(x_bus[31:16]), .b_in(w_bus[31:16]), .z_out(mult_out_1));
    ane_fp16_multiplier u_mult2 (.a_in(x_bus[47:32]), .b_in(w_bus[47:32]), .z_out(mult_out_2));
    ane_fp16_multiplier u_mult3 (.a_in(x_bus[63:48]), .b_in(w_bus[63:48]), .z_out(mult_out_3));
    /* verilator lint_on PINMISSING */

    logic [16:0] level_1_sum_A;
    logic [16:0] level_1_sum_B;

 
    ane_fp16_adder #(.FRAC_BITS(11)) u_adder_L1_A (
        .a_in( {mult_out_0, 1'b0} ),
        .b_in( {mult_out_1, 1'b0} ),
        .add_result( level_1_sum_A )
    );


    ane_fp16_adder #(.FRAC_BITS(11)) u_adder_L1_B (
        .a_in( level_1_sum_A ),
        .b_in( {mult_out_2, 1'b0} ),
        .add_result( level_1_sum_B )
    );


    ane_fp16_adder #(.FRAC_BITS(11)) u_adder_L2 (
        .a_in( level_1_sum_B ),
        .b_in( {mult_out_3, 1'b0} ),
        .add_result( tile_sum )
    );

endmodule
