module ane_fp16_to_fp32 #(
    parameter int FRAC_BITS = 10
)(
    input  logic [5+FRAC_BITS:0] fp16_in,
    output logic [31:0] fp32_out
);

    // 1. Unpack the FP16 wire
    logic                 sign_16;
    logic [4:0]           exp_16;
    logic [FRAC_BITS-1:0] frac_16;

    assign sign_16 = fp16_in[5+FRAC_BITS];
    assign exp_16  = fp16_in[4+FRAC_BITS:FRAC_BITS];
    assign frac_16 = fp16_in[FRAC_BITS-1:0];

    // 2. Create the destination FP32 wires
    logic        sign_32;
    logic [7:0]  exp_32;
    logic [22:0] frac_32;

    always_comb begin
        // 3. Up-convert the pieces!
        
        // Pass the sign bit straight through
        sign_32 = sign_16;
        
        // agregamos 112 como bias para no usar exponentes negativos, y comparadores estandar
        if (exp_16 == 5'd0)       exp_32 = 8'd0;
        else if (exp_16 == 5'd31) exp_32 = 8'd255;
        else                      exp_32 = {3'b000, exp_16} + 8'd112;
        
        // agregamos 13 0's para hacer espacio por los bits que faltan
        frac_32 = (exp_16 == 5'd0 || exp_16 == 5'd31) ? 23'd0 : {frac_16, {(23-FRAC_BITS){1'b0}}};
    end


    assign fp32_out = {sign_32, exp_32, frac_32};

endmodule
