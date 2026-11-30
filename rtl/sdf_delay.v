// -----------------------------------------------------------------------------
// sdf_delay : feedback delay line of the single-path-delay-feedback (SDF) FFT
//
//   dout presents the word written D = 2^LOG2_D enable-cycles earlier.
//   Implemented as a circular buffer with read-before-write semantics
//   (maps to distributed RAM / SRL on FPGAs).  For LOG2_D == 0 it is one register.
//   The contents are never initialised: the stage controller (primed flag)
//   guarantees that unwritten words are never consumed as valid data.
// -----------------------------------------------------------------------------
`timescale 1ns / 1ps
module sdf_delay #(
    parameter LOG2_D = 3,
    parameter WW     = 32
) (
    input  wire            clk,
    // verilator lint_off UNUSEDSIGNAL
    input  wire            rst_n,          // unused when LOG2_D == 0 (plain register)
    // verilator lint_on UNUSEDSIGNAL
    input  wire            en,
    input  wire [WW-1:0]   din,
    output wire [WW-1:0]   dout
);
    generate
        if (LOG2_D == 0) begin : g_reg
            reg [WW-1:0] r;
            always @(posedge clk) if (en) r <= din;
            assign dout = r;
        end else begin : g_ram
            reg [WW-1:0]       mem [0:(1<<LOG2_D)-1];
            reg [LOG2_D-1:0]   ptr;
            always @(posedge clk) begin
                if (!rst_n)
                    ptr <= {LOG2_D{1'b0}};
                else if (en) begin
                    mem[ptr] <= din;
                    ptr      <= ptr + 1'b1;
                end
            end
            assign dout = mem[ptr];
        end
    endgenerate
endmodule
