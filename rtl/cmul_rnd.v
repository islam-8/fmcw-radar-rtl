// -----------------------------------------------------------------------------
// cmul_rnd : pipelined complex multiplier with round-half-up and saturation
//
//     y = round( (a_re + j*a_im) * (b_re + j*b_im) / 2^FRAC )
//
//   a : A_W-bit signed integer data
//   b : B_W-bit signed fixed-point coefficient with FRAC fractional bits
//   y : O_W-bit signed result (saturating; O_W <= A_W + B_W + 1 - FRAC)
//
// Latency : 3 clock cycles
//   1: four real products          2: add/sub + rounding constant
//   3: arithmetic shift + saturation
// Throughput : 1 complex product / clock.  Valid-tagged; data path is not reset.
// `out_sat` is only meaningful while `out_valid` is high.
// -----------------------------------------------------------------------------
`timescale 1ns / 1ps
module cmul_rnd #(
    parameter A_W  = 24,
    parameter B_W  = 16,
    parameter FRAC = 14,
    parameter O_W  = 24
) (
    input  wire                    clk,
    input  wire                    rst_n,
    input  wire                    in_valid,
    input  wire signed [A_W-1:0]   a_re,
    input  wire signed [A_W-1:0]   a_im,
    input  wire signed [B_W-1:0]   b_re,
    input  wire signed [B_W-1:0]   b_im,
    output reg                     out_valid,
    output reg  signed [O_W-1:0]   y_re,
    output reg  signed [O_W-1:0]   y_im,
    output reg                     out_sat
);
    localparam PP_W = A_W + B_W;     // width of one real product
    localparam S_W  = PP_W + 1;      // width of the sum/difference of two products

    // rounding constant 2^(FRAC-1)  (zero when FRAC == 0)
    localparam [S_W-1:0] RND_U = (FRAC == 0) ? {S_W{1'b0}} : ({{(S_W-1){1'b0}}, 1'b1} << (FRAC - 1));
    wire signed [S_W-1:0] RND = RND_U;

    // saturation limits, sign-extended to the width of the shifted sum
    localparam signed [O_W-1:0] MAXV = {1'b0, {(O_W-1){1'b1}}};
    localparam signed [O_W-1:0] MINV = {1'b1, {(O_W-1){1'b0}}};
    localparam signed [S_W-1:0] MAXX = {{(S_W-O_W+1){1'b0}}, {(O_W-1){1'b1}}};
    localparam signed [S_W-1:0] MINX = {{(S_W-O_W+1){1'b1}}, {(O_W-1){1'b0}}};

    // ---- stage 1 : products -------------------------------------------------
    reg                    v1;
    reg signed [PP_W-1:0]  p_rr, p_ii, p_ri, p_ir;
    always @(posedge clk) begin
        p_rr <= a_re * b_re;
        p_ii <= a_im * b_im;
        p_ri <= a_re * b_im;
        p_ir <= a_im * b_re;
    end

    // ---- stage 2 : combine + rounding constant ---------------------------------
    reg                    v2;
    reg signed [S_W-1:0]   s_re, s_im;
    always @(posedge clk) begin
        s_re <= p_rr - p_ii + RND;
        s_im <= p_ri + p_ir + RND;
    end

    // ---- stage 3 : shift + saturate ----------------------------------------------
    wire signed [S_W-1:0] sh_re = s_re >>> FRAC;
    wire signed [S_W-1:0] sh_im = s_im >>> FRAC;
    wire hi_re = (sh_re > MAXX);
    wire lo_re = (sh_re < MINX);
    wire hi_im = (sh_im > MAXX);
    wire lo_im = (sh_im < MINX);

    always @(posedge clk) begin
        y_re    <= hi_re ? MAXV : (lo_re ? MINV : sh_re[O_W-1:0]);
        y_im    <= hi_im ? MAXV : (lo_im ? MINV : sh_im[O_W-1:0]);
        out_sat <= hi_re | lo_re | hi_im | lo_im;
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            v1        <= 1'b0;
            v2        <= 1'b0;
            out_valid <= 1'b0;
        end else begin
            v1        <= in_valid;
            v2        <= v1;
            out_valid <= v2;
        end
    end
endmodule
