// -----------------------------------------------------------------------------
// fft_sdf : N-point streaming radix-2 SDF FFT, full bit growth, bit-reversed output
//
//   * 1 complex sample / clock sustained, any idle gaps allowed (valid-gated).
//   * out_pos is the output sequence index p within a block; the frequency bin
//     of the beat is bitrev(p).  Output width = W_IN + N_LOG2 + 1 (overflow-free).
//   * Pipeline delay = N-1 valid input beats (+ register latency): a block's
//     results emerge while the following block (or N-1 flush beats) is streamed in.
//     Use fft_sdf_blk for burst (chirp-by-chirp) operation with automatic flushing.
// -----------------------------------------------------------------------------
`timescale 1ns / 1ps
module fft_sdf #(
    parameter N_LOG2  = 9,
    parameter W_IN    = 14,
    parameter TW_W    = 16,
    parameter TW_FRAC = 14,
    parameter TW_FILE = "rom/twiddle_n512_w16.mem"
) (
    input  wire                          clk,
    input  wire                          rst_n,
    input  wire                          in_valid,
    input  wire signed [W_IN-1:0]        in_re,
    input  wire signed [W_IN-1:0]        in_im,
    output wire                          out_valid,
    output wire signed [W_IN+N_LOG2:0]   out_re,
    output wire signed [W_IN+N_LOG2:0]   out_im,
    output wire [N_LOG2-1:0]             out_pos
);
    wire signed [W_IN:0] x0_re = {in_re[W_IN-1], in_re};
    wire signed [W_IN:0] x0_im = {in_im[W_IN-1], in_im};

    genvar s;
    generate
        for (s = 0; s < N_LOG2; s = s + 1) begin : g_stage
            localparam WI = W_IN + 1 + s;
            wire                   i_v;
            wire signed [WI-1:0]   i_re, i_im;
            wire                   o_v;
            wire signed [WI:0]     o_re, o_im;

            if (s == 0) begin : g_first
                assign i_v  = in_valid;
                assign i_re = x0_re;
                assign i_im = x0_im;
            end else begin : g_next
                assign i_v  = g_stage[s-1].o_v;
                assign i_re = g_stage[s-1].o_re;
                assign i_im = g_stage[s-1].o_im;
            end

            fft_sdf_stage #(
                .STAGE(s), .N_LOG2(N_LOG2), .W_IN(WI), .TW_W(TW_W),
                .TW_FRAC(TW_FRAC), .TW_FILE(TW_FILE)
            ) u_stage (
                .clk(clk), .rst_n(rst_n),
                .in_valid(i_v), .in_re(i_re), .in_im(i_im),
                .out_valid(o_v), .out_re(o_re), .out_im(o_im)
            );
        end
    endgenerate

    assign out_valid = g_stage[N_LOG2-1].o_v;
    assign out_re    = g_stage[N_LOG2-1].o_re;
    assign out_im    = g_stage[N_LOG2-1].o_im;

    reg [N_LOG2-1:0] pos;
    always @(posedge clk) begin
        if (!rst_n)         pos <= {N_LOG2{1'b0}};
        else if (out_valid) pos <= pos + 1'b1;
    end
    assign out_pos = pos;
endmodule
