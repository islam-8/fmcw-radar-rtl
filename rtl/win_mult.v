// -----------------------------------------------------------------------------
// win_mult : spectral-window multiplier   y = round( x * w[addr] / 2^WIN_FRAC )
//   w[] is an unsigned table (1.0 == 2^WIN_FRAC) loaded from WIN_FILE.  |w| <= 1 so the
//   output has the same width as the input (no growth, no saturation).
//   Latency 3 cycles (ROM read | multiply | round); 1 sample / clock.
// -----------------------------------------------------------------------------
`timescale 1ns / 1ps
module win_mult #(
    parameter ADDR_W   = 9,
    parameter IN_W     = 14,
    parameter WIN_FRAC = 15,
    parameter WIN_FILE = "rom/win_hann_n512_q15.mem"
) (
    input  wire                     clk,
    input  wire                     rst_n,
    input  wire                     in_valid,
    input  wire [ADDR_W-1:0]        in_addr,
    input  wire signed [IN_W-1:0]   in_re,
    input  wire signed [IN_W-1:0]   in_im,
    output reg                      out_valid,
    output reg  signed [IN_W-1:0]   out_re,
    output reg  signed [IN_W-1:0]   out_im
);
    localparam WIN_W = WIN_FRAC + 1;
    localparam PR_W  = IN_W + WIN_W + 1;

    reg [WIN_W-1:0] rom [0:(1<<ADDR_W)-1];
    initial $readmemh(WIN_FILE, rom);

    localparam [PR_W-1:0] RND_U = {{(PR_W-1){1'b0}}, 1'b1} << (WIN_FRAC - 1);
    wire signed [PR_W-1:0] RND = RND_U;

    // stage 1 : ROM read, capture data
    reg                    v1;
    reg [WIN_W-1:0]        w1;
    reg signed [IN_W-1:0]  d1_re, d1_im;
    always @(posedge clk) begin
        w1    <= rom[in_addr];
        d1_re <= in_re;
        d1_im <= in_im;
    end

    // stage 2 : multiply (window treated as a positive signed number)
    reg                    v2;
    reg signed [PR_W-1:0]  m_re, m_im;
    wire signed [WIN_W:0]  w1s = {1'b0, w1};
    always @(posedge clk) begin
        m_re <= d1_re * w1s;
        m_im <= d1_im * w1s;
    end

    // stage 3 : round-half-up and drop the fraction
    // verilator lint_off UNUSEDSIGNAL
    wire signed [PR_W-1:0] r_re = (m_re + RND) >>> WIN_FRAC;   // |result| <= |input| : upper bits are sign copies
    wire signed [PR_W-1:0] r_im = (m_im + RND) >>> WIN_FRAC;
    // verilator lint_on UNUSEDSIGNAL
    always @(posedge clk) begin
        out_re <= r_re[IN_W-1:0];
        out_im <= r_im[IN_W-1:0];
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            v1 <= 1'b0; v2 <= 1'b0; out_valid <= 1'b0;
        end else begin
            v1 <= in_valid; v2 <= v1; out_valid <= v2;
        end
    end
endmodule
