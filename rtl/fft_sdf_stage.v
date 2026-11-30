// -----------------------------------------------------------------------------
// fft_sdf_stage : one radix-2 decimation-in-frequency stage, single-path delay feedback
//
//   Stage s of an N-point FFT (N = 2^N_LOG2) uses a feedback delay D = N / 2^(s+1).
//   Per block of 2D valid input beats:
//     beats 0..D-1   (fill)    : x(n) -> delay line ; output the delayed difference
//                                (a-b) of the previous block, times W_{2D}^n
//     beats D..2D-1  (compute) : a = delay head, b = x(n+D);
//                                output a+b ; push a-b into the delay line
//   No scaling: output word = input word + 1 bit (a+b and the rotated a-b fit; see README).
//   The twiddle multiplier is skipped in the last stage (D == 1, W == 1).
//
//   Valid-gated: counters / delay line advance only on `in_valid`, so the stage
//   tolerates arbitrary idle cycles.  Output beats before the pipeline is primed
//   (first D beats) are suppressed.
//   Latency: 1 cycle (last stage) or 4 cycles (BF register + 3-cycle multiplier).
// -----------------------------------------------------------------------------
`timescale 1ns / 1ps
module fft_sdf_stage #(
    parameter STAGE   = 0,
    parameter N_LOG2  = 9,
    parameter W_IN    = 13,
    parameter TW_W    = 16,
    parameter TW_FRAC = 14,
    parameter TW_FILE = "rom/twiddle_n512_w16.mem"
) (
    input  wire                     clk,
    input  wire                     rst_n,
    input  wire                     in_valid,
    input  wire signed [W_IN-1:0]   in_re,
    input  wire signed [W_IN-1:0]   in_im,
    output wire                     out_valid,
    output wire signed [W_IN:0]     out_re,
    output wire signed [W_IN:0]     out_im
);
    localparam LOG2_D = N_LOG2 - 1 - STAGE;
    localparam W_OUT  = W_IN + 1;

    // ---- control ------------------------------------------------------------
    reg [LOG2_D:0] cnt;                 // valid-beat counter, wraps at 2D
    reg            primed;              // first block has been absorbed
    wire           phase = cnt[LOG2_D]; // 0: fill, 1: compute

    always @(posedge clk) begin
        if (!rst_n) begin
            cnt    <= {(LOG2_D+1){1'b0}};
            primed <= 1'b0;
        end else if (in_valid) begin
            cnt <= cnt + 1'b1;
            if (&cnt) primed <= 1'b1;
        end
    end

    // ---- butterfly ----------------------------------------------------------
    wire signed [W_OUT-1:0] head_re, head_im;
    wire signed [W_OUT-1:0] x_re = {in_re[W_IN-1], in_re};    // sign extension
    wire signed [W_OUT-1:0] x_im = {in_im[W_IN-1], in_im};
    wire signed [W_OUT-1:0] sum_re = head_re + x_re;
    wire signed [W_OUT-1:0] sum_im = head_im + x_im;
    wire signed [W_OUT-1:0] dif_re = head_re - x_re;
    wire signed [W_OUT-1:0] dif_im = head_im - x_im;

    wire [2*W_OUT-1:0] fifo_in  = phase ? {dif_re, dif_im} : {x_re, x_im};
    wire [2*W_OUT-1:0] fifo_out;
    assign {head_re, head_im} = fifo_out;

    sdf_delay #(.LOG2_D(LOG2_D), .WW(2*W_OUT)) u_delay (
        .clk(clk), .rst_n(rst_n), .en(in_valid), .din(fifo_in), .dout(fifo_out)
    );

    reg                     bf_v;
    reg signed [W_OUT-1:0]  bf_re, bf_im;
    always @(posedge clk) begin
        if (!rst_n) bf_v <= 1'b0;
        else        bf_v <= in_valid & (phase | primed);
        bf_re <= phase ? sum_re : head_re;
        bf_im <= phase ? sum_im : head_im;
    end

    // ---- twiddle rotation (all stages except the last) ------------------------------
    generate
        if (LOG2_D > 0) begin : g_tw
            wire [N_LOG2-2:0] r_idx;
            if (STAGE == 0) begin : g_r0
                assign r_idx = cnt[LOG2_D-1:0];
            end else begin : g_rn
                assign r_idx = {{STAGE{1'b0}}, cnt[LOG2_D-1:0]};
            end
            // sums (compute phase) are multiplied by W^0 == 1.0 so both paths share one latency
            wire [N_LOG2-2:0] tw_addr = phase ? {(N_LOG2-1){1'b0}} : (r_idx << STAGE);
            wire signed [TW_W-1:0] tw_re, tw_im;
            wire                   unused_sat;

            fft_twiddle_rom #(.ADDR_W(N_LOG2-1), .TW_W(TW_W), .FILE(TW_FILE)) u_rom (
                .clk(clk), .addr(tw_addr), .tw_re(tw_re), .tw_im(tw_im)
            );

            cmul_rnd #(.A_W(W_OUT), .B_W(TW_W), .FRAC(TW_FRAC), .O_W(W_OUT)) u_cmul (
                .clk(clk), .rst_n(rst_n), .in_valid(bf_v),
                .a_re(bf_re), .a_im(bf_im), .b_re(tw_re), .b_im(tw_im),
                .out_valid(out_valid), .y_re(out_re), .y_im(out_im), .out_sat(unused_sat)
            );
        end else begin : g_last
            assign out_valid = bf_v;
            assign out_re    = bf_re;
            assign out_im    = bf_im;
        end
    endgenerate
endmodule
