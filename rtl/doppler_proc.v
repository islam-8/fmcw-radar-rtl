// -----------------------------------------------------------------------------
// doppler_proc : slow-time (Doppler) processing, one range bin ("column") at a time
//
//   for every range bin k = 0 .. N/2-1 of a finished frame:
//     [optional] pass 1 : read the N_D chirps, accumulate Sum(I), Sum(Q);
//                         mean = (Sum + N_D/2) >>> log2(N_D)       (round half up)
//     pass 2 : read again, x - mean (saturate to MEM_W), Doppler window,
//              N_D-point FFT (burst mode, full bit growth)
//     outputs: power = re^2 + im^2, >> PSHIFT, saturate to PW, written to the
//              range-Doppler power map at address { d, k } with
//              d = fft-shifted Doppler bin (bit-reversal undone, MSB flipped).
//   `done` pulses with the last power-map write of the frame.
// -----------------------------------------------------------------------------
`timescale 1ns / 1ps
module doppler_proc #(
    parameter ND_LOG2   = 6,
    parameter NRB_LOG2  = 8,
    parameter MEM_W     = 16,
    parameter TW_W      = 16,
    parameter WIN_FRAC  = 15,
    parameter PW        = 32,
    parameter PSHIFT    = 0,
    parameter TW_FILE   = "rom/twiddle_n64_w16.mem",
    parameter WIN_FILE  = "rom/win_hann_n64_q15.mem"
) (
    input  wire                              clk,
    input  wire                              rst_n,
    input  wire                              start,
    input  wire                              bank,
    input  wire                              clutter_en,
    // corner-turn memory read port (1-cycle latency)
    output wire [1+NRB_LOG2+ND_LOG2-1:0]     ct_raddr,
    input  wire [2*MEM_W-1:0]                ct_rdata,
    // range-Doppler power-map write port
    output reg                               rd_we,
    output reg  [ND_LOG2+NRB_LOG2-1:0]       rd_waddr,
    output reg  [PW-1:0]                     rd_wdata,
    // status
    output reg                               busy,
    output reg                               done,
    output reg                               sat_pwr,
    output wire                              err_fft,
    output reg                               err_overrun
);
    localparam ND   = 1 << ND_LOG2;
    localparam NRB  = 1 << NRB_LOG2;
    localparam WO   = MEM_W + ND_LOG2 + 1;       // Doppler FFT output width
    localparam SUM_W = MEM_W + ND_LOG2 + 1;

    localparam [2:0] S_IDLE = 3'd0, S_PRE = 3'd1, S_SUM = 3'd2, S_SUMW = 3'd3,
                     S_MEAN = 3'd4, S_STRM = 3'd5, S_STRMW = 3'd6;

    reg [2:0]          state;
    reg [NRB_LOG2-1:0] k;
    reg [ND_LOG2-1:0]  m;
    reg                bank_r;
    reg                col_done;

    wire issue = (state == S_SUM) | (state == S_STRM);
    assign ct_raddr = {bank_r, k, m};

    // ---- read-data tags (data returns one cycle after the address) -----------------
    reg                rv, rstrm;
    reg [ND_LOG2-1:0]  rm;
    always @(posedge clk) begin
        if (!rst_n) rv <= 1'b0; else rv <= issue;
        rstrm <= (state == S_STRM);
        rm    <= m;
    end

    wire signed [MEM_W-1:0] x_re = ct_rdata[2*MEM_W-1:MEM_W];
    wire signed [MEM_W-1:0] x_im = ct_rdata[MEM_W-1:0];

    // ---- pass 1 : column sums / mean ------------------------------------------------------
    reg signed [SUM_W-1:0]   sum_re, sum_im;
    reg signed [MEM_W-1:0]   mean_re, mean_im;
    localparam signed [SUM_W-1:0] HALF = ND / 2;
    wire signed [SUM_W-1:0] rsum_re = sum_re + HALF;
    wire signed [SUM_W-1:0] rsum_im = sum_im + HALF;
    // verilator lint_off UNUSEDSIGNAL
    wire signed [SUM_W-1:0] mean_re_w = rsum_re >>> ND_LOG2;   // |mean| < 2^(MEM_W-1): upper bits are sign copies
    wire signed [SUM_W-1:0] mean_im_w = rsum_im >>> ND_LOG2;
    // verilator lint_on UNUSEDSIGNAL

    always @(posedge clk) begin
        if (state == S_PRE) begin
            sum_re <= {SUM_W{1'b0}};
            sum_im <= {SUM_W{1'b0}};
        end else if (rv & ~rstrm) begin
            sum_re <= sum_re + {{(SUM_W-MEM_W){x_re[MEM_W-1]}}, x_re};
            sum_im <= sum_im + {{(SUM_W-MEM_W){x_im[MEM_W-1]}}, x_im};
        end
        if (state == S_MEAN) begin
            mean_re <= mean_re_w[MEM_W-1:0];
            mean_im <= mean_im_w[MEM_W-1:0];
        end else if (state == S_IDLE) begin
            mean_re <= {MEM_W{1'b0}};
            mean_im <= {MEM_W{1'b0}};
        end
    end

    // ---- pass 2 : remove mean (saturating) -> window -> FFT ---------------------------------------
    localparam signed [MEM_W-1:0] MAXV = {1'b0, {(MEM_W-1){1'b1}}};
    localparam signed [MEM_W-1:0] MINV = {1'b1, {(MEM_W-1){1'b0}}};
    localparam signed [MEM_W:0] MAXX = {1'b0, 1'b0, {(MEM_W-1){1'b1}}};
    localparam signed [MEM_W:0] MINX = {1'b1, 1'b1, {(MEM_W-1){1'b0}}};
    wire signed [MEM_W:0] d_re = {x_re[MEM_W-1], x_re} - {mean_re[MEM_W-1], mean_re};
    wire signed [MEM_W:0] d_im = {x_im[MEM_W-1], x_im} - {mean_im[MEM_W-1], mean_im};
    wire signed [MEM_W-1:0] xs_re = (d_re > MAXX) ? MAXV : ((d_re < MINX) ? MINV : d_re[MEM_W-1:0]);
    wire signed [MEM_W-1:0] xs_im = (d_im > MAXX) ? MAXV : ((d_im < MINX) ? MINV : d_im[MEM_W-1:0]);

    wire                    w_v;
    wire signed [MEM_W-1:0] w_re, w_im;
    win_mult #(.ADDR_W(ND_LOG2), .IN_W(MEM_W), .WIN_FRAC(WIN_FRAC), .WIN_FILE(WIN_FILE)) u_win (
        .clk(clk), .rst_n(rst_n), .in_valid(rv & rstrm), .in_addr(rm),
        .in_re(xs_re), .in_im(xs_im), .out_valid(w_v), .out_re(w_re), .out_im(w_im)
    );

    wire                    f_ready, f_valid, f_done;
    wire signed [WO-1:0]    f_re, f_im;
    wire [ND_LOG2-1:0]      f_pos;
    fft_sdf_blk #(.N_LOG2(ND_LOG2), .W_IN(MEM_W), .TW_W(TW_W), .TW_FRAC(TW_W-2), .TW_FILE(TW_FILE)) u_fft (
        .clk(clk), .rst_n(rst_n), .in_valid(w_v), .in_re(w_re), .in_im(w_im),
        .ready(f_ready), .out_valid(f_valid), .out_re(f_re), .out_im(f_im),
        .out_pos(f_pos), .blk_done(f_done), .err_overrun(err_fft)
    );

    // ---- control FSM -------------------------------------------------------------------------------
    always @(posedge clk) begin
        if (!rst_n) begin
            state       <= S_IDLE;
            k           <= {NRB_LOG2{1'b0}};
            m           <= {ND_LOG2{1'b0}};
            bank_r      <= 1'b0;
            col_done    <= 1'b0;
            busy        <= 1'b0;
            err_overrun <= 1'b0;
        end else begin
            if (f_done) col_done <= 1'b1;
            if (start && busy) err_overrun <= 1'b1;
            if (done) busy <= 1'b0;
            case (state)
                S_IDLE: if (start && !busy) begin
                    bank_r <= bank;
                    k      <= {NRB_LOG2{1'b0}};
                    m      <= {ND_LOG2{1'b0}};
                    busy   <= 1'b1;
                    state  <= clutter_en ? S_PRE : S_STRM;
                end
                S_PRE:  state <= S_SUM;
                S_SUM: begin
                    m <= m + 1'b1;
                    if (m == ND-1) state <= S_SUMW;
                end
                S_SUMW: state <= S_MEAN;
                S_MEAN: state <= S_STRM;
                S_STRM: begin
                    m <= m + 1'b1;
                    if (m == ND-1) state <= S_STRMW;
                end
                default: begin   // S_STRMW : wait for this column's FFT to finish and re-arm
                    if (col_done && f_ready) begin
                        col_done <= 1'b0;
                        if (k == NRB-1) begin
                            state <= S_IDLE;
                        end else begin
                            k     <= k + 1'b1;
                            state <= clutter_en ? S_PRE : S_STRM;
                        end
                    end
                end
            endcase
        end
    end

    // ---- output side: power, fft-shift, power-map write ------------------------------------------------
    reg [NRB_LOG2-1:0] k_out;
    always @(posedge clk) begin
        if (!rst_n || (state == S_IDLE && start && !busy)) k_out <= {NRB_LOG2{1'b0}};
        else if (f_done) k_out <= k_out + 1'b1;
    end

    // Doppler bin d = bitrev(p) with MSB flipped (fft-shift)
    wire [ND_LOG2-1:0] d_br;
    genvar gi;
    generate
        for (gi = 0; gi < ND_LOG2; gi = gi + 1) begin : g_brev
            assign d_br[gi] = f_pos[ND_LOG2-1-gi];
        end
    endgenerate
    wire [ND_LOG2-1:0] d_shift = {~d_br[ND_LOG2-1], d_br[ND_LOG2-2:0]};

    // P1: squares
    reg                 p1_v, p1_last;
    reg [ND_LOG2-1:0]   p1_d;
    reg [NRB_LOG2-1:0]  p1_k;
    reg [2*WO-1:0]      sq_re, sq_im;
    always @(posedge clk) begin
        if (!rst_n) p1_v <= 1'b0; else p1_v <= f_valid;
        sq_re   <= f_re * f_re;
        sq_im   <= f_im * f_im;
        p1_d    <= d_shift;
        p1_k    <= k_out;
        p1_last <= (k_out == NRB-1) && (f_pos == ND-1);
    end

    // P2: sum
    reg                 p2_v, p2_last;
    reg [ND_LOG2-1:0]   p2_d;
    reg [NRB_LOG2-1:0]  p2_k;
    reg [2*WO:0]        psum;
    always @(posedge clk) begin
        if (!rst_n) p2_v <= 1'b0; else p2_v <= p1_v;
        psum    <= {1'b0, sq_re} + {1'b0, sq_im};
        p2_d    <= p1_d;
        p2_k    <= p1_k;
        p2_last <= p1_last;
    end

    // P3: shift, saturate, write
    wire [2*WO:0]  psh  = psum >> PSHIFT;
    wire           povf = |(psh >> PW);
    always @(posedge clk) begin
        if (!rst_n) begin
            rd_we   <= 1'b0;
            done    <= 1'b0;
            sat_pwr <= 1'b0;
        end else begin
            rd_we <= p2_v;
            done  <= p2_v & p2_last;
            if (p2_v & povf) sat_pwr <= 1'b1;
        end
        rd_waddr <= {p2_d, p2_k};
        rd_wdata <= povf ? {PW{1'b1}} : psh[PW-1:0];
    end
endmodule
