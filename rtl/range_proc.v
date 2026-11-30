// -----------------------------------------------------------------------------
// range_proc : fast-time (range) processing
//
//   ADC I/Q stream -> << FRAC_W -> range window -> N-point FFT (burst mode) ->
//   keep bins 0..N/2-1 -> round >> RNG_SHIFT, saturate to MEM_W -> corner-turn memory.
//
//   Corner-turn memory layout (word = {re, im}):  addr = { bank, bin k, chirp m }
//   so the Doppler stage reads one range bin's N_D chirps from consecutive addresses.
//   `bank` ping-pongs every frame.  `frame_ready` pulses (with `frame_bank`) once the
//   last chirp's samples of a frame have been written.
//
//   Timing contract: after the last sample of a chirp the FFT needs N + ~4*log2(N)
//   cycles to flush; the next chirp's first sample must arrive after that
//   (violations set err_overrun and drop the samples).
// -----------------------------------------------------------------------------
`timescale 1ns / 1ps
module range_proc #(
    parameter N_LOG2    = 9,
    parameter ND_LOG2   = 6,
    parameter ADC_W     = 12,
    parameter FRAC_W    = 2,
    parameter TW_W      = 16,
    parameter WIN_FRAC  = 15,
    parameter MEM_W     = 16,
    parameter RNG_SHIFT = 6,
    parameter TW_FILE   = "rom/twiddle_n512_w16.mem",
    parameter WIN_FILE  = "rom/win_hann_n512_q15.mem"
) (
    input  wire                        clk,
    input  wire                        rst_n,
    // ADC interface (no back-pressure)
    input  wire                        s_valid,
    input  wire                        s_sof,        // with the first sample of the first chirp of a frame
    input  wire signed [ADC_W-1:0]     s_i,
    input  wire signed [ADC_W-1:0]     s_q,
    // corner-turn memory write port
    output reg                         ct_we,
    output reg  [N_LOG2+ND_LOG2-1:0]   ct_waddr,
    output reg  [2*MEM_W-1:0]          ct_wdata,
    // frame handshake
    output reg                         frame_ready,
    output reg                         frame_bank,
    // status
    output reg                         sat_range,
    output wire                        err_overrun
);
    localparam N        = 1 << N_LOG2;
    localparam ND       = 1 << ND_LOG2;
    localparam W0       = ADC_W + FRAC_W;              // FFT input width
    localparam W_FFT    = W0 + N_LOG2 + 1;             // FFT output width
    localparam SH_W     = W_FFT + 1;                   // headroom for the rounding add

    // ---- sample / chirp counters ---------------------------------------------
    reg [N_LOG2-1:0]  n_cnt;
    reg [ND_LOG2-1:0] m_cnt;
    reg               bank;
    wire [N_LOG2-1:0]  n_eff  = s_sof ? {N_LOG2{1'b0}}  : n_cnt;
    wire [ND_LOG2-1:0] m_eff  = s_sof ? {ND_LOG2{1'b0}} : m_cnt;
    wire               last_n = (n_eff == N-1);
    wire               last_m = (m_eff == ND-1);

    reg [ND_LOG2-1:0]  m_proc;
    reg                bank_proc;
    reg                last_chirp_proc;

    always @(posedge clk) begin
        if (!rst_n) begin
            n_cnt <= {N_LOG2{1'b0}};
            m_cnt <= {ND_LOG2{1'b0}};
            bank  <= 1'b0;
        end else if (s_valid) begin
            if (last_n) begin
                n_cnt <= {N_LOG2{1'b0}};
                m_cnt <= last_m ? {ND_LOG2{1'b0}} : (m_eff + 1'b1);
                if (last_m) bank <= ~bank;
            end else begin
                n_cnt <= n_eff + 1'b1;
                m_cnt <= m_eff;
            end
        end
    end

    always @(posedge clk) begin
        if (s_valid && last_n) begin
            m_proc          <= m_eff;
            bank_proc       <= bank;
            last_chirp_proc <= last_m;
        end
    end

    // ---- window ---------------------------------------------------------------
    wire signed [W0-1:0] xi_s, xq_s;      // ADC word << FRAC_W (extra fractional bits)
    generate
        if (FRAC_W == 0) begin : g_nofrac
            assign xi_s = s_i;
            assign xq_s = s_q;
        end else begin : g_frac
            assign xi_s = {s_i, {FRAC_W{1'b0}}};
            assign xq_s = {s_q, {FRAC_W{1'b0}}};
        end
    endgenerate

    wire                 w_v;
    wire signed [W0-1:0] w_re, w_im;
    win_mult #(.ADDR_W(N_LOG2), .IN_W(W0), .WIN_FRAC(WIN_FRAC), .WIN_FILE(WIN_FILE)) u_win (
        .clk(clk), .rst_n(rst_n), .in_valid(s_valid), .in_addr(n_eff),
        .in_re(xi_s), .in_im(xq_s), .out_valid(w_v), .out_re(w_re), .out_im(w_im)
    );

    // ---- range FFT (burst mode) -------------------------------------------------------
    wire                      f_ready, f_valid, f_done;
    wire signed [W_FFT-1:0]   f_re, f_im;
    wire [N_LOG2-1:0]         f_pos;
    fft_sdf_blk #(.N_LOG2(N_LOG2), .W_IN(W0), .TW_W(TW_W), .TW_FRAC(TW_W-2), .TW_FILE(TW_FILE)) u_fft (
        .clk(clk), .rst_n(rst_n), .in_valid(w_v), .in_re(w_re), .in_im(w_im),
        .ready(f_ready), .out_valid(f_valid), .out_re(f_re), .out_im(f_im),
        .out_pos(f_pos), .blk_done(f_done), .err_overrun(err_overrun)
    );

    // ---- bin index of the output beat: k = bitrev_{N_LOG2-1}(p[N_LOG2-1:1]) (p even <=> k < N/2) --
    wire [N_LOG2-2:0] k_bin;
    genvar gi;
    generate
        for (gi = 0; gi < N_LOG2-1; gi = gi + 1) begin : g_brev
            assign k_bin[gi] = f_pos[N_LOG2-1-gi];
        end
    endgenerate

    // ---- requantise: round-half-up >> RNG_SHIFT, saturate to MEM_W -----------------------------
    localparam [SH_W-1:0] RNDS_U = (RNG_SHIFT == 0) ? {SH_W{1'b0}} : ({{(SH_W-1){1'b0}}, 1'b1} << (RNG_SHIFT - 1));
    wire signed [SH_W-1:0] RNDS = RNDS_U;
    localparam signed [MEM_W-1:0] MAXV = {1'b0, {(MEM_W-1){1'b1}}};
    localparam signed [MEM_W-1:0] MINV = {1'b1, {(MEM_W-1){1'b0}}};
    localparam signed [SH_W-1:0]  MAXX = {{(SH_W-MEM_W+1){1'b0}}, {(MEM_W-1){1'b1}}};
    localparam signed [SH_W-1:0]  MINX = {{(SH_W-MEM_W+1){1'b1}}, {(MEM_W-1){1'b0}}};

    wire signed [SH_W-1:0] f_re_x = {f_re[W_FFT-1], f_re};
    wire signed [SH_W-1:0] f_im_x = {f_im[W_FFT-1], f_im};
    wire signed [SH_W-1:0] q_re = (f_re_x + RNDS) >>> RNG_SHIFT;
    wire signed [SH_W-1:0] q_im = (f_im_x + RNDS) >>> RNG_SHIFT;
    wire hi_re = (q_re > MAXX), lo_re = (q_re < MINX);
    wire hi_im = (q_im > MAXX), lo_im = (q_im < MINX);
    wire signed [MEM_W-1:0] s_re = hi_re ? MAXV : (lo_re ? MINV : q_re[MEM_W-1:0]);
    wire signed [MEM_W-1:0] s_im = hi_im ? MAXV : (lo_im ? MINV : q_im[MEM_W-1:0]);

    wire wr_en = f_valid & ~f_pos[0];

    always @(posedge clk) begin
        if (!rst_n) begin
            ct_we     <= 1'b0;
            sat_range <= 1'b0;
        end else begin
            ct_we <= wr_en;
            if (wr_en & (hi_re | lo_re | hi_im | lo_im)) sat_range <= 1'b1;
        end
        ct_waddr <= {bank_proc, k_bin, m_proc};
        ct_wdata <= {s_re, s_im};
    end

    // ---- frame completion ------------------------------------------------------------------------
    // The last *written* beat is p = N-2 (one beat before blk_done); the registered write lands
    // before blk_done, so the 2-cycle delayed strobe is safe for the reader.
    reg bd_q;
    always @(posedge clk) begin
        if (!rst_n) begin
            bd_q        <= 1'b0;
            frame_ready <= 1'b0;
            frame_bank  <= 1'b0;
        end else begin
            bd_q        <= f_done & last_chirp_proc;
            frame_ready <= bd_q;
            if (bd_q) frame_bank <= bank_proc;
        end
    end

    // keep lint quiet about the (intentionally) unused ready flag
    wire unused_ok = &{1'b0, f_ready};
endmodule
