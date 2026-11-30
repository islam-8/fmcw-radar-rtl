// -----------------------------------------------------------------------------
// cfar_ca_1d : streaming 1-D CFAR detector (CA / GO / SO) along range, square-law (power) input
//
//   For the cell under test (CUT) c of a row of M cells:
//     lead window = cells [c-G-T, c-G-1]      lag window = cells [c+G+1, c+G+T]
//     CA : ref = lead_sum + lag_sum      GO : ref = max(lead_sum, lag_sum)      SO : ref = min(...)
//     threshold  thr = (ref * ALPHA) >> AF      detection  <=>  p[c] > thr  &&  p[c] >= min_pwr
//   ALPHA = cfg_alpha_full when both windows lie inside the row, cfg_alpha_edge when only
//   one does (single-sided window, a different alpha keeps the Pfa constant at the edges).
//   A CUT with no complete window is never declared a detection.
//
//   Input protocol: per row, M power words followed by P = G+T zero pad beats (M+P beats);
//   `in_first` marks the first beat of a row.  Sums are kept by incremental update
//   (sum += new - old) so the cost is independent of T.  Output: one result per CUT,
//   in order, 4 cycles after the beat that completes the CUT's lag window.
//   Constraints: T <= 16 (accumulator headroom), M >= 2*(G+T)+1.
// -----------------------------------------------------------------------------
`timescale 1ns / 1ps
module cfar_ca_1d #(
    parameter PW     = 32,
    parameter M_LOG2 = 8,
    parameter G      = 2,
    parameter T      = 8,
    parameter AW     = 24,
    parameter AF     = 16
) (
    input  wire                        clk,
    input  wire                        rst_n,
    input  wire                        in_valid,
    input  wire                        in_first,
    input  wire [PW-1:0]               in_pwr,
    input  wire [1:0]                  cfg_mode,          // 0 CA, 1 GO, 2 SO
    input  wire [AW-1:0]               cfg_alpha_full,
    input  wire [AW-1:0]               cfg_alpha_edge,
    input  wire [PW-1:0]               cfg_min_pwr,
    output reg                         o_valid,
    output reg  [M_LOG2-1:0]           o_idx,
    output reg  [PW-1:0]               o_pwr,
    output reg  [PW+5+AW-AF-1:0]       o_thr,
    output reg                         o_det
);
    localparam P      = G + T;
    localparam M      = 1 << M_LOG2;
    localparam SW     = PW + 5;                 // two sums of <=16 words
    localparam K      = 2*P + 1;
    localparam SLOT_W = M_LOG2 + 2;
    localparam PRD_W  = SW + AW;

    // ---- slot counter ------------------------------------------------------------------
    reg  [SLOT_W-1:0] slot;
    wire [SLOT_W-1:0] slot_e = in_first ? {SLOT_W{1'b0}} : slot;
    always @(posedge clk) begin
        if (!rst_n)         slot <= {SLOT_W{1'b0}};
        else if (in_valid)  slot <= slot_e + 1'b1;
    end

    // ---- delay line and incremental window sums ---------------------------------------------
    reg [PW-1:0] dl [0:K-1];
    reg [SW-1:0] lag_sum, lead_sum;
    integer i;
    always @(posedge clk) begin
        if (!rst_n) begin
            for (i = 0; i < K; i = i + 1) dl[i] <= {PW{1'b0}};
            lag_sum  <= {SW{1'b0}};
            lead_sum <= {SW{1'b0}};
        end else if (in_valid) begin
            dl[0] <= in_pwr;
            for (i = 1; i < K; i = i + 1) dl[i] <= dl[i-1];
            lag_sum  <= lag_sum  + {{(SW-PW){1'b0}}, in_pwr}   - {{(SW-PW){1'b0}}, dl[T-1]};
            lead_sum <= lead_sum + {{(SW-PW){1'b0}}, dl[P+G]}  - {{(SW-PW){1'b0}}, dl[2*P]};
        end
    end

    // ---- stage A : CUT bookkeeping ----------------------------------------------------------------
    wire [SLOT_W-1:0] c_full = slot_e - P;
    reg                a_v, a_lead, a_lag;
    reg [M_LOG2-1:0]   a_c;
    always @(posedge clk) begin
        if (!rst_n) a_v <= 1'b0;
        else        a_v <= in_valid && (slot_e >= P);
        a_c    <= c_full[M_LOG2-1:0];
        a_lead <= (c_full >= P);
        a_lag  <= ((c_full + P) <= (M - 1));
    end

    // ---- stage B : reference selection ---------------------------------------------------------------
    reg [SW-1:0] ref_both;
    always @* begin
        case (cfg_mode)
            2'd1:    ref_both = (lead_sum > lag_sum) ? lead_sum : lag_sum;
            2'd2:    ref_both = (lead_sum < lag_sum) ? lead_sum : lag_sum;
            default: ref_both = lead_sum + lag_sum;
        endcase
    end
    wire both = a_lead & a_lag;

    reg                b_v, b_any;
    reg [M_LOG2-1:0]   b_c;
    reg [PW-1:0]       b_cut;
    reg [SW-1:0]       b_ref;
    reg [AW-1:0]       b_alpha;
    always @(posedge clk) begin
        if (!rst_n) b_v <= 1'b0; else b_v <= a_v;
        b_c     <= a_c;
        b_cut   <= dl[P];
        b_any   <= a_lead | a_lag;
        b_ref   <= both ? ref_both : (a_lead ? lead_sum : (a_lag ? lag_sum : {SW{1'b0}}));
        b_alpha <= both ? cfg_alpha_full : cfg_alpha_edge;
    end

    // ---- stage C : threshold multiply ------------------------------------------------------------------
    reg                c_v, c_any;
    reg [M_LOG2-1:0]   c_c;
    reg [PW-1:0]       c_cut;
    reg [PRD_W-1:0]    c_prod;
    always @(posedge clk) begin
        if (!rst_n) c_v <= 1'b0; else c_v <= b_v;
        c_c    <= b_c;
        c_cut  <= b_cut;
        c_any  <= b_any;
        c_prod <= b_ref * b_alpha;
    end

    // ---- stage D : scale + compare ------------------------------------------------------------------------
    wire [PRD_W-1:0] thr_w = c_prod >> AF;
    wire [PRD_W-1:0] cut_w = {{(PRD_W-PW){1'b0}}, c_cut};
    always @(posedge clk) begin
        if (!rst_n) o_valid <= 1'b0; else o_valid <= c_v;
        o_idx <= c_c;
        o_pwr <= c_cut;
        o_thr <= thr_w[PW+5+AW-AF-1:0];
        o_det <= c_any && (cut_w > thr_w) && (c_cut >= cfg_min_pwr);
    end
endmodule
