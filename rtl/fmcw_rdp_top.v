// -----------------------------------------------------------------------------
// fmcw_rdp_top : FMCW radar range-Doppler processor with CFAR detection
//
//   ADC I/Q --> range_proc --> [corner-turn RAM, ping-pong] --> doppler_proc
//           --> [range-Doppler power-map RAM] --> cfar_engine --> detection stream
//
//   Frame flow (frame period >> processing time, see README for the cycle budget):
//     chirps 0..N_D-1 arrive -> frame_ready -> Doppler/power for all N/2 range bins ->
//     dop_done -> CFAR scan of the N_D x N/2 map -> frame_done
//
//   Static configuration inputs (tie off or drive from a CSR block):
//     cfg_clutter_en, cfg_cfar_mode (0 CA / 1 GO / 2 SO), cfg_alpha_full/edge (Q.AF), cfg_min_pwr
//   status[0] sat_range  [1] sat_power  [2] err_range_overrun  [3] err_doppler_fft
//          [4] err_doppler_overrun  [5] err_cfar_overrun      (all sticky until reset)
// -----------------------------------------------------------------------------
`timescale 1ns / 1ps
`ifndef RDP_TW_FILE_R
`define RDP_TW_FILE_R "rom/twiddle_n512_w16.mem"
`endif
`ifndef RDP_TW_FILE_D
`define RDP_TW_FILE_D "rom/twiddle_n64_w16.mem"
`endif
`ifndef RDP_WIN_FILE_R
`define RDP_WIN_FILE_R "rom/win_hann_n512_q15.mem"
`endif
`ifndef RDP_WIN_FILE_D
`define RDP_WIN_FILE_D "rom/win_hann_n64_q15.mem"
`endif
module fmcw_rdp_top #(
    parameter N_LOG2    = 9,          // samples per chirp = 2^N_LOG2
    parameter ND_LOG2   = 6,          // chirps per frame  = 2^ND_LOG2
    parameter ADC_W     = 12,
    parameter FRAC_W    = 2,
    parameter TW_W      = 16,
    parameter WIN_FRAC  = 15,
    parameter MEM_W     = 16,
    parameter RNG_SHIFT = 6,
    parameter PW        = 32,
    parameter PSHIFT    = 0,
    parameter CFAR_G    = 2,
    parameter CFAR_T    = 8,
    parameter AW        = 24,
    parameter AF        = 16,
    parameter TW_FILE_R  = `RDP_TW_FILE_R,
    parameter TW_FILE_D  = `RDP_TW_FILE_D,
    parameter WIN_FILE_R = `RDP_WIN_FILE_R,
    parameter WIN_FILE_D = `RDP_WIN_FILE_D
) (
    input  wire                         clk,
    input  wire                         rst_n,
    // static configuration
    input  wire                         cfg_clutter_en,
    input  wire [1:0]                   cfg_cfar_mode,
    input  wire [AW-1:0]                cfg_alpha_full,
    input  wire [AW-1:0]                cfg_alpha_edge,
    input  wire [PW-1:0]                cfg_min_pwr,
    // ADC stream
    input  wire                         s_valid,
    input  wire                         s_sof,
    input  wire signed [ADC_W-1:0]      s_i,
    input  wire signed [ADC_W-1:0]      s_q,
    // detections
    output wire                         det_valid,
    output wire [N_LOG2-2:0]            det_r,
    output wire [ND_LOG2-1:0]           det_d,
    output wire [PW-1:0]                det_pwr,
    output wire [PW+5+AW-AF-1:0]        det_thr,
    output wire                         frame_done,
    output wire [5:0]                   status
);
    localparam NRB_LOG2 = N_LOG2 - 1;
    localparam CT_AW    = N_LOG2 + ND_LOG2;
    localparam RD_AW    = ND_LOG2 + NRB_LOG2;

    // ---- range stage -------------------------------------------------------------------------------
    wire                  ct_we;
    wire [CT_AW-1:0]      ct_waddr;
    wire [2*MEM_W-1:0]    ct_wdata;
    wire                  frame_ready, frame_bank;
    wire                  sat_range, err_range;

    range_proc #(
        .N_LOG2(N_LOG2), .ND_LOG2(ND_LOG2), .ADC_W(ADC_W), .FRAC_W(FRAC_W), .TW_W(TW_W),
        .WIN_FRAC(WIN_FRAC), .MEM_W(MEM_W), .RNG_SHIFT(RNG_SHIFT),
        .TW_FILE(TW_FILE_R), .WIN_FILE(WIN_FILE_R)
    ) u_range (
        .clk(clk), .rst_n(rst_n),
        .s_valid(s_valid), .s_sof(s_sof), .s_i(s_i), .s_q(s_q),
        .ct_we(ct_we), .ct_waddr(ct_waddr), .ct_wdata(ct_wdata),
        .frame_ready(frame_ready), .frame_bank(frame_bank),
        .sat_range(sat_range), .err_overrun(err_range)
    );

    // ---- corner-turn memory -------------------------------------------------------------------------
    wire [CT_AW-1:0]      ct_raddr;
    wire [2*MEM_W-1:0]    ct_rdata;
    dpram #(.AW(CT_AW), .DW(2*MEM_W)) u_ct_ram (
        .clk(clk), .we(ct_we), .waddr(ct_waddr), .wdata(ct_wdata),
        .raddr(ct_raddr), .rdata(ct_rdata)
    );

    // ---- Doppler stage -------------------------------------------------------------------------------
    wire                  rd_we;
    wire [RD_AW-1:0]      rd_waddr;
    wire [PW-1:0]         rd_wdata;
    wire                  dop_busy, dop_done, sat_pwr, err_dop_fft, err_dop_ovr;

    doppler_proc #(
        .ND_LOG2(ND_LOG2), .NRB_LOG2(NRB_LOG2), .MEM_W(MEM_W), .TW_W(TW_W), .WIN_FRAC(WIN_FRAC),
        .PW(PW), .PSHIFT(PSHIFT), .TW_FILE(TW_FILE_D), .WIN_FILE(WIN_FILE_D)
    ) u_doppler (
        .clk(clk), .rst_n(rst_n), .start(frame_ready), .bank(frame_bank), .clutter_en(cfg_clutter_en),
        .ct_raddr(ct_raddr), .ct_rdata(ct_rdata),
        .rd_we(rd_we), .rd_waddr(rd_waddr), .rd_wdata(rd_wdata),
        .busy(dop_busy), .done(dop_done), .sat_pwr(sat_pwr), .err_fft(err_dop_fft),
        .err_overrun(err_dop_ovr)
    );

    // ---- range-Doppler power map --------------------------------------------------------------------------
    wire [RD_AW-1:0]      rdm_raddr;
    wire [PW-1:0]         rdm_rdata;
    dpram #(.AW(RD_AW), .DW(PW)) u_rd_ram (
        .clk(clk), .we(rd_we), .waddr(rd_waddr), .wdata(rd_wdata),
        .raddr(rdm_raddr), .rdata(rdm_rdata)
    );

    // ---- CFAR stage ---------------------------------------------------------------------------------------------
    wire cfar_busy, err_cfar;
    cfar_engine #(
        .PW(PW), .ND_LOG2(ND_LOG2), .M_LOG2(NRB_LOG2), .G(CFAR_G), .T(CFAR_T), .AW(AW), .AF(AF)
    ) u_cfar (
        .clk(clk), .rst_n(rst_n), .start(dop_done), .busy(cfar_busy), .done(frame_done),
        .err_overrun(err_cfar), .rd_addr(rdm_raddr), .rd_data(rdm_rdata),
        .cfg_mode(cfg_cfar_mode), .cfg_alpha_full(cfg_alpha_full), .cfg_alpha_edge(cfg_alpha_edge),
        .cfg_min_pwr(cfg_min_pwr),
        .det_valid(det_valid), .det_r(det_r), .det_d(det_d), .det_pwr(det_pwr), .det_thr(det_thr)
    );

    assign status = {err_cfar, err_dop_ovr, err_dop_fft, err_range, sat_pwr, sat_range};

    wire unused_ok = &{1'b0, dop_busy, cfar_busy};
endmodule
