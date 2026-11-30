// -----------------------------------------------------------------------------
// cfar_engine : scans the range-Doppler power map row by row (Doppler bin d = 0 .. N_D-1,
//               range bin r = 0 .. M-1) through cfar_ca_1d and reports detections.
//   Per row M real beats + (G+T) zero pads are issued, 1 per clock (RAM read latency 1).
//   `done` pulses together with the last detection opportunity of the frame.
// -----------------------------------------------------------------------------
`timescale 1ns / 1ps
module cfar_engine #(
    parameter PW      = 32,
    parameter ND_LOG2 = 6,
    parameter M_LOG2  = 8,
    parameter G       = 2,
    parameter T       = 8,
    parameter AW      = 24,
    parameter AF      = 16
) (
    input  wire                           clk,
    input  wire                           rst_n,
    input  wire                           start,
    output reg                            busy,
    output reg                            done,
    output reg                            err_overrun,
    // power-map read port (1-cycle latency)
    output wire [ND_LOG2+M_LOG2-1:0]      rd_addr,
    input  wire [PW-1:0]                  rd_data,
    // static configuration
    input  wire [1:0]                     cfg_mode,
    input  wire [AW-1:0]                  cfg_alpha_full,
    input  wire [AW-1:0]                  cfg_alpha_edge,
    input  wire [PW-1:0]                  cfg_min_pwr,
    // detections
    output reg                            det_valid,
    output reg  [M_LOG2-1:0]              det_r,
    output reg  [ND_LOG2-1:0]             det_d,
    output reg  [PW-1:0]                  det_pwr,
    output reg  [PW+5+AW-AF-1:0]          det_thr
);
    localparam P      = G + T;
    localparam M      = 1 << M_LOG2;
    localparam ND     = 1 << ND_LOG2;
    localparam SLOTS  = M + P;
    localparam SLOT_W = M_LOG2 + 2;

    reg                run;
    reg [ND_LOG2-1:0]  d_cnt;
    reg [SLOT_W-1:0]   s_cnt;
    assign rd_addr = {d_cnt, s_cnt[M_LOG2-1:0]};

    // issue stage tags -> core inputs (one cycle later, matching the RAM read latency)
    reg v1, first1, pad1;
    always @(posedge clk) begin
        if (!rst_n) v1 <= 1'b0; else v1 <= run;
        first1 <= (s_cnt == 0);
        pad1   <= (s_cnt >= M);
    end
    wire [PW-1:0] x_in = pad1 ? {PW{1'b0}} : rd_data;

    wire                       o_valid, o_det;
    wire [M_LOG2-1:0]          o_idx;
    wire [PW-1:0]              o_pwr;
    wire [PW+5+AW-AF-1:0]      o_thr;

    cfar_ca_1d #(.PW(PW), .M_LOG2(M_LOG2), .G(G), .T(T), .AW(AW), .AF(AF)) u_core (
        .clk(clk), .rst_n(rst_n), .in_valid(v1), .in_first(first1), .in_pwr(x_in),
        .cfg_mode(cfg_mode), .cfg_alpha_full(cfg_alpha_full), .cfg_alpha_edge(cfg_alpha_edge),
        .cfg_min_pwr(cfg_min_pwr),
        .o_valid(o_valid), .o_idx(o_idx), .o_pwr(o_pwr), .o_thr(o_thr), .o_det(o_det)
    );

    reg [ND_LOG2-1:0] row_o;
    wire last_cell = o_valid && (o_idx == M-1);

    always @(posedge clk) begin
        if (!rst_n) begin
            run         <= 1'b0;
            busy        <= 1'b0;
            done        <= 1'b0;
            err_overrun <= 1'b0;
            d_cnt       <= {ND_LOG2{1'b0}};
            s_cnt       <= {SLOT_W{1'b0}};
            row_o       <= {ND_LOG2{1'b0}};
            det_valid   <= 1'b0;
        end else begin
            done      <= 1'b0;
            det_valid <= o_valid & o_det;

            if (start) begin
                if (busy) begin
                    err_overrun <= 1'b1;
                end else begin
                    run   <= 1'b1;
                    busy  <= 1'b1;
                    d_cnt <= {ND_LOG2{1'b0}};
                    s_cnt <= {SLOT_W{1'b0}};
                    row_o <= {ND_LOG2{1'b0}};
                end
            end

            if (run) begin
                if (s_cnt == SLOTS-1) begin
                    s_cnt <= {SLOT_W{1'b0}};
                    if (d_cnt == ND-1) run <= 1'b0;
                    else               d_cnt <= d_cnt + 1'b1;
                end else begin
                    s_cnt <= s_cnt + 1'b1;
                end
            end

            if (last_cell) begin
                row_o <= row_o + 1'b1;
                if (row_o == ND-1) begin
                    done <= 1'b1;
                    busy <= 1'b0;
                end
            end
        end
        det_r   <= o_idx;
        det_d   <= row_o;
        det_pwr <= o_pwr;
        det_thr <= o_thr;
    end
endmodule
