// -----------------------------------------------------------------------------
// fft_sdf_blk : burst / block-mode wrapper around fft_sdf
//
//   Accepts N valid samples (arbitrary idle gaps) while `ready`; then
//     FLUSH : injects N-1 zero beats at full clock rate so the pipeline drains
//     DRAIN : waits for the N-th output (blk_done, same beat as out_pos == N-1)
//     CLR   : one-cycle synchronous clear of the core (counters / primed flags)
//   and returns to IDLE.  Exactly N outputs (valid beats) are produced per block.
//   Input presented while not `ready` is dropped and sets the sticky err_overrun.
// -----------------------------------------------------------------------------
`timescale 1ns / 1ps
module fft_sdf_blk #(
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
    output wire                          ready,
    output wire                          out_valid,
    output wire signed [W_IN+N_LOG2:0]   out_re,
    output wire signed [W_IN+N_LOG2:0]   out_im,
    output wire [N_LOG2-1:0]             out_pos,
    output wire                          blk_done,
    output reg                           err_overrun
);
    localparam N = 1 << N_LOG2;
    localparam [1:0] S_IDLE = 2'd0, S_FLUSH = 2'd1, S_DRAIN = 2'd2, S_CLR = 2'd3;

    reg [1:0]         state;
    reg [N_LOG2-1:0]  cnt;

    wire core_rst_n = rst_n & (state != S_CLR);
    wire core_valid = ((state == S_IDLE) & in_valid) | (state == S_FLUSH);
    wire signed [W_IN-1:0] core_re = (state == S_FLUSH) ? {W_IN{1'b0}} : in_re;
    wire signed [W_IN-1:0] core_im = (state == S_FLUSH) ? {W_IN{1'b0}} : in_im;

    fft_sdf #(.N_LOG2(N_LOG2), .W_IN(W_IN), .TW_W(TW_W), .TW_FRAC(TW_FRAC), .TW_FILE(TW_FILE)) u_core (
        .clk(clk), .rst_n(core_rst_n),
        .in_valid(core_valid), .in_re(core_re), .in_im(core_im),
        .out_valid(out_valid), .out_re(out_re), .out_im(out_im), .out_pos(out_pos)
    );

    assign ready    = (state == S_IDLE);
    assign blk_done = (state == S_DRAIN) & out_valid & (out_pos == N-1);

    always @(posedge clk) begin
        if (!rst_n) begin
            state       <= S_IDLE;
            cnt         <= {N_LOG2{1'b0}};
            err_overrun <= 1'b0;
        end else begin
            if (in_valid && (state != S_IDLE)) err_overrun <= 1'b1;
            case (state)
                S_IDLE: if (in_valid) begin
                    if (cnt == N-1) begin
                        state <= S_FLUSH;
                        cnt   <= {N_LOG2{1'b0}};
                    end else begin
                        cnt <= cnt + 1'b1;
                    end
                end
                S_FLUSH: begin
                    if (cnt == N-2) begin
                        state <= S_DRAIN;
                        cnt   <= {N_LOG2{1'b0}};
                    end else begin
                        cnt <= cnt + 1'b1;
                    end
                end
                S_DRAIN: if (blk_done) state <= S_CLR;
                default: begin   // S_CLR
                    state <= S_IDLE;
                    cnt   <= {N_LOG2{1'b0}};
                end
            endcase
        end
    end
endmodule
