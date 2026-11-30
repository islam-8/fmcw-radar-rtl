// -----------------------------------------------------------------------------
// tb_fft_blk : self-driving testbench for fft_sdf_blk (burst mode)
//   +IN=<hex file>   NBLK*N lines of {re,im} (W_IN bits each), block-major
//   +OUT=<txt file>  receives one line "pos re im" per valid output beat
//   GAPS=1 inserts pseudo-random idle cycles between input samples.
// -----------------------------------------------------------------------------
`timescale 1ns / 1ps
`ifndef TW_FILE
`define TW_FILE "rom/twiddle_n64_w16.mem"
`endif
module tb_fft_blk;
    parameter N_LOG2 = 6;
    parameter W_IN   = 12;
    parameter TW_W   = 16;
    parameter NBLK   = 4;
    parameter GAPS   = 0;
    localparam N     = 1 << N_LOG2;
    localparam W_OUT = W_IN + N_LOG2 + 1;

    reg clk = 1'b0;
    always #5 clk = ~clk;

    reg                      rst_n = 1'b0;
    reg                      in_valid = 1'b0;
    reg signed [W_IN-1:0]    in_re = 0, in_im = 0;
    wire                     ready, out_valid, blk_done, err_overrun;
    wire signed [W_OUT-1:0]  out_re, out_im;
    wire [N_LOG2-1:0]        out_pos;

    fft_sdf_blk #(.N_LOG2(N_LOG2), .W_IN(W_IN), .TW_W(TW_W), .TW_FRAC(TW_W-2), .TW_FILE(`TW_FILE)) dut (
        .clk(clk), .rst_n(rst_n), .in_valid(in_valid), .in_re(in_re), .in_im(in_im),
        .ready(ready), .out_valid(out_valid), .out_re(out_re), .out_im(out_im),
        .out_pos(out_pos), .blk_done(blk_done), .err_overrun(err_overrun)
    );

    reg [2*W_IN-1:0] vec [0:NBLK*N-1];
    reg [4095:0]     in_file, out_file;   // 512-character paths
    integer fo, blk, i, seed, gap, ndone, nout, xcount;
    reg [2*W_IN-1:0] w;

    // output logger + X checker
    always @(posedge clk) begin
        if (blk_done) ndone <= ndone + 1;
        if (out_valid) begin
            nout <= nout + 1;
            $fdisplay(fo, "%0d %0d %0d", out_pos, out_re, out_im);
            if ((^out_re === 1'bx) || (^out_im === 1'bx)) xcount <= xcount + 1;
        end
    end

    initial begin
        ndone = 0; nout = 0; xcount = 0; seed = 12345;
        if (!$value$plusargs("IN=%s", in_file))   begin $display("TB_ERROR missing +IN");  $finish; end
        if (!$value$plusargs("OUT=%s", out_file)) begin $display("TB_ERROR missing +OUT"); $finish; end
        $readmemh(in_file, vec);
        fo = $fopen(out_file, "w");
        repeat (4) @(posedge clk);
        #1 rst_n = 1'b1;
        repeat (3) @(posedge clk);
        #1;
        for (blk = 0; blk < NBLK; blk = blk + 1) begin
            while (!ready) begin @(posedge clk); #1; end
            for (i = 0; i < N; i = i + 1) begin
                if (GAPS != 0) begin
                    gap = $random(seed) & 3;
                    while (gap > 0) begin
                        in_valid = 1'b0; @(posedge clk); #1; gap = gap - 1;
                    end
                end
                w = vec[blk*N + i];
                in_valid = 1'b1;
                in_re = w[2*W_IN-1:W_IN];
                in_im = w[W_IN-1:0];
                @(posedge clk); #1;
            end
            in_valid = 1'b0;
            while (ndone < blk + 1) begin @(posedge clk); #1; end
            repeat (3) begin @(posedge clk); #1; end
        end
        repeat (10) @(posedge clk);
        $fclose(fo);
        $display("TB_DONE blocks=%0d outputs=%0d expected=%0d xcount=%0d err_overrun=%0d", ndone, nout, NBLK*N, xcount, err_overrun);
        $finish;
    end

    initial begin
        #(NBLK * (N * 8 + 4000) * 10 + 2000000);
        $display("TB_TIMEOUT");
        $finish;
    end
endmodule
