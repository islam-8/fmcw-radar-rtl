// -----------------------------------------------------------------------------
// tb_fft_stream : continuous-streaming test of the raw fft_sdf core
//   NBLK blocks are fed back-to-back (one sample per clock, no gaps), followed by N-1
//   zero beats.  Reports the output span so throughput = 1 sample/clock can be asserted.
// -----------------------------------------------------------------------------
`timescale 1ns / 1ps
`ifndef TW_FILE
`define TW_FILE "rom/twiddle_n64_w16.mem"
`endif
module tb_fft_stream;
    parameter N_LOG2 = 6;
    parameter W_IN   = 12;
    parameter TW_W   = 16;
    parameter NBLK   = 6;
    localparam N     = 1 << N_LOG2;
    localparam W_OUT = W_IN + N_LOG2 + 1;

    reg clk = 1'b0;
    always #5 clk = ~clk;

    reg                      rst_n = 1'b0;
    reg                      in_valid = 1'b0;
    reg signed [W_IN-1:0]    in_re = 0, in_im = 0;
    wire                     out_valid;
    wire signed [W_OUT-1:0]  out_re, out_im;
    wire [N_LOG2-1:0]        out_pos;

    fft_sdf #(.N_LOG2(N_LOG2), .W_IN(W_IN), .TW_W(TW_W), .TW_FRAC(TW_W-2), .TW_FILE(`TW_FILE)) dut (
        .clk(clk), .rst_n(rst_n), .in_valid(in_valid), .in_re(in_re), .in_im(in_im),
        .out_valid(out_valid), .out_re(out_re), .out_im(out_im), .out_pos(out_pos)
    );

    reg [2*W_IN-1:0] vec [0:NBLK*N-1];
    reg [4095:0]     in_file, out_file;   // 512-character paths
    integer fo, i, cyc, first_out, last_out, nout, gaps_in_span;
    reg [2*W_IN-1:0] w;
    reg              seen_valid, prev_valid;

    always @(posedge clk) begin
        cyc <= cyc + 1;
        if (out_valid) begin
            if (!seen_valid) first_out <= cyc;
            seen_valid <= 1'b1;
            last_out   <= cyc;
            nout       <= nout + 1;
            $fdisplay(fo, "%0d %0d %0d", out_pos, out_re, out_im);
        end else if (seen_valid && nout < NBLK*N) begin
            gaps_in_span <= gaps_in_span + 1;
        end
    end

    initial begin
        cyc = 0; first_out = 0; last_out = 0; nout = 0; gaps_in_span = 0; seen_valid = 0;
        if (!$value$plusargs("IN=%s", in_file))   begin $display("TB_ERROR missing +IN");  $finish; end
        if (!$value$plusargs("OUT=%s", out_file)) begin $display("TB_ERROR missing +OUT"); $finish; end
        $readmemh(in_file, vec);
        fo = $fopen(out_file, "w");
        repeat (4) @(posedge clk);
        #1 rst_n = 1'b1;
        repeat (3) @(posedge clk);
        #1;
        for (i = 0; i < NBLK*N; i = i + 1) begin
            w = vec[i];
            in_valid = 1'b1; in_re = w[2*W_IN-1:W_IN]; in_im = w[W_IN-1:0];
            @(posedge clk); #1;
        end
        for (i = 0; i < N-1; i = i + 1) begin
            in_valid = 1'b1; in_re = 0; in_im = 0;
            @(posedge clk); #1;
        end
        in_valid = 1'b0;
        repeat (4*N_LOG2 + 40) @(posedge clk);
        $fclose(fo);
        $display("TB_DONE outputs=%0d expected=%0d span=%0d gaps_in_span=%0d first_out_cycle=%0d", nout, NBLK*N, last_out-first_out+1, gaps_in_span, first_out);
        $finish;
    end
endmodule
