// -----------------------------------------------------------------------------
// tb_cmul : stress test of cmul_rnd.   +IN=<hex words {ar,ai,br,bi}>  +OUT=<txt "yr yi sat">
// -----------------------------------------------------------------------------
`timescale 1ns / 1ps
module tb_cmul;
    parameter A_W  = 14;
    parameter B_W  = 16;
    parameter FRAC = 14;
    parameter O_W  = 14;
    parameter NVEC = 1024;
    localparam IW  = 2*A_W + 2*B_W;

    reg clk = 1'b0;
    always #5 clk = ~clk;
    reg rst_n = 1'b0;
    reg in_valid = 1'b0;
    reg signed [A_W-1:0] a_re = 0, a_im = 0;
    reg signed [B_W-1:0] b_re = 0, b_im = 0;
    wire out_valid, out_sat;
    wire signed [O_W-1:0] y_re, y_im;

    cmul_rnd #(.A_W(A_W), .B_W(B_W), .FRAC(FRAC), .O_W(O_W)) dut (
        .clk(clk), .rst_n(rst_n), .in_valid(in_valid), .a_re(a_re), .a_im(a_im), .b_re(b_re), .b_im(b_im),
        .out_valid(out_valid), .y_re(y_re), .y_im(y_im), .out_sat(out_sat)
    );

    reg [IW-1:0] mem [0:NVEC-1];
    reg [4095:0] in_file, out_file;   // 512-character paths
    integer fo, i, seed, nout, gap;
    reg [IW-1:0] w;

    always @(posedge clk) if (out_valid) begin
        $fdisplay(fo, "%0d %0d %0d", y_re, y_im, out_sat);
        nout <= nout + 1;
    end

    initial begin
        nout = 0; seed = 99;
        if (!$value$plusargs("IN=%s", in_file))   begin $display("TB_ERROR missing +IN");  $finish; end
        if (!$value$plusargs("OUT=%s", out_file)) begin $display("TB_ERROR missing +OUT"); $finish; end
        $readmemh(in_file, mem);
        fo = $fopen(out_file, "w");
        repeat (4) @(posedge clk);
        #1 rst_n = 1'b1;
        repeat (2) @(posedge clk);
        #1;
        for (i = 0; i < NVEC; i = i + 1) begin
            gap = $random(seed) & 1;
            if (gap) begin in_valid = 1'b0; @(posedge clk); #1; end
            w = mem[i];
            in_valid = 1'b1;
            a_re = w[IW-1 -: A_W];
            a_im = w[IW-1-A_W -: A_W];
            b_re = w[2*B_W-1 : B_W];
            b_im = w[B_W-1 : 0];
            @(posedge clk); #1;
        end
        in_valid = 1'b0;
        repeat (8) @(posedge clk);
        $fclose(fo);
        $display("TB_DONE outputs=%0d expected=%0d", nout, NVEC);
        $finish;
    end
endmodule
