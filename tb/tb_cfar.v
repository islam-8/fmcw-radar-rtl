// -----------------------------------------------------------------------------
// tb_cfar : stand-alone stress test of cfar_ca_1d
//   +IN=<hex>   NROWS*M words of PW bits ;  +OUT=<txt>  "row idx pwr thr det" per CUT
//   +MODE= +ALPHA_FULL= +ALPHA_EDGE= +MINP=      GAPS=1 -> random idle cycles between beats
// -----------------------------------------------------------------------------
`timescale 1ns / 1ps
module tb_cfar;
    parameter PW     = 32;
    parameter M_LOG2 = 6;
    parameter G      = 2;
    parameter T      = 8;
    parameter AW     = 24;
    parameter AF     = 16;
    parameter NROWS  = 4;
    parameter GAPS   = 0;
    localparam M     = 1 << M_LOG2;
    localparam P     = G + T;
    localparam THR_W = PW + 5 + AW - AF;

    reg clk = 1'b0;
    always #5 clk = ~clk;
    reg rst_n = 1'b0;
    reg in_valid = 1'b0, in_first = 1'b0;
    reg [PW-1:0] in_pwr = 0;
    reg [1:0] cfg_mode = 0;
    reg [AW-1:0] cfg_alpha_full = 0, cfg_alpha_edge = 0;
    reg [PW-1:0] cfg_min_pwr = 0;
    wire o_valid, o_det;
    wire [M_LOG2-1:0] o_idx;
    wire [PW-1:0] o_pwr;
    wire [THR_W-1:0] o_thr;

    cfar_ca_1d #(.PW(PW), .M_LOG2(M_LOG2), .G(G), .T(T), .AW(AW), .AF(AF)) dut (
        .clk(clk), .rst_n(rst_n), .in_valid(in_valid), .in_first(in_first), .in_pwr(in_pwr),
        .cfg_mode(cfg_mode), .cfg_alpha_full(cfg_alpha_full), .cfg_alpha_edge(cfg_alpha_edge),
        .cfg_min_pwr(cfg_min_pwr),
        .o_valid(o_valid), .o_idx(o_idx), .o_pwr(o_pwr), .o_thr(o_thr), .o_det(o_det)
    );

    reg [PW-1:0] mem [0:NROWS*M-1];
    reg [4095:0] in_file, out_file;   // 512-character paths
    integer fo, r, s, seed, gap, tmp, nout, row_o;

    always @(posedge clk) begin
        if (o_valid) begin
            $fdisplay(fo, "%0d %0d %0d %0d %0d", row_o, o_idx, o_pwr, o_thr, o_det);
            nout <= nout + 1;
            if (o_idx == M-1) row_o <= row_o + 1;
        end
    end

    initial begin
        nout = 0; row_o = 0; seed = 777;
        if (!$value$plusargs("IN=%s", in_file))   begin $display("TB_ERROR missing +IN");  $finish; end
        if (!$value$plusargs("OUT=%s", out_file)) begin $display("TB_ERROR missing +OUT"); $finish; end
        if ($value$plusargs("MODE=%d", tmp))       cfg_mode = tmp;
        if ($value$plusargs("ALPHA_FULL=%d", tmp)) cfg_alpha_full = tmp;
        if ($value$plusargs("ALPHA_EDGE=%d", tmp)) cfg_alpha_edge = tmp;
        if ($value$plusargs("MINP=%d", tmp))       cfg_min_pwr = tmp;
        $readmemh(in_file, mem);
        fo = $fopen(out_file, "w");
        repeat (4) @(posedge clk);
        #1 rst_n = 1'b1;
        repeat (3) @(posedge clk);
        #1;
        for (r = 0; r < NROWS; r = r + 1) begin
            for (s = 0; s < M + P; s = s + 1) begin
                if (GAPS != 0) begin
                    gap = $random(seed) & 3;
                    while (gap > 0) begin in_valid = 1'b0; in_first = 1'b0; @(posedge clk); #1; gap = gap - 1; end
                end
                in_valid = 1'b1;
                in_first = (s == 0);
                in_pwr   = (s < M) ? mem[r*M + s] : {PW{1'b0}};
                @(posedge clk); #1;
            end
        end
        in_valid = 1'b0; in_first = 1'b0;
        repeat (20) @(posedge clk);
        $fclose(fo);
        $display("TB_DONE outputs=%0d expected=%0d", nout, NROWS*M);
        $finish;
    end
endmodule
