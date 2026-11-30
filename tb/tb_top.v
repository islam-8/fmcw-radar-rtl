// -----------------------------------------------------------------------------
// tb_top : frame-level testbench for fmcw_rdp_top
//
//   +ADC_I=<hex> +ADC_Q=<hex>   NFRAMES*N_D*N samples (ADC_W-bit two's complement), frame/chirp/sample order
//   +PREFIX=<path prefix>       outputs: <prefix>_det.txt   "frame d r power thr"
//                                        <prefix>_rd<f>.txt  decimal power map (d-major) after frame f
//                                        <prefix>_ct<f>.txt  corner-turn bank hex words after frame f
//   +MODE= +ALPHA_FULL= +ALPHA_EDGE= +MINPWR= +CLUTTER=      static configuration
//   ADC_DIV       clocks per ADC sample          CHIRP_CYC  clocks per chirp (PRI)
// -----------------------------------------------------------------------------
`timescale 1ns / 1ps
module tb_top;
    parameter N_LOG2    = 9;
    parameter ND_LOG2   = 6;
    parameter ADC_W     = 12;
    parameter FRAC_W    = 2;
    parameter TW_W      = 16;
    parameter WIN_FRAC  = 15;
    parameter MEM_W     = 16;
    parameter RNG_SHIFT = 6;
    parameter PW        = 32;
    parameter PSHIFT    = 0;
    parameter CFAR_G    = 2;
    parameter CFAR_T    = 8;
    parameter AW        = 24;
    parameter AF        = 16;
    parameter NFRAMES   = 2;
    parameter ADC_DIV   = 1;
    parameter CHIRP_CYC = 1300;
    parameter DUMP_CT   = 1;

    localparam N       = 1 << N_LOG2;
    localparam ND      = 1 << ND_LOG2;
    localparam NRB     = N / 2;
    localparam THR_W   = PW + 5 + AW - AF;
    localparam CT_AW   = N_LOG2 + ND_LOG2;

    reg clk = 1'b0;
    always #5 clk = ~clk;

    reg                      rst_n = 1'b0;
    reg                      s_valid = 1'b0, s_sof = 1'b0;
    reg signed [ADC_W-1:0]   s_i = 0, s_q = 0;
    reg                      cfg_clutter_en = 1'b1;
    reg [1:0]                cfg_cfar_mode  = 2'd0;
    reg [AW-1:0]             cfg_alpha_full = 0, cfg_alpha_edge = 0;
    reg [PW-1:0]             cfg_min_pwr    = 0;

    wire                     det_valid, frame_done;
    wire [N_LOG2-2:0]        det_r;
    wire [ND_LOG2-1:0]       det_d;
    wire [PW-1:0]            det_pwr;
    wire [THR_W-1:0]         det_thr;
    wire [5:0]               status;

    fmcw_rdp_top #(
        .N_LOG2(N_LOG2), .ND_LOG2(ND_LOG2), .ADC_W(ADC_W), .FRAC_W(FRAC_W), .TW_W(TW_W),
        .WIN_FRAC(WIN_FRAC), .MEM_W(MEM_W), .RNG_SHIFT(RNG_SHIFT), .PW(PW), .PSHIFT(PSHIFT),
        .CFAR_G(CFAR_G), .CFAR_T(CFAR_T), .AW(AW), .AF(AF)
    ) dut (
        .clk(clk), .rst_n(rst_n),
        .cfg_clutter_en(cfg_clutter_en), .cfg_cfar_mode(cfg_cfar_mode),
        .cfg_alpha_full(cfg_alpha_full), .cfg_alpha_edge(cfg_alpha_edge), .cfg_min_pwr(cfg_min_pwr),
        .s_valid(s_valid), .s_sof(s_sof), .s_i(s_i), .s_q(s_q),
        .det_valid(det_valid), .det_r(det_r), .det_d(det_d), .det_pwr(det_pwr), .det_thr(det_thr),
        .frame_done(frame_done), .status(status)
    );

    // ---------------- stimulus memories ------------------------------------------------------
    reg [ADC_W-1:0] mem_i [0:NFRAMES*ND*N-1];
    reg [ADC_W-1:0] mem_q [0:NFRAMES*ND*N-1];
    reg [4095:0]    f_adc_i, f_adc_q, prefix, fname;   // 512-character paths
    integer         tmp, fdet, fd;

    // ---------------- bookkeeping ------------------------------------------------------------------
    integer cyc;
    integer t_last_adc [0:NFRAMES-1];
    integer t_ready    [0:NFRAMES-1];
    integer t_dopdone  [0:NFRAMES-1];
    integer t_fdone    [0:NFRAMES-1];
    integer n_ready, n_dop, n_fd, n_det;
    integer i, k;
    reg [31:0] word;

    always @(posedge clk) cyc <= cyc + 1;

    always @(posedge clk) begin
        if (dut.frame_ready) begin t_ready[n_ready]   <= cyc; n_ready <= n_ready + 1; end
        if (dut.dop_done)    begin t_dopdone[n_dop]   <= cyc; n_dop   <= n_dop + 1;   end
    end

    always @(posedge clk) begin
        if (det_valid) begin
            n_det <= n_det + 1;
            $fdisplay(fdet, "%0d %0d %0d %0d %0d", n_fd, det_d, det_r, det_pwr, det_thr);
        end
        if (frame_done) begin
            t_fdone[n_fd] <= cyc;
            // power map (d-major, then range)
            $swrite(fname, "%0s_rd%0d.txt", prefix, n_fd);
            fd = $fopen(fname, "w");
            for (i = 0; i < ND*NRB; i = i + 1) $fdisplay(fd, "%0d", dut.u_rd_ram.mem[i]);
            $fclose(fd);
            if (DUMP_CT != 0) begin
                $swrite(fname, "%0s_ct%0d.txt", prefix, n_fd);
                fd = $fopen(fname, "w");
                for (i = 0; i < NRB*ND; i = i + 1)
                    $fdisplay(fd, "%h", dut.u_ct_ram.mem[(n_fd % 2) * NRB * ND + i]);
                $fclose(fd);
            end
            n_fd <= n_fd + 1;
        end
    end

    // ---------------- driver ------------------------------------------------------------------------------
    integer f, m, n, c, base;
    initial begin
        cyc = 0; n_ready = 0; n_dop = 0; n_fd = 0; n_det = 0;
        if (!$value$plusargs("ADC_I=%s", f_adc_i))   begin $display("TB_ERROR missing +ADC_I"); $finish; end
        if (!$value$plusargs("ADC_Q=%s", f_adc_q))   begin $display("TB_ERROR missing +ADC_Q"); $finish; end
        if (!$value$plusargs("PREFIX=%s", prefix))   begin $display("TB_ERROR missing +PREFIX"); $finish; end
        if ($value$plusargs("MODE=%d", tmp))         cfg_cfar_mode  = tmp;
        if ($value$plusargs("ALPHA_FULL=%d", tmp))   cfg_alpha_full = tmp;
        if ($value$plusargs("ALPHA_EDGE=%d", tmp))   cfg_alpha_edge = tmp;
        if ($value$plusargs("MINPWR=%d", tmp))       cfg_min_pwr    = tmp;
        if ($value$plusargs("CLUTTER=%d", tmp))      cfg_clutter_en = tmp;
        $readmemh(f_adc_i, mem_i);
        $readmemh(f_adc_q, mem_q);
        $swrite(fname, "%0s_det.txt", prefix);
        fdet = $fopen(fname, "w");

        repeat (8) @(posedge clk);
        #1 rst_n = 1'b1;
        repeat (4) @(posedge clk);
        #1;
        for (f = 0; f < NFRAMES; f = f + 1) begin
            for (m = 0; m < ND; m = m + 1) begin
                base = (f*ND + m) * N;
                for (n = 0; n < N; n = n + 1) begin
                    s_valid = 1'b1;
                    s_sof   = (m == 0) && (n == 0);
                    s_i     = mem_i[base + n];
                    s_q     = mem_q[base + n];
                    @(posedge clk); #1;
                    s_sof = 1'b0;
                    for (c = 1; c < ADC_DIV; c = c + 1) begin
                        s_valid = 1'b0;
                        @(posedge clk); #1;
                    end
                end
                s_valid = 1'b0;
                t_last_adc[f] = cyc;
                for (c = N*ADC_DIV; c < CHIRP_CYC; c = c + 1) begin @(posedge clk); #1; end
            end
        end
        // wait for the last frame to finish
        while (n_fd < NFRAMES) begin @(posedge clk); #1; end
        repeat (50) @(posedge clk);
        $fclose(fdet);
        for (f = 0; f < NFRAMES; f = f + 1)
            $display("TB_FRAME f=%0d last_adc=%0d frame_ready=%0d dop_done=%0d frame_done=%0d",
                     f, t_last_adc[f], t_ready[f], t_dopdone[f], t_fdone[f]);
        $display("TB_DONE frames=%0d detections=%0d status=%0d cycles=%0d", n_fd, n_det, status, cyc);
        $finish;
    end

    initial begin
        #(NFRAMES * (ND * CHIRP_CYC + 400000) * 10 + 100000);
        $display("TB_TIMEOUT cycles=%0d n_ready=%0d n_dop=%0d n_fd=%0d", cyc, n_ready, n_dop, n_fd);
        $finish;
    end
endmodule
