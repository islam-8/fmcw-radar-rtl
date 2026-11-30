// -----------------------------------------------------------------------------
// dpram : simple dual-port RAM (1 write port, 1 read port), synchronous read,
//         read-first on address collision.  Infers block RAM.
// -----------------------------------------------------------------------------
`timescale 1ns / 1ps
module dpram #(
    parameter AW = 15,
    parameter DW = 32
) (
    input  wire            clk,
    input  wire            we,
    input  wire [AW-1:0]   waddr,
    input  wire [DW-1:0]   wdata,
    input  wire [AW-1:0]   raddr,
    output reg  [DW-1:0]   rdata
);
    reg [DW-1:0] mem [0:(1<<AW)-1];
    always @(posedge clk) begin
        if (we) mem[waddr] <= wdata;
        rdata <= mem[raddr];
    end
endmodule
