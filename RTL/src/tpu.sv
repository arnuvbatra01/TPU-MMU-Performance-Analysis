`timescale 1ns/1ps
`default_nettype none

// TPU core: sequencer, memories, systolic array, activation and DMA sink.
//
// This replaces tiny-tpu's tpu.sv (RTL/tiny_tpu_ref/tpu.sv), which wired a 2x2
// training datapath to a host that drove every control signal. Here a
// sequencer runs compiled programs from IMEM (see MNIST/compiler.py).
//
//   IMEM  4,096 x 64   instructions, written by the host through the registers
//   WMEM  7,168 x 64   weights: pinned tiles and two staging slots (the "CMEM")
//   AMEM  1,024 x 64   inputs, hidden activations, biases
//   OUT      16 x 64   results, read by the host through the registers
//
// Host interface: a plain register bus (tpu_axi.sv puts AXI4-Lite in front of
// it) and a 64-bit AXI-Stream that carries DDR data pushed by the ARM.
// Register offsets are in tpu_pkg.sv.
module tpu
    import tpu_pkg::*;
(
    input  wire logic                  clk,
    input  wire logic                  rst,

    // Register bus: writes take effect at the clock edge, reads are combinational
    input  wire logic                  reg_we,
    input  wire logic [REG_ADDR_W-1:0] reg_waddr,
    input  wire logic [31:0]           reg_wdata,
    input  wire logic [REG_ADDR_W-1:0] reg_raddr,
    output logic [31:0]                reg_rdata,

    // AXI-Stream from the AXI DMA (one 64-bit word per beat, TLAST ignored)
    input  wire logic [WORD_W-1:0]     s_axis_tdata,
    input  wire logic                  s_axis_tvalid,
    output logic                       s_axis_tready,

    output logic                       running,
    output logic                       done,
    output logic                       error,
    output logic [3:0]                 display_num
);

    // ------------------------------------------------------------ Host registers
    logic [PC_W-1:0] start_pc_q;
    logic [7:0]      throttle_q;
    logic [PC_W-1:0] imem_addr_q;
    logic [31:0]     imem_lo_q;
    logic            start_q, soft_rst_q;

    wire logic [REG_ADDR_W-1:0] waddr = {reg_waddr[REG_ADDR_W-1:2], 2'b00};
    wire logic [REG_ADDR_W-1:0] raddr = {reg_raddr[REG_ADDR_W-1:2], 2'b00};

    wire logic imem_we = reg_we && (waddr == REG_IMEM_HI);

    always_ff @(posedge clk) begin
        if (rst) begin
            start_pc_q  <= '0;
            throttle_q  <= 8'd1;
            imem_addr_q <= '0;
            imem_lo_q   <= '0;
            display_num <= '0;
            start_q     <= 1'b0;
            soft_rst_q  <= 1'b0;
        end else begin
            start_q    <= reg_we && (waddr == REG_CTRL) && reg_wdata[CTRL_START_BIT];
            soft_rst_q <= reg_we && (waddr == REG_CTRL) && reg_wdata[CTRL_SOFT_RESET_BIT];
            if (reg_we) begin
                unique case (waddr)
                    REG_PC:        start_pc_q  <= reg_wdata[PC_W-1:0];
                    REG_THROTTLE:  throttle_q  <= reg_wdata[7:0];
                    REG_IMEM_ADDR: imem_addr_q <= reg_wdata[PC_W-1:0];
                    REG_IMEM_LO:   imem_lo_q   <= reg_wdata;
                    REG_IMEM_HI:   imem_addr_q <= imem_addr_q + 1'b1;
                    REG_DISPLAY:   display_num <= reg_wdata[3:0];
                    default: ;
                endcase
            end
        end
    end

    // SOFT_RESET clears the sequencer and the units, not the memories or the
    // registers above.
    wire logic core_rst = rst || soft_rst_q;

    // ------------------------------------------------------------------ Wires
    logic [PC_W-1:0]         pc;
    logic                    imem_re;
    logic [PC_W-1:0]         imem_raddr;
    logic [WORD_W-1:0]       imem_rdata;

    logic                    dma_push, dma_dst, dma_full;
    logic [WADDR_W-1:0]      dma_addr;
    logic [11:0]             dma_len64;
    logic [TAG_W-1:0]        dma_tag;
    logic [N_TAGS-1:0]       dma_done;
    logic [31:0]             ddr_bytes;
    logic                    dma_wmem_we, dma_amem_we;
    logic [WADDR_W-1:0]      dma_waddr;
    logic [WORD_W-1:0]       dma_wdata;

    logic                    ld_start, ld_ready, ld_busy;
    logic [WADDR_W-1:0]      ld_waddr;
    logic                    wmem_re;
    logic [WADDR_W-1:0]      wmem_raddr;
    logic [WORD_W-1:0]       wmem_rdata;
    logic [ARRAY_N-1:0]      accept_w;
    logic [WORD_W-1:0]       weight_row;

    logic                    mm_start, mm_swap, mm_accum, mm_ready, mm_feeding, mm_idle;
    logic [ROWS_W-1:0]       mm_rows_m1;
    logic [AADDR_W-1:0]      mm_xaddr;
    logic                    mm_amem_re;
    logic [AADDR_W-1:0]      mm_amem_raddr;

    logic                    act_start, act_relu, act_out, act_busy;
    logic [ROWS_W-1:0]       act_rows_m1;
    logic [AADDR_W-1:0]      act_dst, act_bias;
    logic [4:0]              act_shift;
    logic                    act_amem_re;
    logic [AADDR_W-1:0]      act_amem_raddr;
    logic [ROWS_W-1:0]       acc_raddr;
    logic [ARRAY_N-1:0][ACC_W-1:0] acc_rdata;
    logic                    act_wr_en, act_wr_out;
    logic [AADDR_W-1:0]      act_wr_addr;
    logic [WORD_W-1:0]       act_wr_data;

    logic [WORD_W-1:0]       amem_rdata;
    logic [31:0]             cyc_total, cyc_active, cyc_wstall, cyc_dmawait, cyc_wload;

    // --------------------------------------------------------------- Memories
    ram_sdp #(.WIDTH(WORD_W), .DEPTH(IMEM_WORDS)) u_imem (
        .clk   (clk),
        .we    (imem_we),
        .waddr (imem_addr_q),
        .wdata ({reg_wdata, imem_lo_q}),
        .re    (imem_re),
        .raddr (imem_raddr),
        .rdata (imem_rdata)
    );

    ram_sdp #(.WIDTH(WORD_W), .DEPTH(WMEM_WORDS)) u_wmem (
        .clk   (clk),
        .we    (dma_wmem_we),
        .waddr (dma_waddr),
        .wdata (dma_wdata),
        .re    (wmem_re),
        .raddr (wmem_raddr),
        .rdata (wmem_rdata)
    );

    // AMEM write port: ACTIVATE first, the DMA sink waits a cycle if they collide.
    // AMEM read port: ACTIVATE reads its bias only while the array is idle.
    wire logic act_wr_amem = act_wr_en && !act_wr_out;

    ram_sdp #(.WIDTH(WORD_W), .DEPTH(AMEM_WORDS)) u_amem (
        .clk   (clk),
        .we    (act_wr_amem || dma_amem_we),
        .waddr (act_wr_amem ? act_wr_addr : dma_waddr[AADDR_W-1:0]),
        .wdata (act_wr_amem ? act_wr_data : dma_wdata),
        .re    (act_amem_re || mm_amem_re),
        .raddr (act_amem_re ? act_amem_raddr : mm_amem_raddr),
        .rdata (amem_rdata)
    );

    logic [WORD_W-1:0] out_mem [OUT_WORDS];

    always_ff @(posedge clk) begin
        if (act_wr_en && act_wr_out) out_mem[act_wr_addr[OADDR_W-1:0]] <= act_wr_data;
    end

    // ------------------------------------------------------------------ Units
    sequencer u_seq (
        .clk         (clk),
        .rst         (core_rst),
        .start       (start_q),
        .start_pc    (start_pc_q),
        .running     (running),
        .done        (done),
        .error       (error),
        .pc          (pc),
        .imem_re     (imem_re),
        .imem_raddr  (imem_raddr),
        .imem_rdata  (imem_rdata),
        .dma_push    (dma_push),
        .dma_dst     (dma_dst),
        .dma_addr    (dma_addr),
        .dma_len64   (dma_len64),
        .dma_tag     (dma_tag),
        .dma_full    (dma_full),
        .dma_done    (dma_done),
        .ld_start    (ld_start),
        .ld_waddr    (ld_waddr),
        .ld_ready    (ld_ready),
        .ld_busy     (ld_busy),
        .mm_start    (mm_start),
        .mm_swap     (mm_swap),
        .mm_accum    (mm_accum),
        .mm_rows_m1  (mm_rows_m1),
        .mm_xaddr    (mm_xaddr),
        .mm_ready    (mm_ready),
        .mm_feeding  (mm_feeding),
        .mm_idle     (mm_idle),
        .act_start   (act_start),
        .act_relu    (act_relu),
        .act_out     (act_out),
        .act_rows_m1 (act_rows_m1),
        .act_dst     (act_dst),
        .act_bias    (act_bias),
        .act_shift   (act_shift),
        .act_busy    (act_busy),
        .cyc_total   (cyc_total),
        .cyc_active  (cyc_active),
        .cyc_wstall  (cyc_wstall),
        .cyc_dmawait (cyc_dmawait),
        .cyc_wload   (cyc_wload)
    );

    dma_sink u_dma (
        .clk           (clk),
        .rst           (core_rst),
        .push          (dma_push),
        .push_dst      (dma_dst),
        .push_addr     (dma_addr),
        .push_len64    (dma_len64),
        .push_tag      (dma_tag),
        .full          (dma_full),
        .done          (dma_done),
        .throttle      (throttle_q),
        .run_start     (start_q && !running),
        .ddr_bytes     (ddr_bytes),
        .s_axis_tdata  (s_axis_tdata),
        .s_axis_tvalid (s_axis_tvalid),
        .s_axis_tready (s_axis_tready),
        .amem_blocked  (act_wr_amem),
        .wmem_we       (dma_wmem_we),
        .amem_we       (dma_amem_we),
        .mem_waddr     (dma_waddr),
        .mem_wdata     (dma_wdata)
    );

    weight_loader u_loader (
        .clk        (clk),
        .rst        (core_rst),
        .start      (ld_start),
        .waddr      (ld_waddr),
        .ready      (ld_ready),
        .busy       (ld_busy),
        .wmem_re    (wmem_re),
        .wmem_raddr (wmem_raddr),
        .wmem_rdata (wmem_rdata),
        .accept_w   (accept_w),
        .weight_row (weight_row)
    );

    matmul_unit u_matmul (
        .clk        (clk),
        .rst        (core_rst),
        .start      (mm_start),
        .swap       (mm_swap),
        .accum      (mm_accum),
        .rows_m1    (mm_rows_m1),
        .xaddr      (mm_xaddr),
        .ready      (mm_ready),
        .feeding    (mm_feeding),
        .idle       (mm_idle),
        .amem_re    (mm_amem_re),
        .amem_raddr (mm_amem_raddr),
        .amem_rdata (amem_rdata),
        .accept_w   (accept_w),
        .weight_row (weight_row),
        .acc_raddr  (acc_raddr),
        .acc_rdata  (acc_rdata)
    );

    activate u_activate (
        .clk        (clk),
        .rst        (core_rst),
        .start      (act_start),
        .relu       (act_relu),
        .to_out     (act_out),
        .rows_m1    (act_rows_m1),
        .dst        (act_dst),
        .bias_addr  (act_bias),
        .shift      (act_shift),
        .busy       (act_busy),
        .amem_re    (act_amem_re),
        .amem_raddr (act_amem_raddr),
        .amem_rdata (amem_rdata),
        .acc_raddr  (acc_raddr),
        .acc_rdata  (acc_rdata),
        .wr_en      (act_wr_en),
        .wr_out     (act_wr_out),
        .wr_addr    (act_wr_addr),
        .wr_data    (act_wr_data)
    );

    // ---------------------------------------------------------- Register reads
    wire logic [OADDR_W-1:0] out_word = OADDR_W'((raddr - REG_OUT) >> 3);
    wire logic unused_ok = &{1'b0, reg_waddr[1:0], reg_raddr[1:0]};

    always_comb begin
        reg_rdata = '0;
        if (raddr >= REG_OUT) begin
            reg_rdata = raddr[2] ? out_mem[out_word][63:32] : out_mem[out_word][31:0];
        end else begin
            unique case (raddr)
                REG_STATUS: begin
                    reg_rdata[STATUS_RUNNING_BIT]     = running;
                    reg_rdata[STATUS_DONE_BIT]        = done;
                    reg_rdata[STATUS_ERROR_BIT]       = error;
                    reg_rdata[STATUS_PC_LO +: PC_W]   = pc;
                end
                REG_PC:          reg_rdata = 32'(start_pc_q);
                REG_THROTTLE:    reg_rdata = 32'(throttle_q);
                REG_IMEM_ADDR:   reg_rdata = 32'(imem_addr_q);
                REG_IMEM_LO:     reg_rdata = imem_lo_q;
                REG_DISPLAY:     reg_rdata = 32'(display_num);
                REG_CYC_TOTAL:   reg_rdata = cyc_total;
                REG_CYC_ACTIVE:  reg_rdata = cyc_active;
                REG_CYC_WSTALL:  reg_rdata = cyc_wstall;
                REG_CYC_DMAWAIT: reg_rdata = cyc_dmawait;
                REG_CYC_WLOAD:   reg_rdata = cyc_wload;
                REG_DDR_BYTES:   reg_rdata = ddr_bytes;
                REG_ID:          reg_rdata = TPU_ID;
                REG_VERSION:     reg_rdata = TPU_VERSION;
                default:         reg_rdata = '0;
            endcase
        end
    end

endmodule

`default_nettype wire
