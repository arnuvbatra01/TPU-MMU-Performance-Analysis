`timescale 1ns/1ps

// Testbench for tpu_axi. It does what the ARM firmware does, through the same
// two ports: AXI4-Lite for the registers and a 64-bit AXI-Stream for the data.
//
//   1. write the program (PRELOAD then INFER) into IMEM
//   2. run PRELOAD at PC 0 while pushing the preload stream
//   3. for each batch: run INFER at pc_infer while pushing that batch's stream,
//      then read OUT and the counters
//
// The stream is offered before START, as the firmware should do it, so the
// counters never include time spent waiting for the host.
//
// Normally driven by `python -m MNIST.rtlsim`, which writes the files, passes
// the plusargs and compares the OUT lines with the golden model. Plusargs:
//   +prog=FILE +nprog=N +pc_infer=N        program .mem and its sizes
//   +pre=FILE +pre_words=N                 preload stream, 64-bit words
//   +inf=FILE +inf_words=N +nbatch=N       INFER streams, N words per batch, back to back
//   +out_words=N                           OUT words to read per batch (2 * B)
//   +expect=FILE                           optional: expected OUT words, per batch
//   +throttle=N                            THROTTLE register (default 1)
//   +stall=P                               withhold stream data P % of cycles (default 0)
//   +timeout=N                             cycles allowed per run (default 2,000,000)
//   +vcd=FILE                              optional waveform
// Output lines: "RUN ..." with counters per run, "OUT b w hex" per OUT word,
// then "PASS" or "FAIL ...".
module tb_tpu;
    import tpu_pkg::*;

    localparam int MAX_STREAM = 1 << 20;

    logic clk = 1'b0;
    logic aresetn = 1'b0;
    always #5 clk = ~clk;

    // ------------------------------------------------------------------ DUT
    logic [REG_ADDR_W-1:0] awaddr = '0, araddr = '0;
    logic                  awvalid = 1'b0, wvalid = 1'b0, bready = 1'b0;
    logic                  arvalid = 1'b0, rready = 1'b0;
    logic [31:0]           wdata = '0;
    logic                  awready, wready, bvalid, arready, rvalid;
    logic [31:0]           rdata;
    logic [1:0]            bresp, rresp;
    logic [WORD_W-1:0]     tdata;
    logic                  tvalid, tready;
    logic                  running, done, error;
    logic [3:0]            display_num;

    tpu_axi dut (
        .aclk          (clk),
        .aresetn       (aresetn),
        .s_axi_awaddr  (awaddr),
        .s_axi_awvalid (awvalid),
        .s_axi_awready (awready),
        .s_axi_wdata   (wdata),
        .s_axi_wstrb   (4'hF),
        .s_axi_wvalid  (wvalid),
        .s_axi_wready  (wready),
        .s_axi_bresp   (bresp),
        .s_axi_bvalid  (bvalid),
        .s_axi_bready  (bready),
        .s_axi_araddr  (araddr),
        .s_axi_arvalid (arvalid),
        .s_axi_arready (arready),
        .s_axi_rdata   (rdata),
        .s_axi_rresp   (rresp),
        .s_axi_rvalid  (rvalid),
        .s_axi_rready  (rready),
        .s_axis_tdata  (tdata),
        .s_axis_tvalid (tvalid),
        .s_axis_tready (tready),
        .running       (running),
        .done          (done),
        .error         (error),
        .display_num   (display_num)
    );
    // ----------------------------------------------------------- AXI4-Lite
    task automatic axi_write(input logic [REG_ADDR_W-1:0] addr, input logic [31:0] data);
        @(posedge clk);
        #1 awaddr = addr; awvalid = 1'b1; wdata = data; wvalid = 1'b1;
        do @(posedge clk); while (!(awready && wready));
        #1 awvalid = 1'b0; wvalid = 1'b0; bready = 1'b1;
        do @(posedge clk); while (!bvalid);
        #1 bready = 1'b0;
    endtask

    task automatic axi_read(input logic [REG_ADDR_W-1:0] addr, output logic [31:0] data);
        @(posedge clk);
        #1 araddr = addr; arvalid = 1'b1;
        do @(posedge clk); while (!arready);
        #1 arvalid = 1'b0; rready = 1'b1;
        do @(posedge clk); while (!rvalid);
        data = rdata;
        #1 rready = 1'b0;
    endtask

    // -------------------------------------------------------------- Stream
    // The words of the current run are stream[s_ptr .. s_end-1].
    logic [WORD_W-1:0] pre_mem [MAX_STREAM];
    logic [WORD_W-1:0] inf_mem [MAX_STREAM];
    logic              s_inf = 1'b0;
    int                s_ptr = 0, s_end = 0;
    int                stall_pct = 0;
    logic              s_gate = 1'b1;
    logic              s_load = 1'b0, next_inf = 1'b0;   // set up the next run's stream
    int                next_ptr = 0, next_end = 0;

    assign tvalid = (s_ptr < s_end) && s_gate;
    assign tdata  = s_inf ? inf_mem[s_ptr] : pre_mem[s_ptr];

    always @(posedge clk) begin
        if (s_load) begin
            s_inf <= next_inf; s_ptr <= next_ptr; s_end <= next_end;
        end else if (tvalid && tready) begin
            s_ptr <= s_ptr + 1;
        end
        s_gate <= (stall_pct == 0) || (($urandom % 100) >= stall_pct);
    end

    // Offer words first .. last-1 of the INFER (inf = 1) or PRELOAD data.
    task automatic load_stream(input logic inf, input int first, input int last);
        @(posedge clk);
        #1 next_inf = inf; next_ptr = first; next_end = last; s_load = 1'b1;
        @(posedge clk);
        #1 s_load = 1'b0;
    endtask

    // ------------------------------------------------------------ Test flow
    string             prog_file, pre_file, inf_file, expect_file, vcd_file;
    int                nprog, pc_infer, pre_words, inf_words, nbatch, out_words;
    int                throttle = 1, timeout = 2_000_000;
    logic [WORD_W-1:0] prog_mem   [IMEM_WORDS];
    logic [WORD_W-1:0] expect_mem [MAX_STREAM];
    bit                have_expect;
    int                errors = 0;

    // Start at `pc`, wait for DONE, print the counters.
    task automatic run_program(input string name, input int pc);
        logic [31:0] status, c_total, c_active, c_wstall, c_dmawait, c_wload, c_bytes;
        int          waited;
        axi_write(REG_PC, 32'(pc));
        axi_write(REG_CTRL, 32'(1 << CTRL_START_BIT));
        waited = 0;
        do begin
            axi_read(REG_STATUS, status);
            waited += 4;
            if (waited > timeout) begin
                $display("FAIL %s timed out at pc %0d (stream word %0d of %0d)",
                         name, status[STATUS_PC_LO +: PC_W], s_ptr, s_end);
                $finish;
            end
        end while (!status[STATUS_DONE_BIT]);
        if (status[STATUS_ERROR_BIT]) begin
            $display("FAIL %s stopped on a bad opcode at pc %0d", name, status[STATUS_PC_LO +: PC_W]);
            $finish;
        end
        if (s_ptr != s_end) begin
            $display("FAIL %s left %0d stream words unread", name, s_end - s_ptr);
            errors++;
        end
        axi_read(REG_CYC_TOTAL, c_total);
        axi_read(REG_CYC_ACTIVE, c_active);
        axi_read(REG_CYC_WSTALL, c_wstall);
        axi_read(REG_CYC_DMAWAIT, c_dmawait);
        axi_read(REG_CYC_WLOAD, c_wload);
        axi_read(REG_DDR_BYTES, c_bytes);
        $display("RUN %s cycles_total=%0d cycles_active=%0d cycles_wstall=%0d cycles_dmawait=%0d cycles_wload=%0d ddr_bytes=%0d",
                 name, c_total, c_active, c_wstall, c_dmawait, c_wload, c_bytes);
    endtask

    initial begin
        logic [31:0] v, lo, hi;
        if (!$value$plusargs("prog=%s", prog_file))        $fatal(1, "+prog=FILE is required");
        if (!$value$plusargs("nprog=%d", nprog))           $fatal(1, "+nprog=N is required");
        if (!$value$plusargs("pc_infer=%d", pc_infer))     $fatal(1, "+pc_infer=N is required");
        if (!$value$plusargs("pre=%s", pre_file))          $fatal(1, "+pre=FILE is required");
        if (!$value$plusargs("pre_words=%d", pre_words))   $fatal(1, "+pre_words=N is required");
        if (!$value$plusargs("inf=%s", inf_file))          $fatal(1, "+inf=FILE is required");
        if (!$value$plusargs("inf_words=%d", inf_words))   $fatal(1, "+inf_words=N is required");
        if (!$value$plusargs("nbatch=%d", nbatch))         $fatal(1, "+nbatch=N is required");
        if (!$value$plusargs("out_words=%d", out_words))   $fatal(1, "+out_words=N is required");
        have_expect = $value$plusargs("expect=%s", expect_file) != 0;
        void'($value$plusargs("throttle=%d", throttle));
        void'($value$plusargs("stall=%d", stall_pct));
        void'($value$plusargs("timeout=%d", timeout));
        if ($value$plusargs("vcd=%s", vcd_file)) begin
            $dumpfile(vcd_file);
            $dumpvars(0, tb_tpu);
        end

        $readmemh(prog_file, prog_mem, 0, nprog - 1);
        if (pre_words > 0)          $readmemh(pre_file, pre_mem, 0, pre_words - 1);
        if (inf_words * nbatch > 0) $readmemh(inf_file, inf_mem, 0, inf_words * nbatch - 1);
        if (have_expect) $readmemh(expect_file, expect_mem, 0, out_words * nbatch - 1);

        repeat (5) @(posedge clk);
        #1 aresetn = 1'b1;
        repeat (2) @(posedge clk);

        axi_read(REG_ID, v);
        if (v !== TPU_ID) begin
            $display("FAIL ID register reads %08x, expected %08x", v, TPU_ID);
            errors++;
        end
        axi_read(REG_VERSION, v);
        if (v !== TPU_VERSION) begin
            $display("FAIL VERSION register reads %08x, expected %08x", v, TPU_VERSION);
            errors++;
        end

        // Load the program.
        axi_write(REG_IMEM_ADDR, 32'd0);
        for (int i = 0; i < nprog; i++) begin
            axi_write(REG_IMEM_LO, prog_mem[i][31:0]);
            axi_write(REG_IMEM_HI, prog_mem[i][63:32]);
        end
        axi_write(REG_THROTTLE, 32'(throttle));

        // PRELOAD
        load_stream(1'b0, 0, pre_words);
        run_program("PRELOAD", 0);

        // INFER, once per batch
        for (int b = 0; b < nbatch; b++) begin
            load_stream(1'b1, b * inf_words, (b + 1) * inf_words);
            run_program($sformatf("INFER%0d", b), pc_infer);
            for (int w = 0; w < out_words; w++) begin
                axi_read(REG_OUT + REG_ADDR_W'(8 * w), lo);
                axi_read(REG_OUT + REG_ADDR_W'(8 * w + 4), hi);
                $display("OUT %0d %0d %08x%08x", b, w, hi, lo);
                if (have_expect && {hi, lo} !== expect_mem[b * out_words + w]) begin
                    $display("FAIL batch %0d OUT[%0d] = %08x%08x, expected %016x",
                             b, w, hi, lo, expect_mem[b * out_words + w]);
                    errors++;
                end
            end
        end

        // The display register is what the firmware writes the digit to.
        axi_write(REG_DISPLAY, 32'd7);
        @(posedge clk);
        if (display_num !== 4'd7) begin
            $display("FAIL display_num = %0d after writing 7", display_num);
            errors++;
        end

        if (errors == 0) $display("PASS");
        else             $display("FAIL %0d errors", errors);
        $finish;
    end

endmodule
