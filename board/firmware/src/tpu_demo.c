/*
 * TPU on the Blackboard: a self-test, the CMEM sweep, then the board side of
 * the draw app. The weights, the programs and 1,000 test images are compiled
 * into this ELF; the headers come from `python -m MNIST.build_all`.
 *
 * Stages [1]-[5] print PASS or FAIL on the UART (115200 8N1) and stop at the
 * first failure with an E on the display, so a bad run says where it broke.
 * They take well under a second.
 *
 *   [1] AXI4-Lite  ID and VERSION read back; DISPLAY = 8 lights every segment
 *   [2] IMEM       the demo program (P = 800 pinned tiles, B = 1) is written
 *                  and IMEM_ADDR reads back its length
 *   [3] PRELOAD    the 51,520-byte weight blob goes through the AXI DMA; the
 *                  program halts and DDR_BYTES says every byte was taken
 *   [4] INFER      test image 0 goes through; its 16 logits must equal
 *                  golden_logits[0]; the predicted digit goes on the display
 *   [5] all 1,000 test images: bit-exact count, accuracy, cycles
 *   [6] sweep      every config in program.h (pinned capacity P, prefetch, B)
 *                  at every THROTTLE, on all 1,000 images: one CSV line each
 *                  for `python -m MNIST.harness capture`, then DONE (seconds)
 *   [7] serve      reload the demo config, then wait for image frames from
 *                  the laptop (draw/protocol.py), run INFER on each with the
 *                  weights pinned, reply with the logits, show the digit
 */
#include <stdint.h>
#include <string.h>

#include "xaxidma.h"
#include "xil_cache.h"
#include "xil_io.h"
#include "xil_printf.h"
#include "xparameters.h"
#include "xtime_l.h"
#include "xuartps_hw.h"

#include "inputs.h"
#include "program.h"
#include "tpu_regs.h"
#include "weights.h"

/* board/vivado/build.tcl puts the TPU's AXI4-Lite port here. */
#ifndef TPU_BASEADDR
#define TPU_BASEADDR 0x43C00000u
#endif

/* Classic Vitis looks drivers up by device ID, the unified (SDT) flow by address. */
#ifdef XPAR_AXIDMA_0_DEVICE_ID
#define DMA_LOOKUP XPAR_AXIDMA_0_DEVICE_ID
#else
#define DMA_LOOKUP XPAR_AXI_DMA_0_BASEADDR
#endif

/* The frames share the UART with the prints (ps7_uart_1, the BSP's stdout):
 * the laptop resyncs on the header, so the prints cannot break the link. */
#define UART_BASE      STDOUT_BASEADDRESS

#define N_IN           784
#define IMAGE_WORDS    (N_IN / 8)    /* 98 64-bit words per image */
#define N_CLASSES      10
#define RUN_TIMEOUT_US 200000u       /* one run takes well under 1 ms */
#define BYTE_TIMEOUT_US 250000u      /* a frame arrives in ~70 ms; a gap this long cuts it short */

/* Serial protocol (draw/protocol.py, MNIST/config.py). */
#define HDR0 0xA5
#define HDR1 0x5A
#define RESULT_PAYLOAD (1 + TPU_N_LOGITS + 4)   /* digit, 16 int8 logits, u32 cycles */

/* Error codes: run() returns these, and [6] sends them (config.BOARD_ERRORS). */
enum { OK = 0, ERR_CHECKSUM = 1, ERR_FRAME = 2, ERR_TIMEOUT = 3, ERR_ACCEL = 4 };

static XAxiDma dma;
static uint8_t stream_buf[TPU_MAX_STREAM_BYTES] __attribute__((aligned(64)));
static uint8_t x_buf[TPU_INPUT_BATCH_BYTES] __attribute__((aligned(64)));
static const char *why;              /* reason for run()'s last nonzero return */

static inline void wr(uint32_t off, uint32_t v) { Xil_Out32(TPU_BASEADDR + off, v); }
static inline uint32_t rd(uint32_t off) { return Xil_In32(TPU_BASEADDR + off); }

static uint32_t now_us(void)
{
    XTime t;
    XTime_GetTime(&t);
    return (uint32_t)(t / (COUNTS_PER_SECOND / 1000000u));
}

static void print_status(void)
{
    uint32_t st = rd(TPU_REG_STATUS);
    xil_printf("    STATUS=0x%08x (running %d, done %d, error %d, pc %d)  DDR_BYTES=%d\r\n",
               st, !!(st & TPU_STATUS_RUNNING), !!(st & TPU_STATUS_DONE),
               !!(st & TPU_STATUS_ERROR), TPU_STATUS_PC(st), rd(TPU_REG_DDR_BYTES));
}

static void fail(const char *stage, const char *reason)
{
    xil_printf("FAIL\r\n\r\n[%s] FAIL: %s\r\n", stage, reason);
    print_status();
    wr(TPU_REG_DISPLAY, 0xE);
    for (;;) {
    }
}

static void print_counters(void)
{
    xil_printf("    cycles total %d  active %d  wstall %d  dmawait %d  wload %d  ddr_bytes %d\r\n",
               rd(TPU_REG_CYC_TOTAL), rd(TPU_REG_CYC_ACTIVE), rd(TPU_REG_CYC_WSTALL),
               rd(TPU_REG_CYC_DMAWAIT), rd(TPU_REG_CYC_WLOAD), rd(TPU_REG_DDR_BYTES));
}

static void print_logits(const char *who, const int8_t *l)
{
    xil_printf("    logits %-6s", who);
    for (int c = 0; c < N_CLASSES; c++)
        xil_printf(" %4d", l[c]);
    xil_printf("\r\n");
}

/* argmax over classes 0-9; ties go to the lowest index, as golden.predict does. */
static int argmax(const int8_t *l)
{
    int best = 0;
    for (int c = 1; c < N_CLASSES; c++)
        if (l[c] > l[best])
            best = c;
    return best;
}

/* Fill x_buf with images first .. first+B-1 in the layout the program reads:
 * word k*B + b holds pixels 8k..8k+7 of image first+b, zero padded to a
 * multiple of 64 bytes. inputs.h stores the images in the B = 8 layout, so
 * gather from there (for B = 8 this is a plain copy of one batch). */
static void pack_x(uint32_t first, uint32_t B)
{
    memset(x_buf, 0, sizeof x_buf);
    for (uint32_t b = 0; b < B; b++) {
        uint32_t i = first + b;
        const uint8_t *src = X_BATCHES[i / TPU_INPUT_B];
        uint32_t sb = i % TPU_INPUT_B;
        for (uint32_t k = 0; k < IMAGE_WORDS; k++)
            memcpy(&x_buf[(k * B + b) * 8], &src[(k * TPU_INPUT_B + sb) * 8], 8);
    }
}

#define FAILED(code, reason) do { why = (reason); return (code); } while (0)

/* One program run, as RTL/README.md describes it: copy the program's
 * transfers back to back into one buffer, start ONE DMA transfer, then START
 * at pc and wait for DONE and for the DMA to drain. Returns OK, or
 * ERR_TIMEOUT / ERR_ACCEL with the reason in `why`. */
static int run(const tpu_xfer_t *xf, uint32_t n, uint32_t pc)
{
    uint32_t len = 0;
    for (uint32_t i = 0; i < n; i++) {
        const uint8_t *src = (xf[i].base == TPU_XFER_BASE_W) ? W_BLOB : x_buf;
        memcpy(&stream_buf[len], &src[xf[i].off], xf[i].bytes);
        len += xf[i].bytes;
    }
    Xil_DCacheFlushRange((UINTPTR)stream_buf, len);

    if (XAxiDma_SimpleTransfer(&dma, (UINTPTR)stream_buf, len, XAXIDMA_DMA_TO_DEVICE) != XST_SUCCESS)
        FAILED(ERR_ACCEL, "XAxiDma_SimpleTransfer refused the transfer (DMA still busy?)");
    wr(TPU_REG_PC, pc);
    wr(TPU_REG_CTRL, TPU_CTRL_START);

    uint32_t t0 = now_us();
    while (!(rd(TPU_REG_STATUS) & TPU_STATUS_DONE))
        if (now_us() - t0 > RUN_TIMEOUT_US)
            FAILED(ERR_TIMEOUT, "timed out waiting for STATUS.DONE (stuck in WAIT = stream data not arriving)");
    if (rd(TPU_REG_STATUS) & TPU_STATUS_ERROR)
        FAILED(ERR_ACCEL, "STATUS.ERROR: the sequencer stopped on an unknown opcode");

    t0 = now_us();
    while (XAxiDma_Busy(&dma, XAXIDMA_DMA_TO_DEVICE))
        if (now_us() - t0 > RUN_TIMEOUT_US)
            FAILED(ERR_TIMEOUT, "the program halted but the DMA still holds data the TPU never took");

    /* START clears DDR_BYTES, so this also catches reading a stale DONE. */
    if (rd(TPU_REG_DDR_BYTES) != len)
        FAILED(ERR_ACCEL, "DDR_BYTES differs from the number of bytes sent");
    return OK;
}

/* Write cfg's program (PRELOAD then INFER) into IMEM. */
static int load_program(const tpu_config_t *cfg)
{
    wr(TPU_REG_IMEM_ADDR, 0);
    for (uint32_t k = 0; k < cfg->len; k++) {
        wr(TPU_REG_IMEM_LO, (uint32_t)cfg->prog[k]);
        wr(TPU_REG_IMEM_HI, (uint32_t)(cfg->prog[k] >> 32));
    }
    if (rd(TPU_REG_IMEM_ADDR) != cfg->len)
        FAILED(ERR_ACCEL, "IMEM_ADDR did not end at the program length");
    return OK;
}

/* PRELOAD: cfg's P pinned tiles into WMEM, the biases into AMEM. */
static int preload(const tpu_config_t *cfg)
{
    int e = run(cfg->preload_xfers, cfg->n_preload_xfers, 0);
    if (e)
        return e;
    if (rd(TPU_REG_DDR_BYTES) != cfg->ddr_bytes_preload)
        FAILED(ERR_ACCEL, "PRELOAD's DDR_BYTES differs from the compiler's prediction");
    return OK;
}

/* INFER on what is in x_buf; logits[b] gets batch slot b. */
static int infer_x_buf(const tpu_config_t *cfg, int8_t logits[][TPU_N_LOGITS])
{
    int e = run(cfg->infer_xfers, cfg->n_infer_xfers, cfg->pc_infer);
    if (e)
        return e;
    for (uint32_t w = 0; w < 2 * cfg->B; w++) {
        uint32_t lo = rd(TPU_REG_OUT_LO(w)), hi = rd(TPU_REG_OUT_HI(w));
        uint32_t n = w / cfg->B, b = w % cfg->B;   /* word n*B + b = logits[b][8n .. 8n+7] */
        for (uint32_t c = 0; c < 4; c++) {
            logits[b][8 * n + c]     = (int8_t)(lo >> (8 * c));
            logits[b][8 * n + 4 + c] = (int8_t)(hi >> (8 * c));
        }
    }
    return OK;
}

/* INFER on test images first .. first+B-1 from inputs.h. */
static int infer(const tpu_config_t *cfg, uint32_t first, int8_t logits[][TPU_N_LOGITS])
{
    pack_x(first, cfg->B);
    return infer_x_buf(cfg, logits);
}

/* After a failed run: SOFT_RESET clears the sequencer and the units but keeps
 * IMEM, WMEM and AMEM, so the pinned weights survive; the DMA is reset too. */
static void recover(void)
{
    wr(TPU_REG_CTRL, TPU_CTRL_SOFT_RESET);
    XAxiDma_Reset(&dma);
    for (uint32_t t0 = now_us(); !XAxiDma_ResetIsDone(&dma) && now_us() - t0 < RUN_TIMEOUT_US;) {
    }
    XAxiDma_IntrDisable(&dma, XAXIDMA_IRQ_ALL_MASK, XAXIDMA_DMA_TO_DEVICE);
}

/* ---- [6] the CMEM sweep (MNIST/harness.py capture) ------------------------ */

/* The harness's columns (config.CSV_COLUMNS); it skips this header line. */
#define CSV_HEADER "CSV,cfg_id,P,prefetch,B,throttle,n_images,correct,bitexact_fail," \
                   "cycles_total,cycles_active,cycles_wstall,cycles_dmawait,cycles_wload,ddr_bytes"

/* All test images through cfg (already loaded and PRELOADed) at one throttle,
 * B at a time; prints one CSV line with the counters summed over the INFER
 * runs (PRELOAD is not included, as harness.predicted_ddr_bytes assumes). */
static int sweep_row(const tpu_config_t *cfg, uint32_t throttle)
{
    static const uint32_t regs[6] = {TPU_REG_CYC_TOTAL, TPU_REG_CYC_ACTIVE, TPU_REG_CYC_WSTALL,
                                     TPU_REG_CYC_DMAWAIT, TPU_REG_CYC_WLOAD, TPU_REG_DDR_BYTES};
    uint32_t sum[6] = {0}, n = 0, correct = 0, bad = 0;
    int8_t logits[TPU_INPUT_B][TPU_N_LOGITS];

    wr(TPU_REG_THROTTLE, throttle);
    for (uint32_t i = 0; i + cfg->B <= TPU_N_INPUT_IMAGES; i += cfg->B) {
        int e = infer(cfg, i, logits);
        if (e)
            return e;
        for (int k = 0; k < 6; k++)
            sum[k] += rd(regs[k]);
        for (uint32_t b = 0; b < cfg->B; b++) {
            uint32_t img = i + b;
            bad += memcmp(logits[b], golden_logits[img], TPU_N_LOGITS) != 0;
            correct += (uint32_t)argmax(logits[b]) == labels[img];
        }
        n += cfg->B;
    }
    xil_printf("CSV,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\r\n", cfg->id, cfg->P,
               cfg->prefetch, cfg->B, throttle, n, correct, bad,
               sum[0], sum[1], sum[2], sum[3], sum[4], sum[5]);
    return OK;
}

/* Every config x every throttle. Config outer: the program and PRELOAD stay
 * in place while only the THROTTLE register changes, as the experiment
 * intends. A failed row is reported (not as CSV), the TPU is recovered and
 * the config is reloaded, and the sweep goes on; DONE always ends it. */
static void sweep(void)
{
    uint32_t rows = 0, failed = 0, t0 = now_us();

    xil_printf("[6] sweep: %d configs x %d throttles, %d images each\r\n",
               TPU_N_CONFIGS, TPU_N_THROTTLES, TPU_N_INPUT_IMAGES);
    xil_printf(CSV_HEADER "\r\n");
    for (uint32_t c = 0; c < TPU_N_CONFIGS; c++) {
        const tpu_config_t *cfg = &TPU_CONFIGS[c];
        int loaded = 0;
        for (uint32_t t = 0; t < TPU_N_THROTTLES; t++) {
            int e = OK;
            if (cfg->B > TPU_INPUT_B) {
                why = "B is larger than the x_buf batch in inputs.h";
                e = ERR_ACCEL;
            } else if (!loaded) {
                wr(TPU_REG_THROTTLE, 1);
                e = load_program(cfg);
                if (e == OK)
                    e = preload(cfg);
                loaded = e == OK;
            }
            if (e == OK)
                e = sweep_row(cfg, TPU_THROTTLES[t]);
            if (e == OK) {
                rows++;
                continue;
            }
            xil_printf("    FAIL %s throttle %d: %s\r\n", cfg->id, TPU_THROTTLES[t], why);
            print_status();
            recover();
            loaded = 0;          /* reload and PRELOAD again before the next row */
            failed++;
        }
    }
    wr(TPU_REG_THROTTLE, 1);
    xil_printf("    sweep: %d rows, %d failed, %d ms\r\n", rows, failed, (now_us() - t0) / 1000u);
    xil_printf("DONE\r\n");
}

/* ---- [7] the board side of draw/protocol.py ------------------------------ */

static void uart_put(uint8_t b) { XUartPs_SendByte(UART_BASE, b); }

/* Next byte from the UART; waits at most timeout_us, or forever if 0. */
static int uart_get(uint8_t *b, uint32_t timeout_us)
{
    uint32_t t0 = now_us();
    while (!XUartPs_IsReceiveData(UART_BASE))
        if (timeout_us && now_us() - t0 > timeout_us)
            return 0;
    *b = (uint8_t)XUartPs_ReadReg(UART_BASE, XUARTPS_FIFO_OFFSET);
    return 1;
}

/* Wait for the next frame A5 5A 'I' <784 bytes x_int> <sum mod 256>, skipping
 * anything before its header. Returns OK with img filled, ERR_FRAME if the
 * frame stops for BYTE_TIMEOUT_US, or ERR_CHECKSUM. x_int is 0..127, so a
 * header cannot appear inside a payload. */
static int recv_image(uint8_t img[N_IN])
{
    uint8_t b, prev = 0;
    for (;;) {
        uart_get(&b, 0);
        if (prev == HDR0 && b == HDR1) {
            if (!uart_get(&b, BYTE_TIMEOUT_US))
                return ERR_FRAME;
            if (b == 'I')
                break;
        }
        prev = b;
    }
    uint8_t sum = 0;
    for (uint32_t i = 0; i < N_IN; i++) {
        if (!uart_get(&img[i], BYTE_TIMEOUT_US))
            return ERR_FRAME;
        sum += img[i];
    }
    if (!uart_get(&b, BYTE_TIMEOUT_US))
        return ERR_FRAME;
    return b == sum ? OK : ERR_CHECKSUM;
}

/* A5 5A 'R' <digit> <16 int8 logits> <cycles u32 LE> <sum of those 21 mod 256> */
static void send_result(int digit, const int8_t *logits, uint32_t cycles)
{
    uint8_t p[RESULT_PAYLOAD], sum = 0;
    p[0] = (uint8_t)digit;
    memcpy(&p[1], logits, TPU_N_LOGITS);
    for (int i = 0; i < 4; i++)
        p[1 + TPU_N_LOGITS + i] = (uint8_t)(cycles >> (8 * i));
    uart_put(HDR0);
    uart_put(HDR1);
    uart_put('R');
    for (int i = 0; i < RESULT_PAYLOAD; i++) {
        uart_put(p[i]);
        sum += p[i];
    }
    uart_put(sum);
}

/* A5 5A 'E' <code> */
static void send_error(int code)
{
    uart_put(HDR0);
    uart_put(HDR1);
    uart_put('E');
    uart_put((uint8_t)code);
}

static void serve(const tpu_config_t *cfg)
{
    static uint8_t img[N_IN];
    int8_t logits[TPU_INPUT_B][TPU_N_LOGITS];

    xil_printf("[7] serving the draw app on this UART: waiting for image frames\r\n");
    xil_printf("    close this terminal, then: python -m draw.draw_app --board\r\n");
    for (uint32_t n = 1;; n++) {
        int e = recv_image(img);
        if (e == OK) {
            memset(x_buf, 0, sizeof x_buf);
            memcpy(x_buf, img, N_IN);   /* B = 1: word k = pixels 8k .. 8k+7 */
            e = infer_x_buf(cfg, logits);
        }
        /* Print before replying: the laptop sends the next frame as soon as the
         * reply arrives, and a long print then could overflow the RX FIFO. */
        if (e == OK) {
            int digit = argmax(logits[0]);
            uint32_t cycles = rd(TPU_REG_CYC_TOTAL);
            wr(TPU_REG_DISPLAY, (uint32_t)digit);
            xil_printf("    frame %d: TPU %d, %d cycles\r\n", n, digit, cycles);
            send_result(digit, logits[0], cycles);
        } else if (e == ERR_CHECKSUM || e == ERR_FRAME) {
            xil_printf("    frame %d: %s\r\n", n, e == ERR_CHECKSUM ? "bad checksum" : "truncated");
            send_error(e);
        } else {
            xil_printf("    frame %d: TPU error: %s\r\n", n, why);
            print_status();
            recover();
            wr(TPU_REG_DISPLAY, 0xE);
            send_error(e);
        }
    }
}

int main(void)
{
    const tpu_config_t *cfg = &TPU_CONFIGS[TPU_DEMO_CONFIG_INDEX];
    int8_t logits[TPU_INPUT_B][TPU_N_LOGITS];

    xil_printf("\r\n\r\n==== TPU bring-up (SPEC_VERSION %s) ====\r\n", TPU_SPEC_VERSION);
    xil_printf("config '%s': P=%d pinned tiles, B=%d, %d instructions\r\n\r\n",
               cfg->id, cfg->P, cfg->B, cfg->len);
    if (cfg->B != 1)
        fail("0", "the demo config must have B = 1 (serve() sends one image per run)");

    /* [1] Registers over AXI4-Lite, and the display. */
    xil_printf("[1] AXI4-Lite  ");
    uint32_t id = rd(TPU_REG_ID), ver = rd(TPU_REG_VERSION);
    xil_printf("ID=0x%08x VERSION=0x%08x  ", id, ver);
    if (id != TPU_ID_VALUE)
        fail("1", "ID is not 0x54505538 (\"TPU8\"): wrong bitstream or base address");
    if (ver != TPU_VERSION_VALUE)
        fail("1", "VERSION differs from tpu_regs.h: bitstream and headers are from different specs");
    if (rd(TPU_REG_STATUS) & TPU_STATUS_RUNNING)
        fail("1", "the TPU is already running: reprogram the FPGA (run.tcl does)");
    wr(TPU_REG_DISPLAY, 8);
    if (rd(TPU_REG_DISPLAY) != 8)
        fail("1", "DISPLAY did not read back 8");
    XAxiDma_Config *dc = XAxiDma_LookupConfig(DMA_LOOKUP);
    if (!dc || XAxiDma_CfgInitialize(&dma, dc) != XST_SUCCESS || XAxiDma_HasSg(&dma))
        fail("1", "AXI DMA init failed (expected simple mode, no scatter-gather)");
    XAxiDma_IntrDisable(&dma, XAXIDMA_IRQ_ALL_MASK, XAXIDMA_DMA_TO_DEVICE);
    xil_printf("PASS (display shows 8)\r\n");

    /* [2] Program into IMEM. IMEM_ADDR counts up once per instruction. */
    xil_printf("[2] IMEM       ");
    wr(TPU_REG_THROTTLE, 1);
    if (load_program(cfg))
        fail("2", why);
    xil_printf("%d instructions (PRELOAD at 0, INFER at %d)  PASS\r\n", cfg->len, cfg->pc_infer);

    /* [3] PRELOAD: all 800 weight tiles and both bias blocks into WMEM/AMEM. */
    xil_printf("[3] PRELOAD    ");
    if (preload(cfg))
        fail("3", why);
    xil_printf("%d bytes taken  PASS\r\n", rd(TPU_REG_DDR_BYTES));
    print_counters();

    /* [4] One image, checked against the golden model, shown on the display. */
    xil_printf("[4] INFER      ");
    if (infer(cfg, 0, logits))
        fail("4", why);
    int pred = argmax(logits[0]);
    wr(TPU_REG_DISPLAY, (uint32_t)pred);
    xil_printf("image 0: label %d, TPU %d, golden %d\r\n", labels[0], pred, argmax(golden_logits[0]));
    print_logits("TPU", logits[0]);
    print_logits("golden", golden_logits[0]);
    print_counters();
    if (memcmp(logits[0], golden_logits[0], TPU_N_LOGITS) != 0)
        fail("4", "the 16 logits differ from golden_logits[0]");
    xil_printf("    bit-exact  PASS (display shows %d)\r\n", pred);

    /* [5] Every test image in inputs.h. */
    xil_printf("[5] %d images ", TPU_N_INPUT_IMAGES);
    uint32_t exact = 0, correct = 0, golden_correct = 0, first_bad = TPU_N_INPUT_IMAGES;
    uint32_t cyc_min = 0xFFFFFFFFu, cyc_max = 0;
    uint32_t t0 = now_us();
    for (uint32_t i = 0; i < TPU_N_INPUT_IMAGES; i += cfg->B) {
        if (infer(cfg, i, logits))
            fail("5", why);
        uint32_t c = rd(TPU_REG_CYC_TOTAL);
        cyc_min = c < cyc_min ? c : cyc_min;
        cyc_max = c > cyc_max ? c : cyc_max;
        for (uint32_t b = 0; b < cfg->B; b++) {
            uint32_t img = i + b;
            if (memcmp(logits[b], golden_logits[img], TPU_N_LOGITS) == 0)
                exact++;
            else if (first_bad == TPU_N_INPUT_IMAGES)
                first_bad = img;
            correct += (uint32_t)argmax(logits[b]) == labels[img];
            golden_correct += (uint32_t)argmax(golden_logits[img]) == labels[img];
        }
    }
    uint32_t ms = (now_us() - t0) / 1000u;
    xil_printf("%s\r\n", exact == TPU_N_INPUT_IMAGES ? "PASS" : "FAIL");
    xil_printf("    bit-exact %d / %d", exact, TPU_N_INPUT_IMAGES);
    if (first_bad < TPU_N_INPUT_IMAGES)
        xil_printf(" (first mismatch: image %d)", first_bad);
    xil_printf("\r\n    accuracy  TPU %d.%d %%, golden %d.%d %%\r\n",
               correct / 10, correct % 10, golden_correct / 10, golden_correct % 10);
    xil_printf("    cycles per run %d .. %d, %d ms for all runs (incl. ARM copies)\r\n",
               cyc_min, cyc_max, ms);

    /* [6] and [7] also run after a [5] FAIL: the CSV and the app both show
     * whether each answer is bit-exact. */
    sweep();

    /* The sweep leaves its last config in IMEM: put the demo config back. */
    if (load_program(cfg) || preload(cfg))
        fail("7", why);
    serve(cfg);
}
