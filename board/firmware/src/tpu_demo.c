/*
 * TPU bring-up on the Blackboard. Everything runs on the ARM: the weights, the
 * test images and the programs are compiled into this ELF (the headers come
 * from `python -m MNIST.build_all`), and nothing is sent from the PC.
 *
 * Each stage prints PASS or FAIL on the UART (115200 8N1) and stops at the
 * first failure with an E on the display, so a bad first run says where it
 * broke:
 *
 *   [1] AXI4-Lite  ID and VERSION read back; DISPLAY = 8 lights every segment
 *   [2] IMEM       the demo program (P = 800 pinned tiles, B = 1) is written
 *                  and IMEM_ADDR reads back its length
 *   [3] PRELOAD    the 51,520-byte weight blob goes through the AXI DMA; the
 *                  program halts and DDR_BYTES says every byte was taken
 *   [4] INFER      test image 0 goes through; its 16 logits must equal
 *                  golden_logits[0]; the predicted digit goes on the display
 *   [5] all 1,000 test images: bit-exact count, accuracy, cycles
 *   [6] slideshow  one image every SLIDE_SECONDS, prediction on the display
 */
#include <stdint.h>
#include <string.h>

#include "sleep.h"
#include "xaxidma.h"
#include "xil_cache.h"
#include "xil_io.h"
#include "xil_printf.h"
#include "xparameters.h"
#include "xtime_l.h"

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

#define N_IN           784
#define IMAGE_WORDS    (N_IN / 8)    /* 98 64-bit words per image */
#define N_CLASSES      10
#define RUN_TIMEOUT_US 200000u       /* one run takes well under 1 ms */
#define SLIDE_SECONDS  2

static XAxiDma dma;
static uint8_t stream_buf[TPU_MAX_STREAM_BYTES] __attribute__((aligned(64)));
static uint8_t x_buf[TPU_INPUT_BATCH_BYTES] __attribute__((aligned(64)));

static inline void wr(uint32_t off, uint32_t v) { Xil_Out32(TPU_BASEADDR + off, v); }
static inline uint32_t rd(uint32_t off) { return Xil_In32(TPU_BASEADDR + off); }

static uint32_t now_us(void)
{
    XTime t;
    XTime_GetTime(&t);
    return (uint32_t)(t / (COUNTS_PER_SECOND / 1000000u));
}

static void fail(const char *stage, const char *why)
{
    uint32_t st = rd(TPU_REG_STATUS);
    xil_printf("FAIL\r\n\r\n[%s] FAIL: %s\r\n", stage, why);
    xil_printf("    STATUS=0x%08x (running %d, done %d, error %d, pc %d)  DDR_BYTES=%d\r\n",
               st, !!(st & TPU_STATUS_RUNNING), !!(st & TPU_STATUS_DONE),
               !!(st & TPU_STATUS_ERROR), TPU_STATUS_PC(st), rd(TPU_REG_DDR_BYTES));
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

/* One program run, as RTL/README.md describes it: copy the program's
 * transfers back to back into one buffer, start ONE DMA transfer, then START
 * at pc and wait for DONE and for the DMA to drain. Returns NULL on success. */
static const char *run(const tpu_xfer_t *xf, uint32_t n, uint32_t pc)
{
    uint32_t len = 0;
    for (uint32_t i = 0; i < n; i++) {
        const uint8_t *src = (xf[i].base == TPU_XFER_BASE_W) ? W_BLOB : x_buf;
        memcpy(&stream_buf[len], &src[xf[i].off], xf[i].bytes);
        len += xf[i].bytes;
    }
    Xil_DCacheFlushRange((UINTPTR)stream_buf, len);

    if (XAxiDma_SimpleTransfer(&dma, (UINTPTR)stream_buf, len, XAXIDMA_DMA_TO_DEVICE) != XST_SUCCESS)
        return "XAxiDma_SimpleTransfer refused the transfer (DMA still busy?)";
    wr(TPU_REG_PC, pc);
    wr(TPU_REG_CTRL, TPU_CTRL_START);

    uint32_t t0 = now_us();
    while (!(rd(TPU_REG_STATUS) & TPU_STATUS_DONE))
        if (now_us() - t0 > RUN_TIMEOUT_US)
            return "timed out waiting for STATUS.DONE (stuck in WAIT = stream data not arriving)";
    if (rd(TPU_REG_STATUS) & TPU_STATUS_ERROR)
        return "STATUS.ERROR: the sequencer stopped on an unknown opcode";

    t0 = now_us();
    while (XAxiDma_Busy(&dma, XAXIDMA_DMA_TO_DEVICE))
        if (now_us() - t0 > RUN_TIMEOUT_US)
            return "the program halted but the DMA still holds data the TPU never took";

    /* START clears DDR_BYTES, so this also catches reading a stale DONE. */
    if (rd(TPU_REG_DDR_BYTES) != len)
        return "DDR_BYTES differs from the number of bytes sent";
    return NULL;
}

/* INFER on images first .. first+B-1; logits[b] gets image first+b. */
static const char *infer(const tpu_config_t *cfg, uint32_t first, int8_t logits[][TPU_N_LOGITS])
{
    pack_x(first, cfg->B);
    const char *err = run(cfg->infer_xfers, cfg->n_infer_xfers, cfg->pc_infer);
    if (err)
        return err;
    for (uint32_t w = 0; w < 2 * cfg->B; w++) {
        uint32_t lo = rd(TPU_REG_OUT_LO(w)), hi = rd(TPU_REG_OUT_HI(w));
        uint32_t n = w / cfg->B, b = w % cfg->B;   /* word n*B + b = logits[b][8n .. 8n+7] */
        for (uint32_t c = 0; c < 4; c++) {
            logits[b][8 * n + c]     = (int8_t)(lo >> (8 * c));
            logits[b][8 * n + 4 + c] = (int8_t)(hi >> (8 * c));
        }
    }
    return NULL;
}

int main(void)
{
    const tpu_config_t *cfg = &TPU_CONFIGS[TPU_DEMO_CONFIG_INDEX];
    int8_t logits[TPU_INPUT_B][TPU_N_LOGITS];
    const char *err;

    xil_printf("\r\n\r\n==== TPU bring-up (SPEC_VERSION %s) ====\r\n", TPU_SPEC_VERSION);
    xil_printf("config '%s': P=%d pinned tiles, B=%d, %d instructions\r\n\r\n",
               cfg->id, cfg->P, cfg->B, cfg->len);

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
    wr(TPU_REG_IMEM_ADDR, 0);
    for (uint32_t k = 0; k < cfg->len; k++) {
        wr(TPU_REG_IMEM_LO, (uint32_t)cfg->prog[k]);
        wr(TPU_REG_IMEM_HI, (uint32_t)(cfg->prog[k] >> 32));
    }
    if (rd(TPU_REG_IMEM_ADDR) != cfg->len)
        fail("2", "IMEM_ADDR did not end at the program length");
    xil_printf("%d instructions (PRELOAD at 0, INFER at %d)  PASS\r\n", cfg->len, cfg->pc_infer);

    /* [3] PRELOAD: all 800 weight tiles and both bias blocks into WMEM/AMEM. */
    xil_printf("[3] PRELOAD    ");
    err = run(cfg->preload_xfers, cfg->n_preload_xfers, 0);
    if (err)
        fail("3", err);
    if (rd(TPU_REG_DDR_BYTES) != cfg->ddr_bytes_preload)
        fail("3", "DDR_BYTES differs from the compiler's prediction");
    xil_printf("%d bytes taken  PASS\r\n", rd(TPU_REG_DDR_BYTES));
    print_counters();

    /* [4] One image, checked against the golden model, shown on the display. */
    xil_printf("[4] INFER      ");
    err = infer(cfg, 0, logits);
    if (err)
        fail("4", err);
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
        err = infer(cfg, i, logits);
        if (err)
            fail("5", err);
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

    /* [6] Slideshow. */
    xil_printf("[6] slideshow, one image every %d s\r\n", SLIDE_SECONDS);
    for (uint32_t i = 0;; i = (i + 1) % TPU_N_INPUT_IMAGES) {
        err = infer(cfg, i, logits);
        if (err)
            fail("6", err);
        pred = argmax(logits[0]);
        wr(TPU_REG_DISPLAY, (uint32_t)pred);
        xil_printf("    image %3d  label %d  TPU %d%s\r\n", i, labels[i], pred,
                   memcmp(logits[0], golden_logits[i], TPU_N_LOGITS) ? "  (NOT bit-exact)" : "");
        sleep(SLIDE_SECONDS);
    }
}
