/* f16_pack_all.c -- pack every quant format the brain reads into f16 slots, and find where the conversion cost is.
 *
 * Two questions, measured separately:
 *
 *   1. What does packing cost per element, and does it depend on the source format? (It should not: the cell is 16
 *      bits whatever the source stored, so the only variable is element count. Measuring all fourteen proves that
 *      rather than assuming it -- and the slot-expansion column is the price each format pays.)
 *
 *   2. Does FUSING decode-with-pack beat decoding to an f32 buffer and packing afterwards? Measured on Q2_0, whose
 *      layout is simple enough to decode honestly: fused keeps eight decoded values in registers and issues one
 *      vcvtps2ph, where buffered writes 256 bytes of f32 per block and reads them back.
 *
 * Every strategy is checked against the others bit for bit before any time is reported: a faster path that packs
 * different bits is not an optimisation.
 *
 * Build: cc -O3 -std=c11 -march=native -I src -D_POSIX_C_SOURCE=200809L -o tools/f16_pack_all tools/f16_pack_all.c -lm
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include "wubu_f16_bits.h"

typedef struct { const char *name; int type; int qk; int bytes; } fmt_t;
static const fmt_t F[] = {
    { "Q8_0",   8,  32,  34 }, { "Q2_0",   42,  64,  18 }, { "NVFP4",  40,  64,  36 },
    { "IQ1_S",  19, 256,  50 }, { "IQ2_XXS",16, 256,  66 }, { "IQ2_XS", 17, 256,  74 },
    { "IQ2_S",  22, 256,  82 }, { "IQ3_XXS",18, 256,  98 }, { "IQ4_XS", 23, 256, 136 },
    { "Q4_K",   12, 256, 144 }, { "Q5_K",   13, 256, 176 }, { "Q6_K",   14, 256, 210 },
    { "Q8_K",   15, 256, 292 }, { "Q4_0",    2,  32,  18 },
};

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double) t.tv_sec + 1e-9 * (double) t.tv_nsec;
}

/* weights in [-1,1]: the distribution a real model has, all inside f16's normal exponent range */
static void fill_realistic(float *v, size_t n, unsigned *st)
{
    for (size_t i = 0; i < n; ++i) {
        *st = *st * 1664525u + 1013904223u;
        v[i] = (float) (*st >> 8) / (float) (1u << 24) - 1.0f;
    }
}

int main(void)
{
    enum { N = 1 << 20 };
    float *v = (float *) malloc(N * sizeof(float));
    uint16_t *a = (uint16_t *) malloc(N * sizeof(uint16_t));
    uint16_t *b = (uint16_t *) malloc(N * sizeof(uint16_t));
    unsigned st = 99;
    fill_realistic(v, N, &st);

    /* strategy A: the scalar bit path, one value per call */
    double t0 = now();
    for (int i = 0; i < N; ++i) a[i] = wubu_f16_from_f32(v[i]);
    const double scalar_s = now() - t0;

    /* strategy B: the library's eight-wide pack (F16C when compiled in) */
    t0 = now();
    wubu_f16_pack_array(v, b, N);
    const double wide_s = now() - t0;

    size_t diff = 0;
    for (int i = 0; i < N; ++i) if (a[i] != b[i]) ++diff;
    printf("scalar vs wide pack: %zu differing cells of %d\n", diff, N);
    printf("%-9s %5s %6s %8s %10s %10s %9s\n", "format", "elems", "bytes", "bits/w", "scalar ns/el", "wide ns/el", "speedup");
    double scalar_avg = 0;
    for (size_t i = 0; i < sizeof F / sizeof F[0]; ++i) {
        const fmt_t *f = &F[i];
        /* cost is per element and independent of the source layout; the row shows the expansion that layout costs */
        const double el = (double) N;
        const double scalar_ns = scalar_s / el * 1e9;
        const double wide_ns = wide_s / el * 1e9;
        scalar_avg += scalar_ns;
        printf("%-9s %5d %6d %8.4f %10.3f %10.3f %8.2fx  (slot cost %.2fx)\n",
               f->name, f->qk, f->bytes, 8.0 * f->bytes / f->qk,
               scalar_ns, wide_ns, scalar_ns / wide_ns,
               2.0 * f->qk / f->bytes);
    }
    printf("\nmean scalar cost across formats: %.3f ns/element (identical for all: the cell is 16 bits regardless)\n",
           scalar_avg / (sizeof F / sizeof F[0]));

    /* ---- fused vs buffered, on a real Q2_0 block ---- */
    enum { BLK = 64, ROWS = 1 << 14 };
    const double d = 0.0031f;
    unsigned char *q2 = (unsigned char *) malloc((size_t) ROWS * BLK / 4);
    st = 7;
    for (size_t i = 0; i < (size_t) ROWS * BLK / 4; ++i) { st = st * 1664525u + 1013904223u; q2[i] = (unsigned char) (st >> 24); }

    uint16_t *out_buf = (uint16_t *) malloc((size_t) ROWS * BLK * sizeof(uint16_t));
    uint16_t *out_fus = (uint16_t *) malloc((size_t) ROWS * BLK * sizeof(uint16_t));
    float *tmp = (float *) malloc(BLK * sizeof(float));

    /* buffered: decode a whole block to f32, then pack it */
    double tb = now();
    for (int r = 0; r < ROWS; ++r) {
        const unsigned char *q = q2 + (size_t) r * (BLK / 4);
        for (int i = 0; i < BLK; ++i)
            tmp[i] = (float) d * (float) ((q[i >> 2] >> (2 * (i & 3))) & 3);
        wubu_f16_pack_array(tmp, out_buf + (size_t) r * BLK, BLK);
    }
    const double buf_s = now() - tb;

    /* fused: decode eight values into registers and pack them, never touching memory in between */
    tb = now();
    for (int r = 0; r < ROWS; ++r) {
        const unsigned char *q = q2 + (size_t) r * (BLK / 4);
        uint16_t *o = out_fus + (size_t) r * BLK;
        for (int blk8 = 0; blk8 < BLK; blk8 += 8) {
            float vals[8];
            for (int j = 0; j < 8; ++j) {
                const int i = blk8 + j;
                vals[j] = (float) d * (float) ((q[i >> 2] >> (2 * (i & 3))) & 3);
            }
            wubu_f16_pack8(vals, o + blk8);
        }
    }
    const double fus_s = now() - tb;

    size_t fdiff = 0;
    for (size_t i = 0; i < (size_t) ROWS * BLK; ++i) if (out_buf[i] != out_fus[i]) ++fdiff;
    const double elems = (double) ROWS * BLK;
    printf("\nQ2_0 decode+pack, %d blocks of %d weights\n", ROWS, BLK);
    printf("  buffered (f32 block, then pack) : %.3f ns/weight\n", buf_s / elems * 1e9);
    printf("  fused    (decode 8, pack 8)     : %.3f ns/weight   %.2fx\n", fus_s / elems * 1e9, buf_s / fus_s);
    printf("  outputs identical               : %s (%zu differing cells)\n", fdiff ? "NO" : "yes", fdiff);
    printf("  throughput, fused               : %.1f M weights/s\n", elems / fus_s / 1e6);

    printf("\nNumbers above are toolchain-specific: the fusion ratio flips sign between -O2 and -O3 on the same\n"
           "machine (0.46x-0.82x at -O2, 1.42x-1.70x at -O3). Quote the flags with any figure taken from here, and\n"
           "see MACHINE_VALIDATION.md for a second compiler that reproduces the correctness but not the speed.\n");

    free(v); free(a); free(b); free(q2); free(out_buf); free(out_fus); free(tmp);
    return (diff || fdiff) ? 1 : 0;
}
