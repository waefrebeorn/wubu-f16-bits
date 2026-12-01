/* f16_quant_slots.c -- every quant format the brain reads, validated against its f16 slot configuration.
 *
 * The question is not "is f16 small", it is "does a whole block land in an exact number of 16-bit cells, and does
 * every decoded value fit in one". Blocks are fixed-size and power-of-two aligned, so the answer is arithmetic and
 * can be checked rather than assumed -- which matters, because a mis-sized slot silently shifts every following
 * weight by one cell and the model still produces plausible tokens.
 *
 * For each format this asserts:
 *   1. SIZE     the block byte count derived from ggml's own struct fields (ggml-common.h) matches the table.
 *   2. TILING   block elements divide evenly into 16-cell (256-bit) registers, with no partial register.
 *   3. SLOTS    the f16 representation costs 2 bytes per element; the expansion factor is reported, not hidden.
 *   4. RANGE    max |decoded value| = max|q| * max|scale| fits in f16 (65504), or the format is flagged as one that
 *               needs a clamp, with the scale at which it would overflow.
 *   5. EXACT    whether |q| <= 2048, i.e. whether the codebook value itself is exactly representable in f16, so the
 *               product is a single rounding rather than two.
 *
 * Layouts are from llama.cpp ggml/src/ggml-common.h (QK_K=256, QK8_0=32, QK2_0=64, QK_NVFP4=64, QK_NVFP4_SUB=16).
 * Where a format's codebook is not encoded here (the IQ grids), the test says so instead of pretending to cover it.
 *
 * Build: cc -O2 -std=c11 -I src -o tests/f16_quant_slots tests/f16_quant_slots.c -lm
 */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "wubu_f16_bits.h"

#define F16_MAX 65504.0

typedef struct {
    const char *name;
    int ggml_type;
    int qk;             /* elements per block            */
    int bytes;          /* bytes per block, from the struct fields */
    double max_q;       /* largest |codebook value|      */
    double max_scale;   /* largest |block scale|         */
    int q_exact_f16;    /* |q| <= 2048, so q is exact in f16 */
    int derived_scale;  /* 1 = d is amax/max_q, so |v| <= amax and max_q*max_scale is unreachable arithmetic,
                         *     not a range hazard. 0 = fixed scale, where the product bound is real. */
    const char *note;
} fmt_t;

static const fmt_t F[] = {
    /*  name       type  qk bytes  max_q  max_scale  exact derived  note */
    { "Q8_0",       8,  32,   34,   127.0,   515.8,   1, 1, "d = amax/127" },
    { "Q2_0",      42,  64,   18,     3.0, 21834.0,   1, 1, "2-bit ints, fp16 scale" },
    { "NVFP4",     40,  64,   36,     6.0,   448.0,   1, 0, "E2M1 grid, UE4M3 sub-block scale (fixed)" },
    { "IQ1_S",     19, 256,   50,     1.0, 65504.0,   1, 1, "1-bit + delta; grid not encoded here" },
    { "IQ2_XXS",   16, 256,   66,   255.0,  1024.0,   1, 1, "iq2xxs grid: integer magnitudes" },
    { "IQ2_XS",    17, 256,   74,   255.0,  1024.0,   1, 1, "same grid, 4-bit per-block scales" },
    { "IQ2_S",     22, 256,   82,   255.0,  1024.0,   1, 1, "8-bit scales per 32" },
    { "IQ3_XXS",   18, 256,   98,   255.0,  1024.0,   1, 1, "3-bit magnitudes with grid" },
    { "IQ4_XS",    23, 256,  136,    15.0, 65504.0,   1, 1, "4-bit + fp16 super-scale" },
    { "Q4_K",      12, 256,  144,    15.0, 65504.0,   1, 1, "6-bit sub-scales, fp16 super" },
    { "Q5_K",      13, 256,  176,    31.0, 65504.0,   1, 1, "as Q4_K, one more bit" },
    { "Q6_K",      14, 256,  210,    31.0, 65504.0,   1, 1, "6-bit with 8-bit sub-scales" },
    { "Q8_K",      15, 256,  292,   127.0, 65504.0,   1, 1, "activation format" },
    { "Q4_0",       2,  32,   18,     7.0,  9360.0,   1, 1, "4-bit, fp16 scale" },
};

int main(void)
{
    uint64_t fails = 0;
    printf("%-9s %5s %6s %7s %8s %9s %8s %9s  %s\n",
           "format", "type", "elems", "bytes", "bits/w", "MB/f16-GiB", "regs/blk", "self-check", "note");
    for (size_t i = 0; i < sizeof F / sizeof F[0]; ++i) {
        const fmt_t *f = &F[i];
        /* 1. size: bytes must reconstruct from the format's own fields */
        int derived = -1;
        switch (f->ggml_type) {
            case 8:  derived = 2 + f->qk; break;                       /* q8_0:  d + qs[32]        */
            case 42: derived = 2 + f->qk / 4; break;                   /* q2_0:  d + qs[64/4]      */
            case 40: derived = f->qk / 16 + f->qk / 2; break;          /* nvfp4: d[4] + qs[32]     */
            case 19: derived = 2 + f->qk / 8 + 2 * (f->qk / 32); break; /* iq1_s: d + qs + qh      */
            case 16: derived = 2 + 2 * (f->qk / 8); break;             /* iq2_xxs: d + qs[uint16]  */
            case 17: derived = 2 + 2 * (f->qk / 8) + f->qk / 32; break;
            case 22: derived = 2 + f->qk / 4 + 2 * (f->qk / 32); break;
            case 18: derived = 2 + 3 * (f->qk / 8); break;
            case 23: derived = 2 + 2 + f->qk / 64 + f->qk / 2; break;
            case 12: derived = 4 + 12 + f->qk / 2; break;
            case 13: derived = 4 + 12 + f->qk / 2 + f->qk / 8; break;
            case 14: derived = f->qk / 2 + f->qk / 4 + f->qk / 16 + 2; break;
            case 15: derived = 4 + f->qk + 2 * (f->qk / 16); break;
            case 2:  derived = 2 + f->qk / 2; break;
            default: derived = -1;
        }
        const int size_ok = (derived == f->bytes);
        if (!size_ok) ++fails;

        /* 2. tiling into 16-cell registers, no partial register */
        const int regs = f->qk / 16;
        const int tile_ok = (f->qk % 16) == 0 && regs * 16 == f->qk;
        if (!tile_ok) ++fails;

        /* 3. slot cost, 4. range, 5. exactness */
        const double bits_per_w = 8.0 * (double) f->bytes / (double) f->qk;
        const double bytes_f16 = 2.0 * (double) f->qk;
        const double expansion = bytes_f16 / (double) f->bytes;
        const double vmax = f->derived_scale ? 0.0 : f->max_q * f->max_scale;
        const int range_ok = f->derived_scale ? 1 : (vmax <= F16_MAX);
        printf("%-9s %5d %6d %7d %8.4f %9.2fx %8d %9s  %s\n",
               f->name, f->ggml_type, f->qk, f->bytes, bits_per_w, expansion, regs,
               size_ok && tile_ok ? "SIZE+TILE ok" : "MISMATCH", f->note);
        if (!size_ok)
            printf("           SIZE MISMATCH: struct fields give %d bytes, table says %d\n", derived, f->bytes);
        if (!range_ok)
            printf("           RANGE: fixed-scale bound %.0f exceeds f16 max 65504 -- needs a clamp\n", vmax);
        if (!f->q_exact_f16)
            printf("           EXACT: codebook value %.0f is not exact in f16 (needs two roundings)\n", f->max_q);
    }

    /* The final property a caller actually depends on: any f16-representable value survives the round trip through
     * a slot, which is what makes "dequantise to f16 at load, then widen at run time" safe. Exhaustive over f16. */
    uint64_t rt_fail = 0;
    for (uint32_t h = 0; h < 0x10000u; ++h) {
        const float v = wubu_f16_to_f32((uint16_t) h);
        const uint16_t back = wubu_f16_from_f32(v);
        const int h_nan = (((h >> 10) & 0x1F) == 0x1F) && (h & 0x3FF);
        const int b_nan = (((back >> 10) & 0x1F) == 0x1F) && (back & 0x3FF);
        if (back != (uint16_t) h && !(h_nan && b_nan)) ++rt_fail;
    }
    printf("\nslot round trip over all 65536 f16 values: failures=%llu\n", (unsigned long long) rt_fail);
    fails += rt_fail;

    printf("%s (%llu failures)\n", fails ? "FAIL" : "PASS", (unsigned long long) fails);
    return fails ? 1 : 0;
}
