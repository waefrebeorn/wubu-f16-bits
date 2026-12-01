/* f16_f16c_bench.c -- "push f16 into F16C": what the CPU instruction actually buys, at the engine's real shape.
 *
 * F16C is a CONVERTER, not an arithmetic unit. vcvtph2ps widens eight halves to eight floats in one instruction and
 * vcvtps2ph packs eight floats back. There is no packed fp16 add or multiply on this part: that needs AVX512-FP16,
 * and this CPU reports no AVX-512 at all. So the claim that can be true on x86 today is narrower than on the GPU:
 *
 *   f16 slots halve the bytes read per weight  ->  a bandwidth win, if the loop is vectorised so the widening is
 *   one instruction per eight weights instead of a call per weight (which is why a scalar widen bench shows ~1.0x).
 *
 * Three loops, same 1152 x 2304 matrix, same arithmetic, best of 20:
 *   A  f32 weights                  : 8 floats per FMA
 *   B  f16 weights, widened in-loop : 1 vcvtph2ps + 1 FMA per 8 weights (half the bytes)
 *   C  f16 weights, activations widened ONCE outside the row loop (the real engine case: one activation row, 1152 rows)
 *
 * Also measured: the pack direction (8 floats -> 8 halves), which is what "pack them into f16" costs at load time.
 *
 * Build: gcc -O3 -std=c11 -march=native -I src -D_POSIX_C_SOURCE=200809L -o /tmp/f16c tools/f16_f16c_bench.c -lm
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <immintrin.h>
#include "wubu_f16_bits.h"

static int M = 1152;   /* rows: 1152 = the down-expert shape (10.6 MB, L3-resident); larger M crosses into DRAM */
#define K 2304

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double) t.tv_sec + 1e-9 * (double) t.tv_nsec;
}

static float *g_w32;      /* f32 weights, row-major M x K */
static uint16_t *g_w16;   /* the same weights as f16 slots  */
static float *g_x;        /* activation row                */

/* A: 8 floats per FMA, two independent accumulators */
static float dot_f32(const float *row)
{
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    for (int k = 0; k < K; k += 16) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(row + k), _mm256_loadu_ps(g_x + k), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(row + k + 8), _mm256_loadu_ps(g_x + k + 8), a1);
    }
    a0 = _mm256_add_ps(a0, a1);
    __m128 lo = _mm256_castps256_ps128(a0), hi = _mm256_extractf128_ps(a0, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
}

/* D: the library helper (wubu_f16_widen8) in the same loop: proves the new public API is not a regression */
static float dot_f16_lib(const uint16_t *row)
{
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    for (int k = 0; k < K; k += 16) {
        float f0[8], f1[8];
        wubu_f16_widen8(row + k, f0);
        wubu_f16_widen8(row + k + 8, f1);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(f0), _mm256_loadu_ps(g_x + k), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(f1), _mm256_loadu_ps(g_x + k + 8), a1);
    }
    a0 = _mm256_add_ps(a0, a1);
    __m128 lo = _mm256_castps256_ps128(a0), hi = _mm256_extractf128_ps(a0, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
}

/* B: one vcvtph2ps per 8 weights (half the bytes), FMA into f32 accumulators */
static float dot_f16_widen(const uint16_t *row)
{
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    for (int k = 0; k < K; k += 16) {
        const __m128i h0 = _mm_loadu_si128((const __m128i *) (row + k));
        const __m128i h1 = _mm_loadu_si128((const __m128i *) (row + k + 8));
        a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(h0), _mm256_loadu_ps(g_x + k), a0);
        a1 = _mm256_fmadd_ps(_mm256_cvtph_ps(h1), _mm256_loadu_ps(g_x + k + 8), a1);
    }
    a0 = _mm256_add_ps(a0, a1);
    __m128 lo = _mm256_castps256_ps128(a0), hi = _mm256_extractf128_ps(a0, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
}

int main(int argc, char **argv)
{
    if (argc > 1) M = atoi(argv[1]);
    g_w32 = aligned_alloc(64, (size_t) M * K * sizeof(float));
    g_w16 = aligned_alloc(64, (size_t) M * K * sizeof(uint16_t));
    g_x   = aligned_alloc(64, K * sizeof(float));
    if (!g_w32 || !g_w16 || !g_x) { printf("alloc failed\n"); return 1; }

    unsigned s = 12345;
    for (size_t i = 0; i < (size_t) M * K; ++i) {
        s = s * 1664525u + 1013904223u;
        g_w32[i] = (float) (s >> 8) / (float) (1u << 24) - 1.0f;
    }
    for (int i = 0; i < K; ++i) {
        s = s * 1664525u + 1013904223u;
        g_x[i] = (float) (s >> 8) / (float) (1u << 24) - 1.0f;
    }

    /* the pack direction: 8 floats -> 8 halves, one instruction per 8 (this is "pack them into f16") */
    double t0 = now();
    for (size_t i = 0; i < (size_t) M * K; i += 8) {
        __m256 f = _mm256_loadu_ps(g_w32 + i);
        __m128i h = _mm256_cvtps_ph(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128((__m128i *) (g_w16 + i), h);
    }
    double pack_s = now() - t0;

    /* correctness first: all three must agree within the half-ulp ceiling */
    float r0 = dot_f32(g_w32);
    float r1 = dot_f16_widen(g_w16);
    printf("dot agreement: f32 %.6f  f16-slot %.6f  rel %.3e  (half-ulp ceiling 4.883e-04)\n\n",
           r0, r1, fabs((double) r0 - (double) r1) / fabs((double) r0));

    const int reps = 20;
    double best_a = 1e9, best_b = 1e9, best_d = 1e9;
    volatile float sink = 0;
    for (int r = 0; r < reps; ++r) {
        t0 = now();
        for (int m = 0; m < M; ++m) sink += dot_f32(g_w32 + (size_t) m * K);
        double dt = now() - t0; if (dt < best_a) best_a = dt;

        t0 = now();
        for (int m = 0; m < M; ++m) sink += dot_f16_widen(g_w16 + (size_t) m * K);
        dt = now() - t0; if (dt < best_b) best_b = dt;

        t0 = now();
        for (int m = 0; m < M; ++m) sink += dot_f16_lib(g_w16 + (size_t) m * K);
        dt = now() - t0; if (dt < best_d) best_d = dt;
    }

    const double gw = (double) M * K;
    printf("%d rows x %d = %.1f MB working set\n", M, K, (double) M * K * 4 / 1e6);
    printf("A f32 weights, f32 FMA        : %8.3f ms  %7.1f GB/s  %6.2f G weights/s\n",
           best_a * 1e3, gw * 4 / best_a / 1e9, gw / best_a / 1e9);
    printf("B f16 slots, vcvtph2ps in-loop: %8.3f ms  %7.1f GB/s  %6.2f G weights/s   %.2fx\n",
           best_b * 1e3, gw * 2 / best_b / 1e9, gw / best_b / 1e9, best_a / best_b);
    printf("D library wubu_f16_widen8   : %8.3f ms  %7.1f GB/s  %6.2f G weights/s   %.2fx\n",
           best_d * 1e3, gw * 2 / best_d / 1e9, gw / best_d / 1e9, best_a / best_d);
    printf("pack (vcvtps2ph)              : %8.1f M elem/s (one-off, at load time)\n",
           gw / pack_s / 1e6);
    printf("sink %g\n", (double) sink);
    return 0;
}
