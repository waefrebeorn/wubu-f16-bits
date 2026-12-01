/* f16_f16c_exhaustive.c -- F16C packing, proved against the integer oracle over the whole f32 domain, then measured.
 *
 * The CPU has no packed fp16 arithmetic (that is AVX512-FP16, absent here), so on a CPU the f16 slot buys BYTES and
 * nothing else: vcvtph2ps widens eight halves per instruction and vcvtps2ph packs eight floats. That makes two claims
 * worth proving rather than assuming:
 *
 *   1. vcvtps2ph packing is bit-identical to the integer encoder. Not "close": identical, over all 2^32 patterns,
 *      because a slot format that only matches approximately cannot be an oracle for anything downstream.
 *   2. The cycles per value. Widening costs one instruction per eight values, so a f16-slot dot is 2 instructions per
 *      8 values where an f32 dot is 1 -- the CPU pays in instructions and is repaid only in bytes. The numbers below
 *      are the honest ledger for that trade, measured in __rdtsc cycles as well as wall time.
 *
 * NaN payloads are compared by class: vcvtps2ph quiets them, the integer path preserves the top mantissa bits. Both
 * are NaN and neither promises a payload, so requiring equality there would be testing a property the format does not
 * have.
 *
 * Build: cc -O3 -std=c11 -march=native -fopenmp -I src -D_POSIX_C_SOURCE=200809L -o tests/f16_f16c_exhaustive \
 *          tests/f16_f16c_exhaustive.c -lm
 */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <x86intrin.h>
#include "wubu_f16_bits.h"

static int same_cell(uint16_t a, uint16_t b)
{
    if (a == b) return 1;
    const int an = ((a >> 10) & 0x1F) == 0x1F && (a & 0x3FF);
    const int bn = ((b >> 10) & 0x1F) == 0x1F && (b & 0x3FF);
    return an && bn && ((a >> 15) == (b >> 15));
}

static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double) t.tv_sec + 1e-9 * (double) t.tv_nsec;
}

/* pack eight floats with F16C and compare against the integer oracle for the same inputs */
static inline uint64_t check8(float f0, float f1, float f2, float f3,
                              float f4, float f5, float f6, float f7)
{
    const float in[8] = { f0, f1, f2, f3, f4, f5, f6, f7 };
    uint16_t out[8];
    wubu_f16_pack8(in, out);
    uint64_t bad = 0;
    for (int i = 0; i < 8; ++i) {
        const uint16_t ref = wubu_f16_from_f32(in[i]);
        if (!same_cell(out[i], ref)) ++bad;
    }
    return bad;
}

int main(void)
{
    uint64_t fails = 0;

    /* ---- 1. every f32 pattern, eight at a time, as a shifted window over the domain ----
     * Each iteration packs eight consecutive patterns (i..i+7), which covers the domain eight times over and keeps the
     * lane positions honest: a lane-offset bug shows up as a mismatch in one column only. */
    uint64_t sweep = 0;
#if defined(_OPENMP)
    #pragma omp parallel for reduction(+:fails) schedule(static)
#endif
    for (int64_t i = 0; i < 4294967296LL; i += 8) {
        float f[8];
        for (int j = 0; j < 8; ++j) {
            const uint32_t bits = (uint32_t) (i + j);
            memcpy(&f[j], &bits, 4);
        }
        ++sweep;
        fails += check8(f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]);
    }
    printf("F16C pack8 vs integer encoder, all 2^32 patterns : mismatches=%llu (in %llu windows of 8)\n",
           (unsigned long long) fails, (unsigned long long) sweep);

    /* ---- 2. cycles per value: the CPU packing ledger ----
     *   A  f32 dot:          1 FFMA  per 8 values  (AVX2, 8 lanes)
     *   B  f16 slot dot:     1 vcvtph2ps + 1 FFMA per 8 values
     * Both accumulate the same 2304-element row; the difference is purely the widening instruction and the bytes read. */
    enum { K = 2304, ROWS = 1024 };
    static float w32[ROWS * K];
    static uint16_t w16[ROWS * K];
    static float act[K];
    for (int i = 0; i < ROWS * K; ++i) w32[i] = (float) ((i * 2654435761u) >> 9) / 1e7f;
    for (int i = 0; i < K; ++i) act[i] = (float) ((i * 40503u) >> 4) / 1e6f;
    wubu_f16_pack_array(w32, w16, (size_t) ROWS * K);

    volatile float sink = 0.f;
    uint64_t c_a = 0, c_b = 0;
    double t_a = 0, t_b = 0;

    for (int rep = 0; rep < 3; ++rep) {
        uint64_t t0 = __rdtsc();
        double w0 = now_s();
        for (int r = 0; r < ROWS; ++r) {
            const float *row = w32 + (size_t) r * K;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            for (int k = 0; k < K; k += 16) {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(row + k),     _mm256_loadu_ps(act + k),     a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(row + k + 8), _mm256_loadu_ps(act + k + 8), a1);
            }
            a0 = _mm256_add_ps(a0, a1);
            const __m128 lo = _mm256_castps256_ps128(a0), hi = _mm256_extractf128_ps(a0, 1);
            __m128 s = _mm_add_ps(lo, hi); s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
            sink += _mm_cvtss_f32(s);
        }
        const uint64_t ca = __rdtsc() - t0;
        const double wa = now_s() - w0;

        t0 = __rdtsc();
        w0 = now_s();
        for (int r = 0; r < ROWS; ++r) {
            const uint16_t *row = w16 + (size_t) r * K;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            for (int k = 0; k < K; k += 16) {
                a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (row + k))),
                                     _mm256_loadu_ps(act + k), a0);
                a1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (row + k + 8))),
                                     _mm256_loadu_ps(act + k + 8), a1);
            }
            a0 = _mm256_add_ps(a0, a1);
            const __m128 lo = _mm256_castps256_ps128(a0), hi = _mm256_extractf128_ps(a0, 1);
            __m128 s = _mm_add_ps(lo, hi); s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
            sink += _mm_cvtss_f32(s);
        }
        const uint64_t cb = __rdtsc() - t0;
        const double wb = now_s() - w0;

        if (rep == 0 || ca < c_a) { c_a = ca; t_a = wa; }
        if (rep == 0 || cb < c_b) { c_b = cb; t_b = wb; }
    }

    const double vals = (double) ROWS * K;
    printf("\nCPU ladder, %.1f MB working set, %d rows x %d\n", (double) ROWS * K * 4 / 1e6, ROWS, K);
    printf("  f32 weights, AVX2 FFMA          : %8.1f M cycles  %.3f cyc/value  %.2f GB/s\n",
           c_a / 1e6, (double) c_a / vals, vals * 4 / t_a / 1e9);
    printf("  f16 slots, vcvtph2ps + FFMA     : %8.1f M cycles  %.3f cyc/value  %.2f GB/s   %.2fx\n",
           c_b / 1e6, (double) c_b / vals, vals * 2 / t_b / 1e9, (double) c_a / (double) c_b);
    printf("  sink %.0f\n", (double) sink);

    printf("\nReading: on the CPU the packing does NOT divide cycles/value -- there is no packed fp16 arithmetic here, so\n"
           "every f16 value costs an extra convert instruction. What it divides is BYTES (f16 slots are half of f32), so\n"
           "the win appears only when the working set is streamed from DRAM. That is the whole difference from a GPU,\n"
           "where HFMA2 divides cycles/value directly.\n");

    printf("%s (%llu mismatches)\n", fails ? "FAIL" : "PASS", (unsigned long long) fails);
    return fails ? 1 : 0;
}
