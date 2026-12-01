/* f16_f32_exhaustive.c -- prove the fast encoder equals the careful one over EVERY f32 pattern, then measure it.
 *
 * 2^32 inputs is 4.29 billion cases, which is slow for a unit test and trivial for a gate that runs on purpose:
 *
 *   make exhaustive-f32
 *
 * Equality here is exact bit equality, including the NaN payload rule and the subnormal boundary, because both
 * functions make the same promise and differ only in how the rounding is expressed. Sampling would miss exactly the
 * cases that matter -- the ties (where ties-to-even differs from round-half-up) and the carry out of the mantissa
 * (where the exponent bump lives) -- so there is no sampling.
 *
 * Build: cc -O3 -std=c11 -march=native -fopenmp -I src -o tests/f16_f32_exhaustive tests/f16_f32_exhaustive.c -lm
 */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include "wubu_f16_bits.h"

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double) t.tv_sec + 1e-9 * (double) t.tv_nsec;
}

int main(void)
{
    /* ---- equality over all 2^32 ---- */
    uint64_t mism = 0;
#if defined(_OPENMP)
    #pragma omp parallel for reduction(+:mism) schedule(static)
#endif
    for (int64_t i = 0; i < (int64_t) 4294967296LL; ++i) {
        const uint32_t f = (uint32_t) i;
        if (wubu_f16_bits_from_f32_fast(f) != wubu_f16_bits_from_f32(f)) ++mism;
    }
    printf("equality over all 2^32 f32 patterns: mismatches=%llu\n", (unsigned long long) mism);

    /* ---- throughput, on TWO distributions, because the first number was a trap ----
     * Uniform random BIT PATTERNS are almost all outside f16's exponent range (only e in [113,142] is normal, so
     * ~12% of patterns take the fast path and the guard mispredicts everywhere) -- that measured the guard, not the
     * encoder, and showed the fast form as 0.85x. Real weights are all in range. Both are reported. */
    enum { N = 1 << 27 };
    static uint32_t patt[N], real[N];
    for (int i = 0; i < N; ++i) patt[i] = (uint32_t) (i * 2654435761u);
    unsigned st = 12345;
    for (int i = 0; i < N; ++i) {
        st = st * 1664525u + 1013904223u;
        const float v = (float) (st >> 8) / (float) (1u << 24) - 1.0f;   /* weights in [-1,1]: all normal in f16 */
        memcpy(&real[i], &v, 4);
    }
    volatile uint32_t sink = 0;

    const char *names[2] = { "uniform bit patterns (12% in range)", "weights in [-1,1] (all in range)" };
    const uint32_t *sets[2] = { patt, real };
    for (int d = 0; d < 2; ++d) {
        double best_careful = 1e9, best_fast = 1e9;
        for (int pass = 0; pass < 3; ++pass) {
            double t0 = now();
            uint32_t acc = 0;
            for (int i = 0; i < N; ++i) acc += wubu_f16_bits_from_f32(sets[d][i]);
            double dt = now() - t0; if (dt < best_careful) best_careful = dt;
            sink += acc;

            t0 = now();
            acc = 0;
            for (int i = 0; i < N; ++i) acc += wubu_f16_bits_from_f32_fast(sets[d][i]);
            dt = now() - t0; if (dt < best_fast) best_fast = dt;
            sink += acc;
        }
        printf("%-36s careful %.3f  branchless %.3f ns/value   %.2fx\n",
               names[d], best_careful / N * 1e9, best_fast / N * 1e9, best_careful / best_fast);
    }
    printf("sink %u\n", (unsigned) sink);

    printf("%s (%llu mismatches)\n", mism ? "FAIL" : "PASS", (unsigned long long) mism);
    return mism ? 1 : 0;
}
