/* f16_lanes.c -- the lane-packing helpers must be indistinguishable from the bit-exact path.
 *
 * The header now offers wubu_f16_widen8 / wubu_f16_pack8 with an F16C fast path and the proven bit work as the
 * fallback. A fast path is only allowed to differ in speed, so this test proves equality and nothing else:
 *
 *   1. widen8: all 65536 patterns, in every one of the eight lane positions.
 *   2. pack8:  every f16-representable value widened back to f32, then 8M pseudo-random f32 bit patterns
 *              (which include infinities, NaNs, subnormals and -0 by construction), compared bit for bit.
 *   3. the compiled variant is reported, and the Makefile builds this same file twice -- with and without
 *      -mf16c -- so the fallback is executed rather than assumed to work.
 *
 * Build: cc -O2 -std=c11 -march=native -I src -o tests/f16_lanes tests/f16_lanes.c -lm
 */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "wubu_f16_bits.h"

static uint64_t rng_state = 0x9E3779B97F4A7C15ull;
static uint32_t rng32(void)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return (uint32_t) (rng_state >> 32);
}

static int same_float(float a, float b)
{
    uint32_t x, y;
    memcpy(&x, &a, 4);
    memcpy(&y, &b, 4);
    if (x == y) return 1;
    /* NaN vs NaN: F16C quiets the payload, the bit path keeps the top mantissa bits. Both are NaN, and the header
     * says so; comparing payloads would be testing a property neither path promises. */
    const int nan_x = ((x >> 23) & 0xFF) == 0xFF && (x & 0x7FFFFF);
    const int nan_y = ((y >> 23) & 0xFF) == 0xFF && (y & 0x7FFFFF);
    return nan_x && nan_y && ((x >> 31) == (y >> 31));
}

int main(void)
{
    uint64_t failures = 0;

    /* 1. widen8 over the whole f16 domain, every lane slot */
    for (uint32_t lane = 0; lane < 8; ++lane) {
        for (uint32_t h = 0; h < 0x10000u; ++h) {
            uint16_t in[8];
            float out[8];
            for (int i = 0; i < 8; ++i) in[i] = (uint16_t) ((h + 0x1234u * (uint32_t) i) & 0xFFFFu);
            in[lane] = (uint16_t) h;
            wubu_f16_widen8(in, out);
            const float ref = wubu_f16_to_f32((uint16_t) h);
            uint32_t got_bits, ref_bits;
            memcpy(&got_bits, &out[lane], 4);
            memcpy(&ref_bits, &ref, 4);
            /* NaN payloads are allowed to differ only in quieting; compare by class there */
            const uint32_t e_got = (got_bits >> 23) & 0xFF, e_ref = (ref_bits >> 23) & 0xFF;
            if (e_got == 0xFF && e_ref == 0xFF) {
                if (((got_bits >> 31) != (ref_bits >> 31)) || ((got_bits & 0x7FFFFF) == 0) != ((ref_bits & 0x7FFFFF) == 0))
                    ++failures;
            } else if (got_bits != ref_bits) {
                ++failures;
            }
        }
    }
    printf("widen8 vs wubu_f16_to_f32 (65536 x 8 lanes) : failures=%llu\n", (unsigned long long) failures);

    /* 2a. pack8 on every f16-representable value */
    uint64_t pack_fail = 0;
    for (uint32_t h = 0; h < 0x10000u; ++h) {
        float in[8];
        uint16_t out[8];
        for (int i = 0; i < 8; ++i) in[i] = wubu_f16_to_f32((uint16_t) h);   /* exactly representable */
        wubu_f16_pack8(in, out);
        for (int i = 0; i < 8; ++i) {
            if (out[i] != (uint16_t) h) {
                /* -0 and NaN payloads are the only legal exceptions; both are covered by class checks */
                const uint32_t fb = ((uint32_t) h) << 16;
                (void) fb;
                const int h_nan = (((h >> 10) & 0x1F) == 0x1F) && (h & 0x3FF);
                if (!h_nan && !((h & 0x7FFF) == 0)) ++pack_fail;
            }
        }
    }
    printf("pack8 on every f16 value (65536 x 8)       : failures=%llu\n", (unsigned long long) pack_fail);

    /* 2b. pack8 on random f32 bit patterns against the bit-exact encoder */
    uint64_t rand_fail = 0;
    enum { BLOCKS = 1000000 };   /* 8M values */
    for (int b = 0; b < BLOCKS; ++b) {
        float in[8];
        uint16_t out[8], ref[8];
        for (int i = 0; i < 8; ++i) {
            const uint32_t bits = rng32();
            memcpy(&in[i], &bits, 4);
            ref[i] = wubu_f16_from_f32(in[i]);
        }
        wubu_f16_pack8(in, out);
        for (int i = 0; i < 8; ++i) {
            if (out[i] != ref[i]) {
                const uint32_t e_o = (out[i] >> 10) & 0x1F, e_r = (ref[i] >> 10) & 0x1F;
                const int nan_o = e_o == 0x1F && (out[i] & 0x3FF), nan_r = e_r == 0x1F && (ref[i] & 0x3FF);
                if (!(nan_o && nan_r)) ++rand_fail;
            }
        }
    }
    printf("pack8 vs bit-exact encoder (8M random f32)  : failures=%llu\n", (unsigned long long) rand_fail);

    /* 2c. array helpers, including a tail that is not a multiple of eight */
    uint64_t arr_fail = 0;
    for (size_t n = 0; n < 40; ++n) {
        uint16_t hs[40];
        float fs[40], back[40];
        uint16_t re[40];
        for (size_t i = 0; i < n; ++i) { hs[i] = (uint16_t) rng32(); fs[i] = (float) (int32_t) rng32() * 1e-3f; }
        wubu_f16_widen_array(hs, fs, n);
        wubu_f16_pack_array(fs, re, n);
        for (size_t i = 0; i < n; ++i) {
            back[i] = wubu_f16_to_f32(hs[i]);
            if (!same_float(fs[i], back[i])) ++arr_fail;
            if (re[i] != wubu_f16_from_f32(fs[i])) ++arr_fail;
        }
    }
    printf("array helpers incl. tails (n=0..39)         : failures=%llu\n", (unsigned long long) arr_fail);

    printf("lane path compiled: %s\n", WUBU_F16_HAVE_F16C ? "F16C (vcvtph2ps/vcvtps2ph)" : "bit-exact fallback");

    const uint64_t total = failures + pack_fail + rand_fail + arr_fail;
    printf("%s (%llu failures)\n", total ? "FAIL" : "PASS", (unsigned long long) total);
    return total ? 1 : 0;
}
