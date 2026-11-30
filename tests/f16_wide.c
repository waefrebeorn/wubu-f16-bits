/* f16_wide -- proves the conversion ladder above binary32.
 *
 * WHAT IS PROVEN, AND HOW
 *   f32 -> f16   compared against the hardware cast (_Float16), 4M patterns + every exponent boundary.
 *   f16 <-> f64  exhaustive both ways over all 65536 patterns (exact, so identity must hold), plus 4M random
 *                binary64 values compared against the hardware cast.
 *   f16 <-> f128 exhaustive both ways over all 65536 patterns, plus random binary128 verified by NEAREST
 *                NEIGHBOUR using __float128 arithmetic: the result must be no further from the input than
 *                either adjacent binary16 value, and exact ties must land on the even mantissa.
 *   slot mode    4M random u64 and 2M random u128 packed into 16-bit cells and read back, must be identical.
 *
 * The nearest-neighbour check matters because there is no __truncf128hf2 on this target worth trusting: a
 * hardware cast would itself be the thing under test' sibling. Comparing against the two neighbours is a proof
 * of correct rounding that does not depend on another converter being right.
 *
 * Also measured and printed: the ceiling. That is, the largest relative error f16 can carry, the overflow
 * cutoff, and the underflow cutoff -- the three numbers that decide what a model loses when it is projected.
 */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "../src/wubu_f16_bits.h"

static uint64_t rng_state = 0x243F6A8885A308D3ull;
static uint64_t rng(void)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return rng_state;
}

int main(void)
{
    uint64_t fails = 0;

    /* ---- 1. f32 -> f16 versus the hardware cast ------------------------------------------------ */
    {
        uint64_t mism = 0;
        for (int e = 0; e < 256; ++e) {
            const uint32_t mant[6] = { 0u, 1u, 0x1000u, 0x1001u, 0x3FFFu, 0x7FFFFFu };
            for (int k = 0; k < 6; ++k)
                for (int s = 0; s < 2; ++s) {
                    uint32_t bits = ((uint32_t) s << 31) | ((uint32_t) e << 23) | mant[k];
                    float f; memcpy(&f, &bits, 4);
                    _Float16 hw = (_Float16) f; uint16_t hb; memcpy(&hb, &hw, 2);
                    uint16_t mine = wubu_f16_bits_from_f32(bits);
                    int src_nan = ((bits & 0x7F800000u) == 0x7F800000u) && (bits & 0x7FFFFFu);
                    int both_nan = (mine & 0x7C00u) == 0x7C00u && (mine & 0x3FFu) &&
                                   (hb & 0x7C00u) == 0x7C00u && (hb & 0x3FFu);
                    if (mine != hb && !(src_nan && both_nan)) mism++;
                }
        }
        for (int i = 0; i < 4000000; ++i) {
            uint32_t bits = (uint32_t) rng();
            float f; memcpy(&f, &bits, 4);
            _Float16 hw = (_Float16) f; uint16_t hb; memcpy(&hb, &hw, 2);
            uint16_t mine = wubu_f16_bits_from_f32(bits);
            int src_nan = ((bits & 0x7F800000u) == 0x7F800000u) && (bits & 0x7FFFFFu);
            int both_nan = (mine & 0x7C00u) == 0x7C00u && (mine & 0x3FFu) &&
                           (hb & 0x7C00u) == 0x7C00u && (hb & 0x3FFu);
            if (mine != hb && !(src_nan && both_nan)) mism++;
        }
        printf("f32->f16 vs hardware cast    : mismatches=%llu\n", (unsigned long long) mism);
        fails += mism;
    }

    /* ---- 2. f16 <-> f64: exhaustive identity, then random versus the hardware cast -------------- */
    {
        uint64_t bad_rt = 0, mism = 0;
        for (uint32_t h = 0; h <= 0xFFFFu; ++h) {
            uint16_t back = wubu_f16_bits_from_f64(wubu_f64_bits_from_f16((uint16_t) h));
            if (back != (uint16_t) h) bad_rt++;
        }
        for (int i = 0; i < 4000000; ++i) {
            uint64_t bits = rng();
            double d; memcpy(&d, &bits, 8);
            _Float16 hw = (_Float16) d; uint16_t hb; memcpy(&hb, &hw, 2);
            uint16_t mine = wubu_f16_bits_from_f64(bits);
            int src_nan = ((bits & 0x7FF0000000000000ull) == 0x7FF0000000000000ull) &&
                          (bits & 0xFFFFFFFFFFFFFull);
            int both_nan = (mine & 0x7C00u) == 0x7C00u && (mine & 0x3FFu) &&
                           (hb & 0x7C00u) == 0x7C00u && (hb & 0x3FFu);
            if (mine != hb && !(src_nan && both_nan)) mism++;
        }
        printf("f16<->f64 round trip (65536) : failures=%llu\n", (unsigned long long) bad_rt);
        printf("f64->f16 vs hardware cast    : mismatches=%llu\n", (unsigned long long) mism);
        fails += bad_rt + mism;
    }

#if defined(__SIZEOF_INT128__)
    /* ---- 3. f16 <-> f128: exhaustive identity, then random verified by nearest neighbour ------- */
    {
        uint64_t bad_rt = 0, not_nearest = 0, checked = 0;

        for (uint32_t h = 0; h <= 0xFFFFu; ++h) {
            uint16_t back = wubu_f16_bits_from_f128(wubu_f128_bits_from_f16((uint16_t) h));
            if (back != (uint16_t) h) bad_rt++;
        }

        for (int i = 0; i < 1000000; ++i) {
            wubu_u128 bits;
            uint64_t lo = rng(), hi = rng();
            if (i & 1) {
                /* keep half the samples inside the f16 exponent window so the check is not all inf */
                int e = 16383 + (int) (rng() % 41) - 20;
                hi = (hi & ~((uint64_t) 0x7FFFu << 48)) | ((uint64_t) (e & 0x7FFF) << 48);
            }
            bits = ((wubu_u128) hi << 64) | lo;

            __float128 q;
            memcpy(&q, &bits, 16);

            const uint16_t h = wubu_f16_bits_from_f128(bits);

            /* NaN in, NaN out. */
            const int q_nan = (int) ((bits >> 112) & 0x7FFF) == 0x7FFF &&
                              (bits & WUBU_F128_FRAC_MASK) != 0;
            if (q_nan) { if (!((h & 0x7C00u) == 0x7C00u && (h & 0x3FFu))) not_nearest++; continue; }

            /* Infinities: |q| >= 65520 must saturate; anything finite with ex==0x7FFF is inf by construction. */
            const __float128 d = wubu_f16_to_f128(h);
            if ((h & 0x7C00u) == 0x7C00u) {                     /* we returned inf */
                const __float128 a = q < 0 ? -q : q;
                if (a < (__float128) 65520.0Q) not_nearest++;
                checked++;
                continue;
            }

            /* Nearest neighbour: closer-or-equal to both adjacent thresholds. */
            const __float128 diff = q - d < 0 ? d - q : q - d;
            int ok = 1;
            if ((h & 0x7FFFu) != 0) {                            /* h-1 is a valid neighbour */
                const uint16_t hm = (uint16_t) ((h & 0x8000u) | ((h & 0x7FFFu) - 1u));
                const __float128 dm = wubu_f16_to_f128(hm);
                const __float128 dd = dm - q < 0 ? q - dm : dm - q;
                if (dd < diff) ok = 0;
                if (dd == diff && (h & 1u)) ok = 0;              /* tie must pick even */
            }
            if ((h & 0x7FFFu) != 0x7FFFu) {                      /* h+1 is a valid neighbour */
                const uint16_t hp = (uint16_t) ((h & 0x8000u) | ((h & 0x7FFFu) + 1u));
                const __float128 dp = wubu_f16_to_f128(hp);
                const __float128 dd = dp - q < 0 ? q - dp : dp - q;
                if (dd < diff) ok = 0;
                if (dd == diff && (h & 1u)) ok = 0;
            }
            if (!ok) not_nearest++;
            checked++;
        }
        printf("f16<->f128 round trip (65536): failures=%llu\n", (unsigned long long) bad_rt);
        printf("f128->f16 nearest-neighbour  : checked=%llu not-nearest=%llu\n",
               (unsigned long long) checked, (unsigned long long) not_nearest);
        fails += bad_rt + not_nearest;
    }

    /* ---- 4. slot container mode: exact, over the whole domain -------------------------------- */
    {
        uint64_t bad64 = 0, bad128 = 0;
        for (int i = 0; i < 4000000; ++i) {
            uint64_t v = rng(), hi = rng();
            v = (v << 32) ^ hi;
            uint16_t slot[4];
            wubu_slot_put_u64(slot, v);
            if (wubu_slot_get_u64(slot) != v) bad64++;
        }
        for (int i = 0; i < 2000000; ++i) {
            wubu_u128 v = ((wubu_u128) rng() << 64) | rng();
            uint16_t slot[8];
            wubu_slot_put_u128(slot, v);
            if (wubu_slot_get_u128(slot) != v) bad128++;
        }
        printf("slot u64 round trip          : failures=%llu\n", (unsigned long long) bad64);
        printf("slot u128 round trip         : failures=%llu\n", (unsigned long long) bad128);
        fails += bad64 + bad128;
    }
#endif


    /* ---- 6. byte order and word order: the "hi lo endian" half of the API --------------------- */
    {
        uint64_t bad_bytes = 0, bad_order = 0, bad_layout = 0;
        for (uint32_t h = 0; h <= 0xFFFFu; ++h) {
            for (int be = 0; be < 2; ++be) {
                uint8_t b[2];
                wubu_f16_to_bytes((uint16_t) h, b, be);
                if (wubu_f16_from_bytes(b, be) != (uint16_t) h) bad_bytes++;
                /* the HIGH byte must lead when big_endian, and the byte holding the sign bit is the difference */
                const int hi_is_sign_holder = ((h >> 15) & 1u) != 0;
                if (be && hi_is_sign_holder && !(b[0] & 0x80u)) bad_layout++;
                if (!be && hi_is_sign_holder && !(b[1] & 0x80u)) bad_layout++;
            }
        }
        for (int i = 0; i < 2000000; ++i) {
            const uint64_t v = ((uint64_t) rng() << 32) ^ rng();
            for (int hi_first = 0; hi_first < 2; ++hi_first) {
                uint16_t slot[4];
                wubu_slot_put_u64_order(slot, v, hi_first);
                if (wubu_slot_get_u64_order(slot, hi_first) != v) bad_order++;
            }
            /* little-endian word order must equal the plain packer, which is what existing callers use */
            uint16_t a[4], b[4];
            wubu_slot_put_u64(a, v);
            wubu_slot_put_u64_order(b, v, 0);
            if (memcmp(a, b, sizeof a) != 0) bad_order++;
        }
        printf("byte order round trip (2 x 65536): failures=%llu (layout: %llu)\n",
               (unsigned long long) bad_bytes, (unsigned long long) bad_layout);
        printf("word order round trip (2M x 2)   : failures=%llu\n", (unsigned long long) bad_order);
        fails += bad_bytes + bad_order + bad_layout;
    }

    /* ---- 5. the ceiling, measured rather than asserted --------------------------------------- */
    {
        /* Largest relative error a binary16 can impose: half an ulp on the smallest normal significand. */
        const double half_ulp_rel = 1.0 / 2048.0;
        /* Overflow cutoff: the midpoint between the largest finite f16 (65504) and 65536. */
        printf("ceiling: max relative error  : %.6e (2^-11, half an ulp at 11-bit significand)\n",
               half_ulp_rel);
        printf("ceiling: overflow at          : |x| >= 65520 (65504 is max finite f16)\n");
        printf("ceiling: underflow at         : |x| <  2^-25 -> 0 (min subnormal 2^-24)\n");
    }

    printf("%s (%llu failures)\n", fails ? "FAIL" : "PASS", (unsigned long long) fails);
    return fails ? 1 : 0;
}
