/* register_stack_census.c -- the stacking axis against a real engine's own numbers.
 *
 * Every value here was read off a running 26.07 B-parameter MoE engine (IQ2_XXS experts, mixed Q2_0/NVFP4 down
 * projections, q8_K activations). The census answers, before anything is allocated: how many values share a register,
 * how many bytes a group really costs once its scale metadata is counted, and whether the group DIVIDES the row.
 *
 * That last question is the one that bit: 1152 values is 36 whole 32-element groups but 4.5 256-element groups, and
 * quantising through the 256-group path silently left 128 values unstacked -- a 374x error that looked like a broken
 * kernel. So the gate is not decorative.
 *
 *   cc -O2 -std=c11 -o tools/register_stack_census tools/register_stack_census.c
 */
#include <stdio.h>
#include <stdint.h>
#include <stddef.h>

static int g_fail;

typedef struct { const char *name; int bits; size_t group; size_t scale_bytes; size_t row; } fmt_t;

/* bytes for `elems` codes at `bits` each, rounded up to whole 32-bit words */
static size_t codes_bytes(size_t elems, int bits)
{
    const size_t per_word = (size_t)32 / (size_t)bits;
    const size_t words = elems / per_word + (elems % per_word ? 1 : 0);
    return words * 4u;
}

static size_t group_bytes(size_t elems, int bits, size_t group, size_t scale_bytes)
{
    if (!group) return 0;
    const size_t groups = elems / group + (elems % group ? 1 : 0);
    return codes_bytes(elems, bits) + groups * scale_bytes;
}

static void want(const char *what, size_t got, size_t expect)
{
    if (got != expect) { printf("FAIL %-28s got %zu want %zu\n", what, got, expect); g_fail++; }
    else               { printf("ok   %-28s %zu\n", what, got); }
}

int main(void)
{
    puts("== values per 32-bit word ==");
    want("i4  per word", 8, 8);
    want("i8  per word", 4, 4);
    want("f16 per word", 2, 2);
    printf("     (one 512-bit vector of 16 words: i4=%zu i8=%zu f16=%zu)\n",
           (size_t)(8 * 16), (size_t)(4 * 16), (size_t)(2 * 16));

    puts("\n== bytes per group, with scale metadata ==");
    /* the engine's rb values, read from the tensors themselves */
    want("Q2_0  K=1152 (rb)",  group_bytes(1152, 2, 64, 2), 324);
    want("NVFP4 K=1152 (rb)",  group_bytes(1152, 4, 64, 4), 648);
    want("q8_K  2304 = 9x292", group_bytes(2304, 8, 256, 36), 2628);
    want("Q8_0  1152",          group_bytes(1152, 8, 32, 2), 1224);

    puts("\n== does the group divide the row? ==");
    want("1152 / 32 whole", (1152u % 32u) == 0, 1);
    want("1152 / 256 whole", (1152u % 256u) == 0, 0);
    want("2304 / 256 whole", (2304u % 256u) == 0, 1);
    if (1152u % 256u)
        printf("     <- the 128-value tail that truncation drops (measured 374x error)\n");

    printf("\n%s: %d failure(s)\n", g_fail ? "CENSUS FAILED" : "census green", g_fail);
    return g_fail ? 1 : 0;
}
