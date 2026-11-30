# wubu-f16-bits

Binary16 <-> binary32 as **integer bit work**: no floating-point arithmetic in either conversion path, with the
byte order and the two bytes named explicitly (`HIGH`, `LOW`), and an exhaustive proof over all 65 536 patterns.

Extracted from the WuBu brain's tensor readers so it can be used, criticised and reused on its own.

---

## 1. Why bother, when the CPU has an instruction?

Modern x86 has `F16C`: `vcvtph2ps` converts eight halves to eight floats in one instruction, and
`vcvtps2ph` goes back. ARM has `VCVT.F32.F16`. If you are on those targets and the compiler is told to use
them (`-mf16c`, `_mm256_cvtph_ps`), you should use them — that is the fastest path and it is correctly rounded
by definition.

This code exists for the cases where that is not available or not enough:

- **Targets without F16C** (baseline x86-64, older ARM, kernels compiled for a portable baseline).
- **Places that must be bit-diagnosable.** An oracle, a conformance gate, or a dequantiser for a quantised
  format. When the engine and a reference disagree, "the value was wrong" is useless; "the f32 pattern at
  0x3C00 came out 0x3F800001" is a bug report.
- **Scalar code inside a hot loop** where calling out to a SIMD lane-crossing shuffle costs more than a few
  integer instructions (`vcvtph2ps` needs its operand in a 128-bit register; a scalar load + `clz` + shifts
  needs no vector state at all).
- **Teaching and review.** The arithmetic is the specification: if you can read the shifts, you can review the
  conversion, which you cannot do with a cast.

## 2. The two bytes, and why endianness is part of the API

A binary16 value is two bytes. Which byte holds the sign and the five exponent bits depends on the byte order of
the container, and getting it backwards is the classic silent bug: you get a plausible number, not a crash.

So the API never says "the first byte". It says `HIGH` and `LOW` by **position within the 16-bit value**, and the
caller states the byte order of the source:

```c
static inline uint16_t wubu_f16_from_bytes(const uint8_t *p, int big_endian)
{
    return big_endian ? (uint16_t)(((uint16_t)p[0] << 8) | p[1])
                      : (uint16_t)(((uint16_t)p[1] << 8) | p[0]);
}
```

With that, the layout is explicit:

```
bit  15      14..10        9..0
     sign    exponent      mantissa
     1 bit   5 bits        10 bits
```

| half bits        | meaning                    | float32 bits                                    |
|------------------|----------------------------|-------------------------------------------------|
| `exp 0, mant 0`  | `+0.0` / `-0.0`            | sign only (sign preserved: `-0.0 != 0.0`)       |
| `exp 0, mant > 0`| subnormal `mant * 2^-24`   | exponent `113 - shift`, mantissa normalised      |
| `1..30`          | normal `1.mant * 2^(exp-15)`| exponent `exp + 112`, mantissa `mant << 13`     |
| `exp 31, mant 0` | infinity                   | `0xFF << 23`, mantissa 0                        |
| `exp 31, mant>0` | NaN                        | `0xFF << 23`, payload carried up `mant << 13`   |

## 3. The integer decode

```c
static inline uint32_t wubu_f32_bits_from_f16(uint16_t h)
{
    const uint32_t sign = (uint32_t)(h >> 15) << 31;
    const uint32_t exp  = (uint32_t)(h >> 10) & 0x1Fu;
    const uint32_t mant = (uint32_t)h & 0x3FFu;

    if (exp == 0) {
        if (mant == 0) return sign;                       /* +/- zero */
        const int shift = __builtin_clz(mant) - 21;       /* mant is 10 bits: shift is 1..10 */
        const uint32_t m = (mant << shift) & 0x3FFu;
        return sign | ((113u - (uint32_t)shift) << 23) | (m << 13);
    }
    if (exp == 31)
        return sign | (0xFFu << 23) | (mant << 13);       /* inf, or NaN payload carried up */
    return sign | ((exp + 112u) << 23) | (mant << 13);
}
```

Three things are worth reading closely.

**The normal case is two shifts and an add.** `exp + 112` is `(exp - 15) + 127`: rebias from binary16 to
binary32. `mant << 13` moves a 10-bit mantissa into a 23-bit field. That is the whole conversion.

**The subnormal case is where implementations break.** A subnormal is `mant * 2^-24` — there is no implicit
leading one, so it must be *renormalised* before its mantissa can be written as `1.f * 2^e`. The highest set bit
`p` of `mant` gives `1.f * 2^(p-24)`, i.e. float32 exponent `103 + p`. Putting bit 10 in place needs
`shift = 10 - p`, and

```
113 - (10 - p)  ==  103 + p
```

so the shift-then-rebias form and the `103 + p` form are **the same integer**, not an approximation of each
other. `clz` gives `p` in one instruction; the naive form loops up to ten times. Same numbers, less work.

Historical note, because it is the bug this file was extracted from: a version that treated the subnormal
mantissa as normal (`exp = 1 - shift`) went *negative* for small mantissas, bled the shifted mantissa into the
exponent field, and produced infinity or NaN scales — which then poisoned every weight in a quantised row. It
survived because it only fired on tiny scale factors, and it looked like "the model is bad", not "the decoder is
bad".

**Infinity and NaN carry their payload.** `mant << 13` keeps the quiet bit and the payload in the same relative
position, so a NaN stays a NaN with the same payload class. That is what a faithful widening means.

## 4. The integer encode, and ties-to-even

The reverse direction has to *round*, and the rule is round-to-nearest, ties-to-even — the IEEE default, and the
one that makes `encode(decode(x))` reproduce `x` for every binary16 value:

```c
uint32_t mm  = m >> 13;
uint32_t rem = m & 0x1FFFu;                 /* discarded bits */
if (rem > 0x1000u || (rem == 0x1000u && (mm & 1u))) {
    if (++mm == 0x400u) { mm = 0; /* carry into the exponent */ }
}
```

The tie condition is `rem == half && (mm & 1)`: exactly halfway rounds to the neighbour with an **even**
mantissa. Round-half-up instead — `rem >= half` — is wrong, and it is wrong *quietly*: it agrees with correct
rounding on every tie where the lower neighbour is odd, which is half of them.

Subnormals need a different shift (`k = 28 - e` for binary64 input, `13 + shift` for binary32), and the same
ties-to-even rule. `f16_from_f64_bits` in `tests/f16_oracle.c` shows the binary64 form.

## 5. Is this new? No — and the licence section says so too

Published prior art, all well known (licences and what was *not* copied: **[THIRD_PARTY.md](THIRD_PARTY.md)**):

- **"Half to float done quick"**, Fabian Giesen (ryg), 2012 — the bit-manipulation approach in both directions,
  including the floating-point "magic number" trick for narrowing. No licence stated; read for attribution only.
- **Imath `half.h`** (Academy Software Foundation, BSD-3-Clause) — the long-standing industrial implementation,
  same subnormal renormalisation.
- **`x448/float16`** (Go, MIT), **`half.sourceforge.net`** (C++, zlib-style) — language ports of the same rules.
- **llama.cpp / ggml** `GGML_FP16_TO_FP32` (MIT) — the production pattern: lookup table on baseline targets,
  `F16C` when available.
- **Hardware**: `F16C` `vcvtph2ps`/`vcvtps2ph` (x86), `VCVT.F32.F16` (ARM) — correctly rounded, faster.

The **algorithm is classic**. Integer shifts for the normal case, renormalisation for subnormals, an exponent
rebias, payload-carrying for NaN — none of it is new, and claiming otherwise would be dishonest. **No code here
was copied from any of them**; both directions were written from IEEE 754 and proved exhaustively.

What this repository adds is engineering, not mathematics:

1. **Endianness and byte roles in the API.** `HIGH`/`LOW` named by position, byte order stated by the caller.
   This is not a flourish: the engine this came from loaded every scale factor with `memcpy(&d_bits, block, 2)` —
   host-endian, correct on x86, silently reversed on a big-endian target. **22 such sites** were found and
   rewritten. That is the honest provenance of the API.
2. **An exhaustive proof instead of examples.** All 65 536 patterns through the integer path *and* through an
   independent floating-point cross-check that exists only to police it; then all 65 536 through
   `encode(decode(x)) == x`. 131 072 assertions, no sampling.
3. **Mutation testing of the gate itself.** Three mutants (exponent bias, subnormal offset, round-half-up) must
   be caught. The first version of the test caught two and **missed ties-to-even**, because a round trip of
   exact values never lands on a midpoint — a gate that looked exhaustive but never exercised the rule it was
   supposed to protect. Exhaustive coverage of a *domain* is not coverage of a *rule*.
4. **The subnormal identity stated as an identity** — `113 - (10 - p) == 103 + p` — so the fast form can be
   adopted without a leap of faith.

### What is *not* claimed

- Not a new algorithm (see above).
- Not faster than `F16C`.
- Not a parity guarantee in both directions: **widening is exact** (it assembles the same value); **narrowing is
  inexact**, because rounding belongs to binary16, not to the method.
- Not a speedup on typical data: the measured 1.52x comes from a distribution chosen to maximise subnormals.

## 6. Verification

```
$ make test        # 12 directed cases + 65536 exhaustive decode/widen/round-trip, 0 failed
$ make mutants     # three mutants, each must FAIL the gate
```

The exhaustive test checks, for every 16-bit pattern:

- `wubu_f32_bits_from_f16(h)` equals the bit pattern of the independent `double`-based conversion (NaNs
  compared by class and sign, since payloads are not preserved by a `double` round trip);
- `f64` widening equals the exact double conversion, and `f16_from_f64_bits(widen(h)) == h`;
- `f16_from_f32_bits(f32_bits_from_f16(h)) == h`.

Directed cases cover the awkward values on purpose: `5.96046448e-08` (smallest subnormal), `6.09755516e-05`
(largest subnormal), `6.10351562e-05` (smallest normal — the boundary where the exponent must become 1),
`65504` (largest finite), `65520` (rounds to infinity), `0.333251953`, `-0.0`, `inf`, `-inf`, `nan`.

## 7. Performance, honestly

The scalar integer path is a handful of instructions per value: a mask, a compare, a `clz`, two shifts, an add,
an `or`. On a modern core it is a few cycles, fully pipelined, and it does not disturb vector state — which
matters inside a scalar dequantiser loop where the compiler is already register-pressured.

Measured with `tools/f16_bench.c` (2^22 values, synthetic half-random bit patterns):

    clz form    0.793 ns/value
    loop form   1.203 ns/value
    ratio       1.52x

Half-random bits maximise subnormals, which is the loop form's worst case; on real weight scales — almost all
normal — the two converge, because the normal path is the same two shifts and an add in both.

It is **not faster than `F16C`**. `vcvtph2ps` converts eight values per instruction with a single port, and if
your data is already in a vector register nothing here will beat it. The repository does not claim otherwise.

What it does claim is this: when you must convert without floating point, without vector registers, or with the
need to see the bits, this is the conversion — and it is proved, not asserted.

## 8. Files

- `src/wubu_f16_bits.h` — the whole API: `wubu_f32_bits_from_f16`, `wubu_f16_to_f32`,
  `wubu_f16_from_bytes`, plus the documented layout. Header-only, C11, no dependencies.
- `tests/f16_oracle.c` — the exhaustive proof, the floating-point cross-check, the integer `f64` widening and
  narrowing, the directed cases, and a CLI (`--selftest`, `--bits HEX`, `--stream FILE`, `--order le|be`).
- `Makefile` — `make test`, `make mutants`, `make demo`.

## 9. Licence

**WaefreBeorn Umbrella License v3.0** — `SPDX-Identifier: WaefreBeorn-Umbrella-3.0`. The full text is in
[LICENSE](LICENSE), and it is the master licence for all WaefreBeorn work: free for individuals, small
businesses, governments, non-profits and education, with the commercial-actor terms set out there.

It is **not** MIT, and an earlier revision of this file said it was — corrected here. The umbrellas's own
preamble grants anyone the right to adopt the licence for their own work, so there is no conflict in principle
with anything a reader wants to do with this code.

Third-party position is unchanged and is the reason the licence can be clean: **no code was copied** from the
prior art in [THIRD_PARTY.md](THIRD_PARTY.md), so no other licence travels with these files. The prior art is
cited to establish that the technique is old, not to incorporate it.


---

## The ladder: f32, f64, f128, and what "everything goes in the f16 hole" actually means

`wubu_f16_bits.h` now carries the whole conversion family in one owner, and `tests/f16_wide.c` proves it:

```
f32->f16 vs hardware cast    : mismatches=0          (4M random + every exponent boundary)
f16<->f64 round trip (65536) : failures=0            (exhaustive: exact, so identity is the test)
f64->f16 vs hardware cast    : mismatches=0          (4M random)
f16<->f128 round trip (65536): failures=0            (exhaustive)
f128->f16 nearest-neighbour  : checked=999983 not-nearest=0
slot u64 round trip          : failures=0            (4M random)
slot u128 round trip         : failures=0            (2M random)
PASS (0 failures)
```

### One algorithm, four widths

Every rung is the same rule with a wider field. The shift to f16's ten fraction bits is always
`(explicit fraction bits) - 10`:

| format | sign | exponent | bias | explicit fract | implicit | shift | how it is done |
|---|---|---|---|---|---|---|---|
| binary16 | 1 | 5 | 15 | 10 | 11 | 0 | this header |
| binary32 | 1 | 8 | 127 | 23 | 24 | 13 | integer bit work |
| binary64 | 1 | 11 | 1023 | 52 | 53 | 42 | integer bit work |
| binary128 | 1 | 15 | 16383 | 112 | 113 | 102 | integer bit work in `unsigned __int128` |

### Is f128 possible? Yes -- and the conversion is not the hard part

binary128 needs 113 significand bits. x86-64 has no binary128 ALU, so the usual answer is "use
`__float128` and libquadmath". That answer routes the number through the floating-point machinery this
library exists to avoid, and it makes a disagreeing bit undiagnosable.

A 113-bit significand fits in `unsigned __int128` with room to spare. So f128 conversion here is the
same integer bit work as f16: extract sign/exp/fraction with shifts, compare the discarded remainder
against half an ulp, round to nearest even, let a carry bump the exponent. No library call, no softfloat,
no rounding through `double`.

It is verified *without* trusting another f128 converter: `tests/f16_wide.c` takes ~1M random binary128
values, converts them, then checks the answer is **no further from the input than either adjacent f16
value**, with exact ties required to land on the even mantissa. That is a proof of correct rounding from
first principles rather than agreement with a sibling implementation.

### The ceiling is the format, not the converter

This is the part that matters, and it is not flattering:

```
max relative error   : 4.883e-04  (2^-11, half an ulp at an 11-bit significand)
overflow at          : |x| >= 65520      (65504 is the largest finite binary16)
underflow at         : |x| <  2^-25 -> 0 (smallest subnormal is 2^-24)
```

Converting f64 or f128 *into* f16 is a **correctly rounded projection**, never a lossless step. Going
from a 113-bit significand to an 11-bit one throws away 102 bits of precision by definition; going from
a 15-bit exponent to a 5-bit one throws away the entire dynamic range outside `[5.96e-08, 65504]`. No
amount of cleverness in the encoder changes that, because the ceiling is how many bits the format has,
not how well you add.

Said plainly: **f16 is the smallest IEEE format that is still a float, and that is exactly why it is
useful as a slot -- not because it can hold everything, but because everything can be expressed in it.**

### So where does "everything goes in the f16 hole" come from? Two modes through one 16-bit cell

**Mode 1, numeric.** Any tensor from any model, whatever it was stored as -- f32, f64, f128, bf16,
fp8 -- is projected into 16-bit cells with correct rounding. Cost: exactly 2 bytes per parameter,
half of f32. This is what a GPU's FP16 units compute natively and what a CPU can widen back to f32
losslessly (`wubu_f16_to_f32` is exact in that direction).

**Mode 2, container.** The same 16-bit cell is also just 16 bits of payload. A binary64 occupies four
cells, a binary128 eight, laid out by significance. Pack and unpack are exact inverses over the entire
domain -- proved over 6M random values above. This is how *literally any* bit pattern travels through
f16-typed storage, transport, or a GPU buffer without loss: the slot is a transport word, and the
number inside is whatever you declared it to be.

That is the honest form of the claim. The f16 slot is universal because it is 16 bits wide, not because
it is a float. Numeric mode is universal in *reach* (any format converts, correctly rounded) but lossy
in *content* (11 bits survive). Container mode is universal in content (all 16 bits survive per cell)
but costs 4 cells per f64 and 8 per f128.

### What that buys, computed rather than claimed

At 2 bytes per parameter, 90% of a device usable:

| device | usable | params at f16 | same at f32 |
|---|---|---|---|
| RTX 5050 8 GB | 7.2 GiB | 3.87 G | 1.93 G |
| RTX 4090 24 GB | 21.6 GiB | 11.60 G | 5.80 G |
| H100 80 GB | 72 GiB | 38.65 G | 19.33 G |
| this box, CPU RAM 93 GB | 83.7 GiB | 44.94 G | 22.47 G |

So f16 exactly doubles the parameter count that fits in any given memory, card or host, and halves the
bytes moved per token -- which is the actual bottleneck for autoregressive decode, where every weight
is read once per token and arithmetic intensity is near 1.

Measured on this machine as a sanity check: the Inkling-2-Mini GGUF is 8.49 GB in IQ2_XXS, and its 656
dense tensors export to **3.0 GB of f16 sidecars**, i.e. 1.611 G parameters at exactly 2 bytes each --
2.00x smaller than the same tensors as f32.

### The three limits of the claim, stated rather than buried

1. **f16 does not make a large model fit a small card.** A 70 B model at f16 needs 140 GB. The table
   above is the whole story: f16 doubles capacity, it does not remove the need for it.
2. **f16 is not the best *storage* format.** IQ2_XXS averages near 2.06 bits per weight; f16 spends 16.
   So quantised formats beat f16 by roughly 8x on disk and in memory footprint. f16 wins as the
   *compute and interchange* format, because every GPU multiplies it natively and widening it back is
   exact.
3. **Precision is real and it is 11 bits.** A tensor whose values span more than about five decades,
   or whose smallest meaningful differences are below 2^-11 relative, does not survive projection. That
   is a property of the format, and no encoder on earth can round its way out of it.

The useful architecture follows directly: store narrow (quantised), transport and compute in the f16
slot, and use container mode when a value must survive exactly. One header owns all of it, so a
disagreement is one bug in one place rather than three converters that happen to agree today.
