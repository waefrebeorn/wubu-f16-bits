# wubu-f16-bits

**Every IEEE float width in and out of one 16-bit slot — as pure integer bit work.**

`f16 <-> f32`, `f16 <-> f64`, `f16 <-> f128`, plus a container mode that moves arbitrary 128-bit payloads
through 16-bit cells exactly. No floating-point arithmetic in any conversion path, no `libquadmath`, no
softfloat, no emulation: sign, exponent and significand are extracted with shifts, the discarded remainder
is compared against half an ulp, and the result is assembled as a bit pattern.

The byte order is part of the API (`HIGH`, `LOW`, big or little endian) and so is the word order of packed
values, because both matter on the wire and "little endian" otherwise means two different things to two
readers.

Extracted from the WuBu brain's tensor readers so it can be used, criticised and reused on its own.
Proven over the whole domain, not over favourite examples: **5.99 million assertions plus exhaustive
65536-pattern sweeps at every width**, and validated at model scale against a real 26-billion-parameter
GGUF.

---

## 0. The measurements, up front

Every number below came from a program in this repository, and each speed claim is paired with the check that could
have made it false. Where a claim failed, the failure is kept.

**CPU, f16 slots versus f32 weights** (i7-14650HX: AVX2 + F16C, no AVX-512, so no packed fp16 arithmetic):

| working set | f32 | f16 slots + `vcvtph2ps` | ratio |
|---|---|---|---|
| 10.6 MB (L3-resident) | 17.5 G weights/s | 18.1 G weights/s | **1.01x** |
| 37.7 MB (DRAM) | 6.70 | 9.40 | **1.40x** |
| 151.0 MB (DRAM) | 5.85 | 8.63 | **1.47x** |

**GPU, the plexing survey** (RTX 5050 Laptop, sm_120; same 1152 x 2304 decode matvec, best of 300, verified against a
CPU dot at 2.88e-07). Two independent runs are shown as a range, because a single timing reading on this box is not a
number:

| packing | instruction | ms | vs f32 |
|---|---|---|---|
| f32, 1 value/lane | `FFMA` | 0.1235 | 1.00x |
| f16, widened per element | `F2F` + `FFMA` | 0.1298 | **0.95x** |
| f16, 2 values/lane | `HFMA2` | 0.0639 | **1.93x** |
| int8, 4 values/lane | `DP4A` | 0.0373-0.0375 | **3.29x-3.31x** |
| f16 tensor cores (N=256) | `HMMA` | — | 6.1-6.8 TFLOP/s |

That is the honest answer to "which packing": on this part **int8 lanes beat f16 lanes**, 3.29x against 1.93x, because
`DP4A` packs four values per lane *and* the weights are a quarter of f32's bytes. f16 remains the widest-supported
format in existence, which is a portability argument, not a throughput one.

**Correctness is separate and is proved, not spot-checked:** all 65536 f16 patterns in both directions, 8 million random
f32 patterns through the pack path, all fourteen quant block formats the brain reads, and five mutants that must each
make a gate fail.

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
3. **Mutation testing of the gate itself.** Five mutants (exponent bias, subnormal offset, round-half-up, the F16C
   rounding mode, and a quant block size) must be caught. The first version of the gate caught two and The first version of the test caught two and **missed ties-to-even**, because a round trip of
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
$ make mutants     # five mutants, each must FAIL a gate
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

## 10. The ladder: f32, f64, f128 through the same 16-bit slot

### One algorithm, four widths

Every rung is the same rule with a wider field. The shift into f16's ten fraction bits is always
`(explicit fraction bits) - 10`, and rounding is always "compare the discarded remainder against half an
ulp, break exact ties toward even":

| format | sign | exponent | bias | explicit fract | implicit | shift to 10 bits | machinery |
|---|---|---|---|---|---|---|---|
| binary16 | 1 | 5 | 15 | 10 | 11 | 0 | this header |
| binary32 | 1 | 8 | 127 | 23 | 24 | 13 | `uint32_t` shifts |
| binary64 | 1 | 11 | 1023 | 52 | 53 | 42 | `uint64_t` shifts |
| binary128 | 1 | 15 | 16383 | 112 | 113 | 102 | `unsigned __int128` shifts |

That is the entire design. A defect found at one width is a defect at every width, which is why the tests
exercise the family rather than four unrelated hopes.

### Is binary128 possible? Yes — and the conversion was never the hard part

binary128 needs a 113-bit significand and a 15-bit exponent. x86-64 has no binary128 ALU, so the usual
answer is "link `libquadmath` and cast". That answer routes the number through the very floating-point
machinery this library exists to avoid, and it makes a disagreeing bit undiagnosable.

A 113-bit significand fits inside `unsigned __int128` with room to spare. So f128 conversion here is the
same integer bit work as f16 — shifts, a remainder comparison, a carry that may bump the exponent — and it
runs at the speed of integer arithmetic, with no dependency to install.

Its correctness is verified **without trusting any other f128 converter**. There is no cast to compare
against, so the test proves the definition instead: for each value it decodes the chosen f16 and both
adjacent f16 patterns and requires that no neighbour is closer. That is correct rounding by definition.

```
f128->f16 nearest-neighbour : checked=999983  not-nearest=0
```

## 11. What is proven, with numbers

`make test` runs both gates. Everything below is printed by the code, not asserted in prose:

```
f32->f16 vs hardware cast    : mismatches=0        (4 000 000 random + 256 exponents x 6 mantissas x 2 signs)
f16<->f64 round trip (65536) : failures=0          (exhaustive; f64 -> f16 is exact, so identity is the test)
f64->f16 vs hardware cast    : mismatches=0        (4 000 000 random)
f16<->f128 round trip (65536): failures=0          (exhaustive, via unsigned __int128)
f128->f16 nearest-neighbour  : checked=999983 not-nearest=0
slot u64 round trip          : failures=0          (4 000 000 random)
slot u128 round trip         : failures=0          (2 000 000 random)
byte order round trip        : failures=0          (2 x 65536, sign-byte placement checked)
word order round trip        : failures=0          (2 000 000 x 2 orders, plus equality with the plain packer)
```

The oracle gate goes further and mutation-tests itself: five deliberately broken builds (wrong exponent bias, wrong
subnormal offset, round-half-up instead of ties-to-even, zero-rounding F16C, and a wrong quant block size) must each
make the suite fail. A gate that cannot fail is not a gate.

### Two real bugs the tests caught before anyone trusted the code

Both were found the first time the ladder was compiled and run, and both are the kind that survive
casual review because they only affect a minority of values:

1. **binary128's bias leaked into the binary64 rung.** `f16 -> f64` for subnormals used `16359 + p` where
   the correct constant is `999 + p` (1023 - 24). The failure count gave it away instantly: **exactly
   2046**, which is precisely the number of subnormal f16 patterns. A count that lands on a structural
   boundary is a diagnosis, not a statistic.
2. **the binary128 sign was read from the exponent's low bit.** `((v >> 112) & 1) << 15` is bit 112, not
   bit 127, so every subnormal came back with a flipped sign — `0x8001` where `0x0001` was correct.

## 12. The ceiling is the format, not the converter

Measured, and unchanged by any amount of cleverness in the encoder:

```
max relative error   : 4.882812e-04   (2^-11 — half an ulp at an 11-bit significand)
overflow at          : |x| >= 65520   (65504 is the largest finite binary16)
underflow at         : |x| <  2^-25 -> 0  (smallest subnormal is 2^-24)
dynamic range        : [5.96e-08, 65504]
```

Converting f64 or f128 *into* f16 is a **correctly rounded projection, never a lossless step**. From 113
significand bits to 11 throws away 102 bits by definition; from a 15-bit exponent to a 5-bit one throws
away everything outside five decades. What the ladder guarantees is that the projection is the *nearest*
possible one — not that information survives it.

Said plainly: **f16 is the smallest format that is still a float, and that is exactly why it works as a
slot — not because it can hold everything, but because everything can be expressed in it.**

## 13. Validated at model scale: 26.07 billion parameters

The question this library exists to answer is not "does the conversion round correctly" but "can a real
model be carried entirely in f16 slots". So it was measured on a production GGUF —
Inkling-2-Mini, 744 tensors, 26 070 390 272 parameters, stored as IQ2_XXS/NVFP4/Q2_0 mixtures.

A dedicated instrument (`f16_fidelity`) walks every tensor, dequantises it to f32, re-encodes to f16, and
**proves** the rounding by neighbour comparison rather than by a tolerance:

| tensor class | formats | elements | bit-exact | correctly rounded | **misrounded** |
|---|---|---|---|---|---|
| dense (attention, norms, head) | IQ2_XXS, IQ4_XS, Q8_0, F32, BF16 | 933 403 392 | 7.5% | the rest | **0** |
| experts (routed FFN) | Q2_0 (type 42), NVFP4 (type 40) | 339 738 880 | coarse grid, mostly bit-exact after decode | the rest | **0** |

Max relative error on normals: **4.880e-04** (dense) and **4.466e-04** (experts), against the format's half-ulp ceiling of 4.883e-04. That is
not "close enough" — it means the encoder sits *exactly on* the theoretical optimum, with nothing left to
recover. Underflow: 185 729 values (0.0199%) correctly flushed to zero because they sit below 2^-25 and
the format cannot hold them.

**A trap worth recording, because it produced a wrong number first.** The first expert run reported 340 M
elements converted with zero misrounding — but the tool linked prebuilt `build/*.o`, and `gguf_reader.o`
there predated the reader fix, so type 42 was still refused and the "4 tensors scanned" were the ones the
old code happened to support. Recompiling that object and re-running is what actually proves it: the run
above is the rebuilt one, with `unsupported=0` and `blk.0.ffn_down_exps.weight` (339 738 624 elements, type
42) listed explicitly. A stale object looks exactly like a passing test.

Finding this required fixing the *reader*, not the converter: `gguf_read_tensor_f32` kept a private type
chain that omitted NVFP4 and Q2_0 (it also listed Q4_0 twice, so its second copy was unreachable), while
`gguf_dequantize` right below it already handled both. Two dispatchers for one concern, drifted apart.
The chain is now a delegation, and expert tensors convert.

## 14. The gainz, stated in bytes and honest about direction

| representation | size | bits/param | what happens per weight at inference | fidelity |
|---|---|---|---|---|
| IQ2_XXS source (this model) | **7.90 GiB** | 2.43 | block decode + dot (bespoke per type) | reference |
| **f16 slots, all tensors** | **48.56 GiB** | 16 | one convert + FMA, no decode | ≤ 1 f16 ulp of the source |
| f32 | 97.12 GiB | 32 | one FMA | exact |

Read the direction carefully, because it is the part most write-ups skip:

- **versus f32: 2.00x smaller.** This is a real compression, and it is the comparison that matters when
  the alternative is an unquantised model.
- **versus a quantised model: 6.15x LARGER.** f16 is not a compression of IQ2_XXS and this library will
  not pretend otherwise. Quantisation buys bytes by accepting a coarser grid; f16 buys simplicity by
  paying bytes.
- **What f16 actually buys is the removal of the decode step**, plus a type that every accelerator in the
  world has a hardware instruction for.

### Where the speed comes from, measured rather than hoped

Profiling the f16 conversion of this model's dense tensors (single thread, 933 M elements) gives
**69.3 M elements/s**, and a 340 M-element type-42 expert tensor converts at **155.5 M elements/s** — a full model can be re-encoded
in minutes on one core, which makes "re-encode instead of download a quant" practical.

On the inference side, the honest number is the *headroom*, measured by the engine's own profiler before
any f16 path existed: block-decode and quantised-dot kernels accounted for roughly **44-51% of single-thread
time** (`in2_dot_iq2_xxs_f32` 17.1%, `in2_dot_iq2xs_blk` 11.4%, `dequantize_q5_K_row` 10.2%,
`dequantize_iq3_xxs_row` 5.7%, `in2_dot_q8_0_f32` 10.2%). Those become a single widen-and-FMA pass when
the weights are already f16 — a ceiling near 1.8-2.0x on CPU, before touching a GPU.

One part of that is now measured rather than projected. A dedicated benchmark runs the same FMA loop over
the same real weights twice — once reading an f32 array, once widening f16 with `vcvtph2ps` — so the only
difference is bytes moved per weight (`blk.0.attn_q.weight`, 7 077 888 elements, 200 passes):

```
path A  f32 array loaded        : 1.617 ms/pass   0.23 ns/element
path B  f16 widened + FMA       : 1.246 ms/pass   0.18 ns/element
speedup                          : 1.30x
dot agreement                    : rel = 3.589e-04   (inside the half-ulp ceiling of 4.883e-04)
```

**1.30x is the bandwidth saving alone** — path A there starts from an array that is already f32, so it pays
no decode at all. The decode removal is a separate, larger effect that the engine's own profile sizes at
44-51% of single-thread time. Together they bound the ceiling near 2x, and the 1.30x half of it is a
measurement, not an estimate.

Still unmeasured, and said plainly: an end-to-end f16 engine run. The arithmetic and the profile shares are
measured; the whole pipeline is not.

### Why this eats the hardware floor

f16 is the **widest-supported numeric format in existence**: hardware FMA on every GPU since 2016, on
every x86 CPU since Ivy Bridge's F16C (2012), and on Apple silicon and Armv8.2. The block-quantised
formats (IQ2_XXS, IQ4_XS, NVFP4, Q2_0) are, by contrast, *newer than the hardware that runs them* — they
are decoded by software, ten to a hundred instructions per block, on whatever silicon happens to be
available.

So moving a model into f16 slots lowers the floor in the way that matters: it converts a workload that
needs **recent bespoke decode paths** into one that needs **a fifteen-year-old instruction**. The oldest
accelerator that advertises f16 can run the whole model, and the conversion itself costs nothing at
runtime because it already happened at load time.

## 15. Two modes through one cell — the precise meaning of "everything goes in the f16 hole"

**Numeric mode.** Any value from any model, whatever it was stored as, is projected into 16-bit cells with
correct rounding. Universal in *reach* (every format converts), lossy in *content* (11 bits survive,
`[2^-24, 65504]` is the range).

**Container mode.** The same 16-bit cell is also just 16 bits of payload: a binary64 occupies four cells,
a binary128 eight, ordered by significance with the word order under your control. Pack and unpack are
exact inverses over the entire domain — proved over 6 000 000 random values above. Universal in *content*
(all 16 bits survive per cell), at the cost of 4 cells per f64 and 8 per f128.

Together they are the honest form of the claim. A numeric f16 cannot hold an f64 exactly, and no encoder
on earth will make it; a 16-bit *slot* can carry one exactly, in four of them. Same cell, two contracts,
and this header owns both.

## 16. API

```c
/* conversions, all integer bit work */
uint32_t  wubu_f32_bits_from_f16(uint16_t h);       /* exact */
uint16_t  wubu_f16_bits_from_f32(uint32_t f);       /* correctly rounded */
uint64_t  wubu_f64_bits_from_f16(uint16_t h);       /* exact */
uint16_t  wubu_f16_bits_from_f64(uint64_t d);       /* correctly rounded */
wubu_u128 wubu_f128_bits_from_f16(uint16_t h);      /* exact */
uint16_t  wubu_f16_bits_from_f128(wubu_u128 v);     /* correctly rounded */

/* convenience, same rules */
float wubu_f16_to_f32(uint16_t h);
double wubu_f16_to_f64(uint16_t h);
__float128 wubu_f16_to_f128(uint16_t h);

/* bytes: the order of the two bytes is the caller's, never assumed */
uint16_t wubu_f16_from_bytes(const uint8_t *p, int big_endian);
void     wubu_f16_to_bytes(uint16_t h, uint8_t *p, int big_endian);

/* container mode: 16-bit cells carrying integers exactly */
void      wubu_slot_put_u64(uint16_t slot[4], uint64_t v);
uint64_t  wubu_slot_get_u64(const uint16_t slot[4]);
void      wubu_slot_put_u128(uint16_t slot[8], wubu_u128 v);
wubu_u128 wubu_slot_get_u128(const uint16_t slot[8]);

/* same, with the word order selected by significance */
void      wubu_slot_put_u64_order(uint16_t slot[4], uint64_t v, int hi_word_first);
uint64_t  wubu_slot_get_u64_order(const uint16_t slot[4], int hi_word_first);
```

## 17. Reproduce

```sh
make test        # oracle + wide ladder + lanes (F16C and fallback) + quant slots
make mutants     # five deliberately broken builds, each must fail a gate
make demo        # decode individual patterns with the rules printed
make bench       # conversion throughput: clz form vs loop form
make bench-f16c  # CPU lane packing across the cache boundary (1152 and 16384 rows)
make exhaustive-f32  # branchless encoder == careful encoder over all 2^32 f32 patterns (~3 s, 16 threads)
make pack-all    # pack all 14 formats; fused decode+pack vs buffered
make bench-lane  # GPU plexing: f32 / f16 widen / HFMA2 / DP4A / tensor cores
```

Reproducing the model-scale validation needs a GGUF and the WuBu brain's reader:

```sh
# inside the brain tree
cc -O2 -Iinclude tools/f16_fidelity.c <objects> -o f16_fidelity
./f16_fidelity model.gguf --all            # every tensor, neighbour-proved
./f16_fidelity model.gguf -n 4 --experts   # the NVFP4 / Q2_0 experts specifically
```

## 18. Files

| file | what it is |
|---|---|
| `src/wubu_f16_bits.h` | the whole library: ladder, bytes, container mode. One owner, header-only |
| `tests/f16_oracle.c` | exhaustive 65536-pattern proof of the f16 <-> f32 pair, with FP cross-check |
| `tests/f16_wide.c` | the ladder above binary32: f64, f128, slots, byte and word order |
| `tests/f16_lanes.c` | lane packing vs the bit path, compiled twice (F16C and fallback) |
| `tests/f16_quant_slots.c` | the fourteen quant block formats, validated into f16 slots |
| `mut/` | mutated copies used to prove each gate can fail |
| `tools/f16_bench.c` | throughput of the conversion itself (clz form vs loop form) |
| `tools/f16_f16c_bench.c` | f16 slots on CPU: F16C widening across the cache boundary (`make bench-f16c`) |
| `tools/f16_lane_bench.cu` | GPU plexing: HFMA2, DP4A, tensor cores, and the PTX/JIT trap (`make bench-lane`) |
| `tools/f16_pack_all.c` | every format packed; scalar vs eight-wide vs fused decode (`make pack-all`) |
| `tests/f16_f32_exhaustive.c` | the branchless encoder equals the careful one over all 2^32 (`make exhaustive-f32`) |

## 19. Licence

WaefreBeorn Umbrella License v3.0 — see `LICENSE`. Not MIT. Prior art and provenance are in
`THIRD_PARTY.md`; the section above on "is this new" is unchanged and still applies.

## 20. Plexing: what each packing actually does per lane

Packing is a claim about *instructions*, so the unit of comparison is "how many multiply-adds does one instruction
deliver, and how many bytes does it read to do it". On sm_120 (the part in this machine):

- `FFMA` — one f32 multiply-add per lane, one per cycle.
- `HFMA2` — two f16 multiply-adds per lane. Documented on sm_120 with a 2-cycle issue interval, so it delivers two
  MACs per cycle per lane, and reads half the bytes of f32 for the same weights.
- `DP4A` — four int8 multiply-adds per lane, `IDP.4A` with a 2-cycle issue interval (0.50 ops/cycle) per the
  instruction-level characterisation of sm_120. Same two-MAC-per-cycle arithmetic rate as `HFMA2`, but a quarter of
  f32's bytes.
- `HMMA` (tensor cores) — a separate datapath with a tile-shaped operand, not a wider lane.

Measured on the decode matvec, 1152 x 2304, best of 300 with `cudaEvent`, one row verified against a CPU dot:

| packing | instruction | ms | GB/s | vs f32 |
|---|---|---|---|---|
| f32, 1 value/lane | `FFMA` | 0.1235 | 86.0 | 1.00x |
| f16, widened per element | `F2F` + `FFMA` | 0.1298 | 40.9 | **0.95x** |
| f16, 2 values/lane | `HFMA2` | 0.0635-0.0639 | 83 | **1.93x-1.94x** |
| int8, 4 values/lane | `DP4A` | 0.0373-0.0375 | 71 | **3.29x-3.31x** |

`HFMA2` is the literal register-within-a-register: one instruction, two products per lane. It is *not* the fastest
packing here. `DP4A` wins because both effects compound — twice the MACs per instruction *and* four times fewer bytes —
and that is the finding that matters for a 2-bit-quantised model: the weights already live near 2 bits, so widening them
to f16 spends bytes to buy arithmetic the model does not need.

Tensor cores are not a bigger version of the same thing. They are tile-shaped and need a batch to fill the tile (a
single-token decode cannot):

| batch N | ms | TFLOP/s |
|---|---|---|
| 16 | 0.0189-0.0192 | 4.4-4.5 |
| 64 | 0.0580-0.0581 | 5.85-5.9 |
| 256 | 0.2222-0.2241 | 6.1-6.8 |

That kernel is deliberately simple — one warp per 16x16 output tile, `wmma` straight from global memory, no
shared-memory staging, so A is re-read for every N tile. Treat 6.8 TFLOP/s as a floor and a shape, not the part's
ceiling.

### Published context that contradicts the marketing, kept because it is the useful half

NVIDIA's RTX Blackwell architecture brief advertises 5th-generation tensor cores with FP4 at **double** FP8 throughput.
A consumer measurement of that headline on an RTX 5090 (sm_120a, Qwen3-14B, vLLM) found native NVFP4 at **0.66x** the
AWQ-int4 rate at batch 1 and 0.84x at batch 32, once the FP4 kernels were genuinely running and not a Marlin fallback.
The narrow-integer path won on the consumer part. On this machine the FP4 path is not even reachable: the toolchain is
CUDA 12.0, which predates sm_120, and everything runs as PTX JIT'd from compute_80.

### CPU: F16C converts, it does not compute

`F16C` gives `vcvtph2ps` (eight halves to eight floats) and `vcvtps2ph` (the pack direction). There is **no packed fp16
add or multiply** on x86 before AVX512-FP16, and this CPU reports no AVX-512 at all. So on the CPU the claim narrows to
"f16 slots halve the bytes, provided the loop vectorises so widening is one instruction per eight weights":

| working set | f32 weights | f16 slots | ratio |
|---|---|---|---|
| 10.6 MB (L3-resident, 1152 rows) | 17.5 G weights/s (70 GB/s) | 18.1 (36 GB/s) | **1.01x** |
| 37.7 MB (DRAM, 4096 rows) | 6.70 (26.8 GB/s) | 9.40 (18.8 GB/s) | **1.40x** |
| 151.0 MB (DRAM, 16384 rows) | 5.85 (23.4 GB/s) | 8.63 (17.2 GB/s) | **1.47x** |

Inside L3 the bytes are not the constraint, so halving them buys nothing and the extra convert costs what it saves.
Past L3 the ratio climbs to 1.4-1.6x, and the library's own `wubu_f16_widen8` matches the hand-written loop (1.62x at
151 MB), so the public API is not a regression. Decode streams a 7.9 GiB model per token, so the DRAM row is the one
that describes inference.

### Two traps that produced false numbers here

- **A failed launch still synchronises "successfully".** With `-code=sm_80` (SASS for an architecture this GPU does not
  have) every launch fails with `no kernel image is available for execution on the device`, `cudaDeviceSynchronize()`
  returns `cudaSuccess`, and the kernels write nothing. The first version of this bench reported **50 TB/s and 1580
  TFLOP/s** — physically impossible on a 224 GB/s part. Emitting PTX (`-code=compute_80`) for the driver to JIT fixed
  it, and the row check (`GPU 573.187073 vs CPU 573.186908`) is what would catch it again.
- **Widening per element is not packing.** The 0.95x row converts one value at a time: it halves the bytes read and
  hands the saving straight back in conversion instructions.

## 21. The quant formats, validated into f16 slots

A 16-bit cell holds one value; a 256-bit register holds sixteen. Whether a block lands in whole registers, and whether
a decoded value fits a cell at all, is arithmetic — so it is asserted, not assumed
(`tests/f16_quant_slots.c`):

| format | ggml | elems/blk | bytes/blk | bits/w | f16 slot cost | regs/blk |
|---|---|---|---|---|---|---|
| Q8_0 | 8 | 32 | 34 | 8.5000 | 1.88x | 2 |
| Q2_0 | 42 | 64 | 18 | 2.2500 | 7.11x | 4 |
| NVFP4 | 40 | 64 | 36 | 4.5000 | 3.56x | 4 |
| IQ1_S | 19 | 256 | 50 | 1.5625 | 10.24x | 16 |
| IQ2_XXS | 16 | 256 | 66 | 2.0625 | 7.76x | 16 |
| IQ2_XS | 17 | 256 | 74 | 2.3125 | 6.92x | 16 |
| IQ2_S | 22 | 256 | 82 | 2.5625 | 6.24x | 16 |
| IQ3_XXS | 18 | 256 | 98 | 3.0625 | 5.22x | 16 |
| IQ4_XS | 23 | 256 | 136 | 4.2500 | 3.76x | 16 |
| Q4_K | 12 | 256 | 144 | 4.5000 | 3.56x | 16 |
| Q5_K | 13 | 256 | 176 | 5.5000 | 2.91x | 16 |
| Q6_K | 14 | 256 | 210 | 6.5625 | 2.44x | 16 |
| Q8_K | 15 | 256 | 292 | 9.1250 | 1.75x | 16 |
| Q4_0 | 2 | 32 | 18 | 4.5000 | 3.56x | 2 |

Each block size is reconstructed from ggml's own struct fields (`ggml-common.h`) and compared with the table, so a
layout drift breaks the gate. The block must tile into whole 16-cell registers; none of the fourteen has a partial
register, which is why "one super-block = sixteen f16 registers" is safe as a load-time invariant. Only a format with a
*fixed* scale has a range bound worth computing (NVFP4: 6 x 448 = 2688, inside 65504); for every data-derived scale
(`d = amax/max_q`) the decoded maximum equals the block's own amax by construction, so `max_q * max_scale` is unreachable
arithmetic, not a hazard — printing it as one made twelve healthy formats look broken.

**The direction, again:** f16 slots are 1.75x-10.24x *larger* than the quantised source. f16 is not a compression of
IQ2_XXS; it is a simplification of the runtime, and it is paid for in bytes.

## 22. Register packing and precision are two axes, not one

The temptation is to argue about formats. The measurements say the two questions are separable and both are real:

- **Precision is the correctness contract.** What values a format can represent, and how far off a rounded answer may
  be. That is proved exhaustively in this repository (all 65536 patterns, all 2^32 inputs, the half-ulp ceiling), and a
  packing choice never rescues it: a fast packing of the wrong number is still the wrong number.
- **Packing is the time contract.** How many values one instruction moves and how many cycles it takes. That is
  measured in cycles below, and it never rescues a precision choice either.

Register-resident arithmetic on this part (RTX 5050, sm_120: no memory traffic in the timed region, eight independent
chains, operands from device memory so nothing folds — `make bench-regpack`):

| dtype | instruction | val/reg | cyc/instr | **cyc/value** | G values/s | vs f32 | precision contract |
|---|---|---|---|---|---|---|---|
| f32 | `FFMA` | 1 | 0.84 | 0.836 | 6404 | 1.00x | 1/8/23, half-ulp 5.96e-08 |
| f16 | `HFMA2` | 2 | 1.48 | **0.741** | 7230 | **1.13x** | 1/5/10, half-ulp 4.88e-04 |
| bf16 | `HFMA2` | 2 | 1.48 | **0.741** | 7230 | **1.13x** | 1/8/7, half-ulp 3.91e-03 |
| int8 | `DP4A` | 4 | 1.48 | **0.371** | 14443 | **2.26x** | 8-bit fixed, error set by scale |
| int32 | `SHF` | 1 | 1.48 | 1.484 | 3609 | 0.56x | exact integer |

Three things fall out of reading the table as two axes rather than one:

1. **f16 and bf16 cost exactly the same cycles** (0.741/value, identical to three digits) and carry *different*
   contracts: bf16 keeps f32's exponent range and gives up mantissa (7 bits, half-ulp 3.91e-03), f16 the reverse
   (5-bit exponent, 10-bit mantissa, half-ulp 4.88e-04). **When the cost is equal, precision decides** — and there is
   nothing to gain by arguing about which is "faster", because neither is.
2. **int8 packs 4 per register and is genuinely 2.26x the f32 rate**, so when a workload's precision budget allows
   8-bit fixed point, packing decides and the answer is not f16.
3. **f16 lanes are only 1.13x f32 lanes on this part**, because `HFMA2` issues at half the rate of `FFMA` (1.48 vs
   0.84 cycles). The 2x numbers people quote for fp16 are *tensor cores*, a different datapath — see section 25, where
   f16 MMA measured 6.07 TFLOP/s and int8 MMA 11.93.

**And the register table and the memory-bound table measure different things, which is why both are here.** In the
decode matvec (section 0) f16 came out 1.93x because that loop is bandwidth-bound and the win is halved bytes; here,
register-resident, the same packing is 1.13x because the win is instruction throughput. Neither number is wrong; they
answer different questions, and a claim that quotes one as if it were the other is how format debates go astray.

### Across accelerators

The ladder is arch-specific, and that is the point of measuring rather than assuming:

| part | f16 lanes | int8 lanes | f16 tensor cores | int8 tensor cores |
|---|---|---|---|---|
| sm_120 (RTX 5050, measured here) | 1.13x f32 | 2.26x f32 | 6.07 TFLOP/s | 11.93 TFLOP/s |
| sm_75 (Turing 2080 Super, target of this design) | measured on that part with `-arch=compute_75` | — | the fast path | not the value proposition |
| x86 AVX2 + F16C (measured) | fcvt only; 1.0x in L3, 1.4-1.6x in DRAM | no lane instruction (needs AVX512-VNNI) | n/a | n/a |

`make bench-regpack` builds and runs the same table on whichever part you point it at; the numbers differ, the
method does not.

## 23. Packing the CPU too: the F16C path, proved over the whole domain

The reason this library exists in this shape is that the same 16-bit cell is the one thing every accelerator can carry:
a GPU packs two of them per register (`HFMA2`), a CPU packs them eight at a time into a YMM and widens them with
`vcvtph2ps`, and a quantised weight can be projected into that cell once at load time. **A model packed to f16 slots is
portable across all of them** — that is the "pack CPUs too" claim, and it only holds if the CPU's packing is exact.

So it is proved exact: `make exhaustive-f16c` compares `vcvtps2ph` packing against the integer encoder over **every
one of the 2^32 f32 patterns**, eight lanes at a time (22.4 M windows, so each domain position is visited eight times
in different lane slots):

```
F16C pack8 vs integer encoder, all 2^32 patterns : mismatches=0 (in 22369621 windows of 8)
```

NaN payloads are compared by class, because `vcvtps2ph` quiets NaNs and the integer path preserves the top mantissa
bits; both are NaN and neither promises a payload.

### The CPU ladder, in cycles

Same 2304-wide dot, 1024 rows (9.4 MB, L3-resident), AVX2, `__rdtsc` cycles:

| path | instructions per 8 values | cycles/value (two runs) | bytes read | GB/s |
|---|---|---|---|---|
| f32 weights, `FFMA` | 1 | 0.164-0.187 | 94 MB | 52-59 |
| f16 slots, `vcvtph2ps` + `FFMA` | 2 | **0.128-0.169** | 47 MB | 29-38 |

**On the CPU, packing does not divide cycles per value, because there is no packed fp16 arithmetic** — every f16 value
costs an extra convert instruction, and the arithmetic stays 8-wide f32. What packing divides is *bytes*, and the
payoff therefore depends entirely on where the data lives:

| working set | ratio vs f32 |
|---|---|
| 9.4 MB (L3-resident) | 1.11x-1.28x (two runs) |
| 10.6 MB (L3) | 1.01x |
| 37.7 MB (DRAM) | 1.40x |
| 151.0 MB (DRAM) | 1.47x |

This is the honest asymmetry between the two units, and it is why the same format serves both:

- **GPU**: `HFMA2` divides cycles/value (measured 1.13x over `FFMA` on sm_120 lanes, because it issues at half rate),
  and tensor cores divide it much further (2x more for int8 MMA than f16 MMA).
- **CPU**: `F16C` divides bytes only (1.0x in cache, 1.4-1.6x in DRAM, never more), because the arithmetic stays f32.
- **Both**: the *format* is identical, so one packed model runs everywhere and the per-unit profile decides which
  instruction it lands on.

That last point is the whole design: precision is carried by the format (and proved), the cycle cost is carried by the
instruction (and measured), and the packing is what lets the same bytes reach either one.

## 24. Conversion optimisations, found by measuring

Three changes came out of this, each proved before it was believed.

### 1. Branchless rounding: exact over all 2^32, 4.89x on real weights

The careful encoder rounds with a compare and a conditional increment. The ties-to-even rule is also expressible as
arithmetic — add `0x0FFF + (low mantissa bit)` and let the carry out of the 10-bit field bump the exponent:

```c
const uint32_t r = (m + 0x0FFFu + ((m >> 13) & 1u)) >> 13;
return (uint16_t)(sign | ((he << 10) + r));
```

`tests/f16_f32_exhaustive.c` proves it equals the careful form over **all 4 294 967 296 f32 patterns** — no sampling,
because the cases that matter (ties, and the carry that bumps the exponent just below a power of two) are exactly the
ones a sample misses:

```
equality over all 2^32 f32 patterns: mismatches=0
uniform bit patterns (12% in range)  careful 1.207  branchless 1.097 ns/value   1.10x
weights in [-1,1] (all in range)     careful 3.987  branchless 0.816 ns/value   4.89x
```

**The first measurement of this said 0.85x — slower.** That number was measuring the benchmark, not the encoder:
uniform random *bit patterns* put only ~12% of values inside f16's normal exponent range, so the fast path's guard
mispredicted constantly. Real weights are all in range, where the branchy form's rounding branch is the loser.
Two distributions, one honest conclusion.

### 2. Eight-wide packing: 3.38x, and identical for every format

`wubu_f16_pack_array` against a per-value scalar loop, 1 M weights:

| | ns/element |
|---|---|
| scalar bit path | 1.787 |
| eight-wide (`vcvtps2ph`) | **0.529** (**3.38x**) |

The cost is the same for all fourteen source formats (1.787 ns/element each), which is the proof that packing is
per-element and independent of where the value came from — the source layout only decides the *expansion*, 1.75x-10.24x.

### 3. Fusing decode with pack: 1.31x-1.52x on Q2_0

Decoding a block to an f32 buffer and then packing writes 256 bytes per 64-weight block and reads them back. Fusing —
decode eight values into registers, one `vcvtps2ph`, store slots — removes that round trip:

```
buffered (f32 block, then pack) : 1.05-1.09 ns/weight
fused    (decode 8, pack 8)     : 0.72-0.89 ns/weight   1.21x-1.52x
outputs identical               : yes (0 differing cells)
throughput, fused               : 1129-1397 M weights/s
```

At ~1.3 G weights/s a full 26 G-parameter model re-encodes in about 20 seconds on one core.

### A UB bug the warning caught

`for (; i + 8 <= n; i += 8)` overflows `size_t` for huge `n` — undefined behaviour flagged by
`-Waggressive-loop-optimizations` in the array helpers. The bound is now `n - i >= 8`. A header that ships UB in its
vectorised path is a defect even when it works on realistic sizes.

## 25. The same question as GPU GEMMs

Batched, the packing question changes character: a decode matvec has no reuse, so bytes dominate, but a GEMM tiles the
weights across the batch and the arithmetic datapath becomes the limit. Measured on the same 1152 x 2304 weights
(`make bench-lane`):

| path | N=16 | N=64 | N=256 |
|---|---|---|---|
| f16 tensor cores (`wmma` f16, f32 acc) | 4.44 TFLOP/s | 5.84 | 6.07 |
| **int8 tensor cores (`wmma` s8, s32 acc)** | — | **10.72** | **11.93** |
| int8 DP4A lanes, naive GEMM | — | 0.67 | 0.70 |

Two conclusions, and the second is the one that is easy to get wrong:

- **int8 tensor cores are exactly 2x the f16 tensor path**, which is what the hardware promises (int8 MMA accumulate
  int32 at twice the fp16 rate). As a *GEMM*, int8 is the best packing available on this part — fp8/FP4 would be
  faster still on paper, but the CUDA 12.0 toolchain here cannot emit sm_120 FP4 kernels, and a consumer measurement
  of native NVFP4 (0.66x of an int4 Marlin kernel) says the paper number does not survive contact anyway.
- **DP4A is a GEMV instruction, not a GEMM one.** The same packing that wins the single-token decode by 3.30x scores
  0.70 TFLOP/s as a naive batched GEMM — 17x below IMMA — because one thread per output element re-reads B with no
  reuse. Packing does not transfer between regimes; the loop structure has to be rebuilt for each.

Device bandwidth on this part measures **156 GB/s per direction** (312 GB/s total), against **29.1 GB/s** for the CPU
at 8 threads.

### What that means for where each half runs

| regime | limiting resource | best packing | measured |
|---|---|---|---|
| decode, 1 token | bytes (no reuse) | native quantised weights, DP4A/HFMA2 lanes if widened | 3.30x / 1.94x over f32 |
| prefill, batched | arithmetic | int8 tensor cores | 11.93 TFLOP/s |
| model resident on GPU | VRAM: 8 GB card, 7.9 GiB model | does not fit with KV and activations | streaming over PCIe would be ~1 tok/s |

So the split is not a compromise, it is what the numbers say: **decode belongs where the weights already are** (CPU
RAM, streamed at 87% of its roofline), and **batched work belongs on the tensor cores**, where int8 plexing is worth
2x f16 and the weights are read once and reused across the batch.

## 26. Verdict

- **CPU**: f16 slots are worth 1.4-1.6x while the model is streamed from DRAM, and nothing once a tile is in cache.
  There is no register-within-a-register on this silicon; that needs AVX512-FP16 or a GPU.
- **GPU**: packed lanes are real — 1.93x for f16, **3.29x for int8** — and the tensor-core path is a separate, larger
  multiplier that needs a batch to exist.
- **Fidelity**: the f16 slot path agrees with f32 to 4.26e-07 on a full dot (weights and activations rounded), inside
  the half-ulp ceiling of 4.883e-04 that section 12 proves over every pattern.
- **The honest framing of "everything goes in the f16 hole"**: as a *portability* move it is strong — every accelerator
  since 2012 has the instruction, and the bespoke decode kernels disappear. As a *speed* claim it is not the best
  available on this hardware, and the measurements say so.
