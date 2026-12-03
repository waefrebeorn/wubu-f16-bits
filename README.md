# WuBu Register Stacking

**Repository `wubu-register-stacking` (formerly `wubu-f16-bits`). One 16-bit cell, every float width in and out of it,
and the register-stacking counts that decide how much of a memory budget a tensor actually spends.**

Three axes, each measured separately, because they are separable:

- **Precision is the correctness contract.** What a value can be, and how far a rounded answer may be off. Proved here
  exhaustively — all 65536 f16 patterns both directions, all 2³² f32 inputs through both encoders, a 14-format slot
  table — and never rescued by a packing choice. A fast packing of the wrong number is still the wrong number.
- **Packing is the time contract.** How many values one instruction moves and how many cycles it takes. Measured here
  on a GPU and a CPU, in cycles, and never rescued by a precision choice.

Measured against a real engine (not a microbenchmark): `make census` prints the value counts per register, the bytes per
group with scale metadata, and whether each group divides the row -- pinned to a running 26.07 B MoE engine's own `rb`
values (`Q2_0` 324, `NVFP4` 648, `q8_K` 9x292) with a **374x** error recorded for the one case where a 256-element group
did not divide a 1152-element row. Details in `MEASURED_IN_ENGINE.md`.

- **Stacking is the memory contract.** How many values share a register, and therefore how many bytes a tensor costs.
  This is the axis that answers "how many blocks fit" before anything is allocated.

The library itself is the first axis: `f16 ↔ f32`, `f16 ↔ f64`, `f16 ↔ f128`, a container mode that carries arbitrary
128-bit payloads through 16-bit cells exactly, and a lane-packing layer that is bit-identical to the integer path. All
conversion is **pure integer bit work** — shifts, a remainder compared against half an ulp, a carry — with no floating
point in the path, no `libquadmath`, no softfloat.

```sh
make test                  # oracle + ladder + lanes (F16C and fallback) + quant slots
make mutants               # five mutants, each must make a gate fail
make exhaustive-f32        # branchless encoder == careful encoder over all 2^32   (~3 s, 16 threads)
make exhaustive-f16c       # F16C packing     == integer encoder over all 2^32     (~1 s, 16 threads)
make pack-all              # all 14 quant formats packed; fused vs buffered decode
make bench-f16c            # CPU slots across the cache boundary
make bench-lane            # GPU: HFMA2 / DP4A / tensor cores / device bandwidth
make bench-regpack         # register packing in cycles, with the precision contract beside it
```

---

## 1. What is proved, and how

Everything below is printed by a program in this repository.

| gate | assertion | result |
|---|---|---|
| `tests/f16_oracle.c` | f16↔f32 over all 65536 patterns, against an independent `double` path and the hardware cast | 0 failures |
| `tests/f16_wide.c` | f64 and f128 ladders, slot container, byte and word order over 2 M permutations | 0 failures |
| `tests/f16_lanes.c` | lane helpers equal the bit path — 65536×8 lanes, 8 M random f32, array tails — built with **and without** F16C | 0 failures both |
| `tests/f16_quant_slots.c` | 14 quant formats: block size reconstructed from ggml's struct fields, 16-cell tiling, slot cost, range bound | 14/14 ok |
| `tests/f16_f32_exhaustive.c` | branchless encoder == careful encoder over **all 2³²** f32 patterns | 0 mismatches |
| `tests/f16_f16c_exhaustive.c` | `vcvtps2ph` packing == integer encoder over **all 2³²**, 8 lanes at a time (22 369 621 windows) | 0 mismatches |
| `make mutants` | wrong exponent bias, wrong subnormal offset, round-half-up, zero-rounding F16C, wrong quant block size | all five caught |

Two fidelity numbers worth keeping: a full 2304-wide dot in f16 slots agrees with f32 to **4.26e-07** (weights and
activations rounded), and the format's own ceiling is half an ulp, **4.883e-04**, measured over every pattern.

A gate that cannot fail is not a gate — which is why the mutants exist, and why the first version of the oracle gate is
recorded as a failure: it caught two mutants and **missed ties-to-even**, because a round trip of exactly representable
values never lands on a midpoint. Exhaustive coverage of a *domain* is not coverage of a *rule*.

---

## 2. The cell, and the four widths through it

A binary16 value is two bytes: sign, 5-bit exponent, 10-bit mantissa. Every rung of the ladder is the same rule with a
wider field — shift the fraction into 10 bits, compare the discarded remainder against half an ulp, break exact ties
toward even, let a carry bump the exponent.

| format | sign | exponent | bias | explicit fract | shift to 10 bits | machinery |
|---|---|---|---|---|---|---|
| binary16 | 1 | 5 | 15 | 10 | 0 | this header |
| binary32 | 1 | 8 | 127 | 23 | 13 | `uint32_t` |
| binary64 | 1 | 11 | 1023 | 52 | 42 | `uint64_t` |
| binary128 | 1 | 15 | 16383 | 112 | 102 | `unsigned __int128` |

**Decode.** Two shifts and an add for the normal case (`exp + 112` rebias, `mant << 13` into the field). The subnormal
case is where implementations break, and the fast form rests on an identity rather than an approximation:

```
a subnormal is mant * 2^-24; its highest set bit p puts it at 1.f * 2^(p-24), i.e. exponent 103 + p
placing bit 10 needs shift = 10 - p, and      113 - (10 - p)  ==  103 + p
```

`clz` gives `p` in one instruction. A version that treated the subnormal mantissa as normal (`exp = 1 - shift`) went
negative for small mantissas, bled the mantissa into the exponent field, and produced inf/NaN scale factors — which
poisoned every weight in the row. It survived because it only fired on tiny scales, so it looked like a bad model, not a
bad decoder.

**Encode.** Round-to-nearest, ties-to-even — the rule that makes `encode(decode(x)) == x` for every binary16 value. The
tie condition is `rem == half && (kept & 1)`: exactly halfway goes to the **even** neighbour. Round-half-up is wrong and
wrong quietly — it agrees on every tie whose lower neighbour is odd, which is half of them.

**binary128 without libquadmath.** A 113-bit significand fits in `unsigned __int128`, so f128 conversion is the same
integer work, at integer speed, with no dependency. Its correctness is proved **without trusting any other f128
converter**: for each value the test decodes the chosen pattern and both neighbours and requires that no neighbour is
closer. That is correct rounding by definition — 999 983 checks, 0 not-nearest.

### Two modes through the same cell

**Numeric mode**: any value, any source format, projected into the cell with correct rounding. Universal in reach, lossy
in content (11 bits, `[2^-24, 65504]`).

**Container mode**: the same 16 bits as pure payload — a binary64 in four cells, a binary128 in eight, ordered by
significance with the word order chosen by the caller. Exact inverses over the whole domain (6 M random values, 0
failures). A numeric f16 cannot hold an f64; a *slot* can, in four of them. Same cell, two contracts.

Byte order is part of the API (`HIGH`/`LOW` by position inside the value, big/little stated by the caller). That is not
decoration: the engine this came from loaded every scale with `memcpy(&d, block, 2)` — correct on x86, silently reversed
on a big-endian target. **22 such sites** were found and rewritten.

---

## 3. The cost of the format, in bytes

Converting f64 or f128 *into* f16 is a correctly rounded projection, never a lossless step — 113 significand bits to 11
throws away 102 by definition. What the ladder guarantees is that the projection is the *nearest* one, not that
information survives.

| representation | size (26.07 G params) | bits/weight | note |
|---|---|---|---|
| native quantised (this model) | **7.90 GiB** | 2.60 | reference |
| int8 | 24.3 GiB | 8 | 3.1x larger |
| **f16 slots** | **48.56 GiB** | 16 | 6.15x larger than native, 2.00x smaller than f32 |
| f32 | 97.12 GiB | 32 | 12.3x larger |

**f16 is not a compression of a 2-bit quant; it is a simplification of the runtime.** It buys the removal of the decode
step and a format every accelerator has an instruction for — and it costs bytes, which on a bandwidth-bound decoder is
the currency that matters. Section 6 turns that into tok/s.

---

## 4. From quantised weights to slots: all 14 formats

A 16-bit cell holds one value; a 256-bit register holds sixteen. Whether a block lands in whole registers, and whether a
decoded value fits a cell, is arithmetic — asserted, not assumed (`tests/f16_quant_slots.c`):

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

Each block size is **reconstructed from ggml's own struct fields** and compared with the table, so layout drift breaks
the gate. Every block tiles into whole 16-cell registers (a QK=256 super-block is exactly 16 registers) — no partial
register in any of the fourteen, which is what makes "one super-block = sixteen f16 registers" safe as a load-time
invariant. Only a *fixed-scale* format has a range bound worth computing (NVFP4: 6 × 448 = 2688, inside 65504); for
data-derived scales (`d = amax/max_q`) the decoded maximum equals the block's amax by construction, and printing
`max_q * max_scale` as a hazard made twelve healthy formats look broken.

Packing cost is per-element and **independent of the source format** — 1.787 ns/element for all fourteen at scalar,
0.529 eight-wide. The source layout only decides the *expansion*, 1.75x-10.24x.

---

## 5. Packing, the time axis

### 5a. Register-resident: what one instruction does

No memory traffic in the timed region, eight independent chains, operands read from device memory so nothing folds
(`make bench-regpack`). RTX 5050, sm_120:

| dtype | instruction | val/reg | cyc/instr | **cyc/value** | G values/s | vs f32 | precision contract |
|---|---|---|---|---|---|---|---|
| f32 | `FFMA` | 1 | 0.84 | 0.836 | 6404 | 1.00x | 1/8/23, half-ulp 5.96e-08 |
| f16 | `HFMA2` | 2 | 1.48 | **0.741** | 7230 | 1.13x | 1/5/10, half-ulp 4.88e-04 |
| bf16 | `HFMA2` | 2 | 1.48 | **0.741** | 7230 | 1.13x | 1/8/7, half-ulp 3.91e-03 |
| int8 | `DP4A` | 4 | 1.48 | **0.371** | 14443 | **2.26x** | 8-bit fixed, error set by scale |
| int32 | `SHF` | 1 | 1.48 | 1.484 | 3609 | 0.56x | exact |

Three readings, and none of them is "ignore precision":

1. **Where cost ties, precision decides.** f16 and bf16 measure identical cycles — 0.741/value, three digits — with
   different contracts (bf16 keeps f32's range, f16 keeps the mantissa). Neither is faster, so the contract is the
   entire decision.
2. **Where precision is fixed, packing decides.** int8 packs four per register at 2.26x the f32 rate; if 8-bit fixed
   point fits the budget, the answer is not f16.
3. **Lane packing is not the 2x usually quoted.** f16 lanes are 1.13x f32 here because `HFMA2` issues at half of
   `FFMA`'s rate. The 2x figure belongs to tensor cores — a different datapath, measured below.

### 5b. Bandwidth-bound: what one byte does

The decode matvec (1152 × 2304, best of 300, `cudaEvent`, one row verified against a CPU dot at 2.88e-07):

| packing | instruction | ms | GB/s | vs f32 |
|---|---|---|---|---|
| f32, 1 value/lane | `FFMA` | 0.1235 | 86 | 1.00x |
| f16, widened per element | `F2F` + `FFMA` | 0.1298 | 41 | **0.95x** |
| f16, 2 values/lane | `HFMA2` | 0.0635-0.0639 | 83 | **1.93x** |
| int8, 4 values/lane | `DP4A` | 0.0373-0.0375 | 71 | **3.29x-3.31x** |

The same f16 packing that measured 1.13x register-resident measures 1.93x here, because this loop is bandwidth-bound
and the win is halved bytes. **Both numbers are true and they answer different questions** — quoting one as the other is
how format arguments go wrong.

### 5c. Batched GEMM: where tensor cores live

| path | N=16 | N=64 | N=256 |
|---|---|---|---|
| f16 tensor cores (`wmma` f16, f32 acc) | 4.44 TFLOP/s | 5.84 | 6.07 |
| **int8 tensor cores (`wmma` s8, s32 acc)** | — | **10.72** | **11.93** |
| int8 DP4A lanes, naive GEMM | — | 0.67 | 0.70-0.78 |

- **int8 MMA is exactly 2x f16 MMA**, as the hardware promises; as a GEMM, int8 is the best packing on this part.
- **DP4A is a GEMV instruction, not a GEMM one** — the packing that wins decode by 3.3x collapses to 0.7 TFLOP/s
  batched (17x below IMMA) because one thread per output re-reads B with no reuse. Packing does not transfer across
  regimes; the loop must be rebuilt for each.
- The tensor-core kernel is deliberately simple (one warp per 16×16 tile, `wmma` straight from global memory, no
  shared-memory staging), so 6-12 TFLOP/s is a floor and a shape, not this part's ceiling.

Published context kept because it is the useful half: NVIDIA's Blackwell brief advertises FP4 at double FP8, and a
consumer measurement of that headline on an RTX 5090 found native NVFP4 at **0.66x** an AWQ-int4 kernel at batch 1
(0.84x at batch 32). On this machine FP4 is not reachable at all — CUDA 12.0 predates sm_120, so everything runs as PTX
JIT'd from compute_80.

---

## 6. Across accelerators: the same cell, three different economics

| part | f16 lanes | int8 lanes | f16 tensor cores | int8 tensor cores |
|---|---|---|---|---|
| sm_120 (RTX 5050, measured) | 1.13x f32 (0.741 cyc/val) | 2.26x f32 (0.371) | 6.07 TFLOP/s | 11.93 TFLOP/s |
| sm_75 (Turing 2080 Super, the design target) | **2x** — TU102 whitepaper: 14.2 TFLOPS FP32 / 28.5 TFLOPS FP16, exactly double | present, lower rate | the fast path | not the value proposition |
| x86 AVX2 + F16C (measured) | converts only: 1.01x in L3, 1.40x at 37.7 MB, 1.47x at 151 MB | no lane instruction (needs AVX512-VNNI) | n/a | n/a |

That table is the reason a f16-slot design makes sense on Turing and is only a portability argument on consumer
Blackwell: the **format** is identical, the **instruction that consumes it** decides the cycle cost, and the ladder is
arch-specific. `make bench-regpack` builds and runs the same table wherever you point it (`-arch=compute_75` for
Turing); bf16 rows are dropped at build time on parts without bf16 arithmetic rather than reported as a fiction.

### The CPU leg, proved exact

`make exhaustive-f16c` compares `vcvtps2ph` packing with the integer encoder over **every one of the 2³² f32 patterns**,
eight lanes at a time (22 369 621 windows, so each position is visited in all eight lane slots):

```
F16C pack8 vs integer encoder, all 2^32 patterns : mismatches=0 (in 22369621 windows of 8)
```

NaN payloads are compared by class: `vcvtps2ph` quiets them, the integer path keeps the top mantissa bits, and neither
promises a payload.

CPU ladder, 2304-wide dot, `__rdtsc`:

| path | instr per 8 values | cyc/value (two runs) | bytes | GB/s |
|---|---|---|---|---|
| f32 weights, `FFMA` | 1 | 0.164-0.187 | 94 MB | 52-59 |
| f16 slots, `vcvtph2ps` + `FFMA` | 2 | **0.128-0.169** | 47 MB | 29-38 |

**On a CPU, packing does not divide cycles per value** — there is no packed fp16 arithmetic before AVX512-FP16, so every
f16 value costs an extra convert and the arithmetic stays 8-wide f32. It divides *bytes*, so the payoff depends
entirely on where the data lives: 1.01-1.28x in L3, 1.40x at 37.7 MB, 1.47x at 151 MB. A GPU divides cycles, a CPU
divides bytes, and the shared format is what lets one packed model reach either.

---

## 7. Optimisations found by measuring

1. **Branchless rounding — exact over all 2³², 4.89x on real weights.** Ties-to-even as an integer add whose carry bumps
   the exponent: `r = (m + 0x0FFF + ((m >> 13) & 1)) >> 13`. No compare, no conditional increment. 3.99 → 0.82 ns/value
   on weights in [-1,1]. *The first measurement said 0.85x — slower* — because uniform random bit patterns put only ~12%
   of values inside f16's normal range and the guard mispredicted constantly. That run measured the benchmark.
2. **Eight-wide packing — positive everywhere, 1.25x-3.35x, and the number is toolchain-specific.** Measured at
   `-O3 -march=native` (gcc 13, this machine): 2.81x-3.35x. At `-O2 -march=native`: 2.29x-2.78x. On mingw-w64
   gcc 16.1 `-O2`, reported independently: **1.25x**. At plain `-O2` with no `-mf16c` there is no F16C path at all —
   `WUBU_F16_HAVE_F16C` is 0 — so the "eight-wide" loop there is unrolled scalar, which is what 1.62x measures.
3. **Fusing decode with pack — and the sign of this one is not stable.** Decoding to an f32 buffer and reading it back
   costs 256 bytes per 64-weight block; fusing keeps eight values in registers for one `vcvtps2ph`. Whether that pays
   turns out to be a codegen question, measured on one machine and one compiler:

   | flags | buffered | fused | ratio |
   |---|---|---|---|
   | `-O3 -march=native` | 1.05-1.09 ns/w | 0.72-0.89 ns/w | **1.42x-1.70x faster** |
   | `-O2 -march=native` | 1.27-4.72 ns/w | 1.59-3.33 ns/w | **0.46x-0.82x — slower** |
   | mingw-w64 gcc 16.1 `-O2` (other machine) | 4.573 ns/w | 5.304 ns/w | **0.86x — slower** |

   So it is not a portable win and is no longer claimed as one. Outputs are cell-identical in every case, and the
   round trip it removes is real; a compiler that keeps the block in registers can also remove it, which is why `-O2`
   loses and `-O3` wins. Reported as a codegen-dependent effect with the flags attached, and `docs`-style honesty
   about direction beats a headline.
4. **A UB bug the compiler caught.** `for (; i + 8 <= n; i += 8)` overflows `size_t`; the bound is `n - i >= 8` now.

**Independently reproduced on a second machine** (AMD Ryzen 5 3600, Windows 11, mingw-w64 gcc 16.1, no `make`):
every correctness gate passes — 65536-pattern oracle, both lane paths, all 14 formats, and both all-2^32 proofs — and
the branchless encoder's distribution asymmetry reproduces exactly (3.33x on weights in range, 0.84x on uniform bit
patterns). The two speed figures above did **not** reproduce there, which is what forced the flag columns: see
`MACHINE_VALIDATION.md`. A correctness claim survives a second toolchain; a timing claim has to name the one it came
from.

---

## 8. What the format buys an inference engine, and what it costs

The engine this came from (Inkling-2-Mini, 744 tensors, 26.07 G params, 2.60 bits/weight) is the honest test case.

**Fidelity at model scale** — every tensor dequantised, re-encoded, and checked by neighbour comparison rather than
tolerance:

| class | elements | bit-exact | correctly rounded | misrounded | max rel. error |
|---|---|---|---|---|---|
| dense | 933 403 392 | 7.5% | rest | **0** | 4.880e-04 |
| experts (Q2_0, NVFP4) | 339 738 880 | mostly exact after decode | rest | **0** | 4.466e-04 |

Both sit on the format's 4.883e-04 half-ulp ceiling, i.e. nothing left to recover. 185 729 values (0.0199%) flushed to
zero correctly, below 2⁻²⁵.

*A trap worth keeping:* the first expert run reported zero misrounding and 340 M elements — but the tool linked prebuilt
objects, and the reader object predated the type-42 fix, so it silently scanned only the four tensors the old code knew.
A stale object looks exactly like a passing test.

**Speed, and the ledger that stops the wrong optimisation.** Decode streams the whole model per token: 8.47 GB, 26.07
GMAC, measured at 2.1-3.4 tok/s on this box — an effective 21-25 GB/s against a 29.1 GB/s roofline (**68-87%**). So:

| representation | traffic-limited ceiling at 8 threads | verdict |
|---|---|---|
| native quantised (2.60 bits/weight) | 3.4 tok/s | what runs |
| int8 | 1.12 tok/s | 3x worse, despite `DP4A` being 3.3x faster |
| f16 | 0.56 tok/s | 6x worse (an end-to-end f16 lane measured 5.03x slower) |
| f32 | 0.28 tok/s | 12x worse |

**A faster kernel on a wider representation is a slower engine.** The packing work pays where weights are *reused* —
batched prefill on tensor cores — not where they are streamed. Everything this repository measures is consistent with
that: the f16 lane is a fine instruction and a bad idea for a 2-bit model's decode, and both halves of that sentence are
measurements rather than opinions.

---

## 9. Traps that produced false numbers here

Recorded because each one nearly shipped:

- **A failed CUDA launch still synchronises "successfully".** `-code=sm_80` embeds SASS for an arch the GPU lacks; every
  launch fails, `cudaDeviceSynchronize()` returns `cudaSuccess`, kernels write zeros, and the bench printed **50 TB/s and
  1580 TFLOP/s** on a 224 GB/s part. Emit PTX (`-code=compute_80`), check `cudaGetLastError()` after every launch, and
  verify one row against a CPU dot.
- **Literals let the compiler close-form the loop.** An int32 add chain with a constant addend measured 179x f32 and a
  million Git/s. Load operands from memory — and note an add chain still folds when the operand is in memory, because it
  is an affine recurrence; the control row is a funnel shift.
- **Widening per element is not packing** — it halves bytes and hands the saving back in conversion instructions
  (0.95x).
- **A benchmark distribution can be the finding.** Uniform random bit patterns are 88% outside f16's range; benchmark on
  the distribution the data actually has, and report both when they disagree.
- **NaN payloads legitimately differ** between a hardware converter and a bit-exact one; compare by class, or every NaN
  becomes a false failure.
- **One dispatcher per format registry.** A reader with its own type chain drifted from the dequantiser below it and
  rejected the newer formats (listing Q4_0 twice, so its second branch was unreachable). Delegate; do not teach twice.

---

## 10. API

```c
/* conversions, all integer bit work */
uint32_t  wubu_f32_bits_from_f16(uint16_t h);       /* exact */
uint16_t  wubu_f16_bits_from_f32(uint32_t f);       /* correctly rounded */
uint16_t  wubu_f16_bits_from_f32_fast(uint32_t f);  /* identical; branchless; 4.89x on in-range data */
uint64_t  wubu_f64_bits_from_f16(uint16_t h);       /* exact */
uint16_t  wubu_f16_bits_from_f64(uint64_t d);       /* correctly rounded */
wubu_u128 wubu_f128_bits_from_f16(uint16_t h);      /* exact */
uint16_t  wubu_f16_bits_from_f128(wubu_u128 v);     /* correctly rounded */

float wubu_f16_to_f32(uint16_t h);
double wubu_f16_to_f64(uint16_t h);
__float128 wubu_f16_to_f128(uint16_t h);
uint16_t wubu_f16_from_f32(float f);

/* bytes: the order of the two bytes is the caller's, never assumed */
uint16_t wubu_f16_from_bytes(const uint8_t *p, int big_endian);
void     wubu_f16_to_bytes(uint16_t h, uint8_t *p, int big_endian);

/* container mode: 16-bit cells carrying wider values exactly */
void      wubu_slot_put_u64(uint16_t slot[4], uint64_t v);
uint64_t  wubu_slot_get_u64(const uint16_t slot[4]);
void      wubu_slot_put_u128(uint16_t slot[8], wubu_u128 v);
wubu_u128 wubu_slot_get_u128(const uint16_t slot[8]);
void      wubu_slot_put_u64_order(uint16_t slot[4], uint64_t v, int hi_word_first);
uint64_t  wubu_slot_get_u64_order(const uint16_t slot[4], int hi_word_first);

/* lane packing: eight values per call, F16C when compiled in, the bit path otherwise */
void wubu_f16_widen8(const uint16_t in[8], float out[8]);
void wubu_f16_pack8(const float in[8], uint16_t out[8]);
void wubu_f16_widen_array(const uint16_t *in, float *out, size_t n);
void wubu_f16_pack_array(const float *in, uint16_t *out, size_t n);
```

`WUBU_F16_HAVE_F16C` reports which lane path a translation unit got. The two are indistinguishable except in speed —
that is what building `tests/f16_lanes.c` twice establishes.

---

## 11. Register stacking: the counts

Elements that share a register, by stack and register width. `stack` is the element width; `per word` is the hardware
truth (a 32-bit word holds 32/bits values); the two wider columns are the same table scaled to a 128-bit vector register
and a 512-bit register. Every count below is integer arithmetic on the width — nothing here depends on the value.

| stack | per 32-bit word | per 128-bit register | per 512-bit register |
|---|---|---|---|
| f32 | 1 | 4 | 16 |
| f16 | 2 | 8 | **32** |
| i8 | 4 | **16** | 64 |
| i4 | **8** | 32 | 128 |

Those three bolded cells are the stacking counts: **int4 holds 8**, **int8 holds 16**, **f16 holds 32** — each at the
register width where that format is normally packed (i4 fills a word, i8 fills a 128-bit register, f16 fills a 512-bit
register). The important consequence is not the constant, it is that the same tensor costs a different number of bytes
per stack, so **choosing a stack is choosing a memory budget**:

- A byte budget is `ceil(elems / per_word) * 4`. A partial word is still a word — rounding element counts down is the
  bug that makes a budget look satisfied and then OOMs.
- Scale/metadata is not free and is not in that formula: a packed tensor carries one scale per quant group, and it must
  be added with the same rounding or the number is a lower bound wearing an exact number's clothes.
- The accounting side of this lives in **WuBuHIVE's `wb_pack`** (`wb_pack_bytes`, `wb_pack_slots_that_fit`), so a host
  engine can ask "how many weight blocks fit in 1,536 MB" instead of discovering it via an allocator failure.

### Measured in a real engine (WuBuMM H3, 2026-12-03)

One hive slot layout of 385,351,680 elements, priced by this table:

| stack | bytes/slot | two slots | fits in 1,536 MB |
|---|---|---|---|
| f16 | 735.0 MB | 1,470 MB | 2 slots |
| i8 | 367.5 MB | 735 MB | 4 slots |
| i4 | 183.8 MB | 367.5 MB | 8 slots |

The engine's GEMM transients (a 13,190-token fc1 output alone is 756 MB in f32) are what overflows the same 8 GB card
that holds these slots — which is why identical code behaves completely differently at i4 than at f16. Stack choice is
a memory decision before it is a speed decision.

### The hi/lo split is a stacking pattern, not a precision mode

A f32 value carried as **two f16 cells** — `hi = f16(x)`, `lo = f16(x - hi)`, three-term GEMM — recovers ~f32 accuracy
(input rel err 8.2e-8, GEMM max rel err 4.0e-7 over K=5376) at f16 tensor-core rates. It is two cells per value, so it
costs exactly what the f16 row of the table says twice over. Whether it *pays* is a throughput question and was measured:
3 f16 GEMMs break even against 1 f32 GEMM at f16 >= 8.88 TFLOPS. Below that it loses; the stacking is correct and the
kernel is not fast enough yet.

## 12. Files

| file | what it is |
|---|---|
| `src/wubu_f16_bits.h` | the whole library: ladder, bytes, container mode, lane packing. Header-only, C11, no deps |
| `tests/f16_oracle.c` | exhaustive 65536-pattern proof of f16↔f32, with an independent FP cross-check and a CLI |
| `tests/f16_wide.c` | the ladder above binary32: f64, f128, slots, byte and word order |
| `tests/f16_lanes.c` | lane packing vs the bit path — compiled with and without F16C |
| `tests/f16_quant_slots.c` | the fourteen quant block formats, validated into f16 slots |
| `tests/f16_f32_exhaustive.c` | branchless encoder vs careful encoder, all 2³² |
| `tests/f16_f16c_exhaustive.c` | F16C packing vs integer encoder, all 2³², plus the CPU cycle ladder |
| `tools/f16_bench.c` | conversion throughput: `clz` form vs loop form |
| `tools/f16_f16c_bench.c` | CPU slots across the cache boundary |
| `tools/f16_pack_all.c` | every format packed; scalar vs eight-wide vs fused decode |
| `tools/f16_lane_bench.cu` | GPU: HFMA2, DP4A, tensor cores, int8 GEMM, device bandwidth, the PTX/JIT trap |
| `tools/f16_regpack_bench.cu` | register packing in cycles with the precision contract, portable to sm_75 |
| `mut/` | mutated copies that prove each gate can fail |

---

## 13. Is this new? No — and the licence says so too

Prior art and what was *not* copied: [THIRD_PARTY.md](THIRD_PARTY.md). In short: **"Half to float done quick"** (Fabian
Giesen, 2012), **Imath `half.h`** (BSD-3), **`x448/float16`** (MIT), **`half.sourceforge.net`**, and **llama.cpp's
`GGML_FP16_TO_FP32`** (MIT) all implement the same classic rules — integer shifts, subnormal renormalisation, an exponent
rebias, payload-carrying for NaN. None of that is new, and **no code here was copied**; both directions were written from
IEEE 754 and proved exhaustively.

What this repository adds is engineering, not mathematics: byte roles in the API, exhaustive proofs instead of examples,
mutation-tested gates, the subnormal identity stated as an identity, and the measurements that put the precision contract
and the packing cost on the same page.

Not claimed: a new algorithm; being faster than `F16C` (it is not — `vcvtph2ps` converts eight per instruction and this
never beats it); or a parity guarantee in both directions (widening is exact, narrowing is inexact because rounding
belongs to the format).

## 14. Licence

**WaefreBeorn Umbrella License v3.0** (`WaefreBeorn-Umbrella-3.0`) — see [LICENSE](LICENSE). Not MIT; an earlier revision
of this file said it was and was corrected. Free for individuals, small businesses, governments, non-profits and
education, with commercial-actor terms in the text.

