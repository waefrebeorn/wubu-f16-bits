# Machine-side validation — Windows / mingw-w64 / Ryzen 5 3600

First run of this suite on a machine with **no `make`** and a different compiler from the one the
published numbers were taken on. Everything below was executed, not inferred.

```
CPU     : AMD Ryzen 5 3600 (Zen 2, 6C/12T, F16C yes, no AVX-512)
OS      : Windows 11 (26300)
Compiler: mingw-w64 gcc 16.1.0 (x86-64), -O2 -std=c11
Date    : 2026-12-01
```

## Build path

`make` is not installed here, so the documented `make test` path could not run at all. `build.sh` was
added: same flags as the Makefile, builds every gate, runs them, and reports a verdict line per gate.

```
CC=/c/msys64/mingw64/bin/gcc.exe ./build.sh            # correctness gates
CC=... ./build.sh --exhaustive                        # + 2^32 and F16C window proofs
CC=... ./build.sh --bench                             # + packing benchmark
```

## Correctness gates — all pass

```
f16_oracle         PASS (0 failed)      12 examples + 65536 exhaustive
f16_wide           PASS (0 failures)    f64 / f128 ladder
f16_lanes          PASS (0 failures)    F16C path, 8M random f32
f16_lanes_bit      PASS (0 failures)    bit-exact fallback, same source
f16_quant_slots    PASS (0 failures)    all 14 formats, slot round trip over 65536
ALL GATES PASSED
```

## Exhaustive proofs — both pass

```
f32 -> f16 over all 2^32 patterns : mismatches=0      12 s
F16C windows (8 lanes, 22.4 M)    : mismatches=0       9 s
```

The branchless encoder's distribution asymmetry reproduces exactly as the README describes:

```
uniform bit patterns (12% in range)  careful 1.635   branchless 1.949 ns/value   0.84x
weights in [-1,1]  (all in range)    careful 4.925   branchless 1.478 ns/value   3.33x
```

A benchmark that only reported the second row would be dishonest; a benchmark that only reported the
first would be wrong. Both are needed, and this machine reproduces both.

## Packing benchmark — two published numbers do NOT reproduce here

`tools/f16_pack_all`, identical for all fourteen source formats (as the README asserts, since cost is
per-element and only the expansion differs):

```
scalar 2.102 ns/element   eight-wide 1.681 ns/element   1.25x
```

The commit for eight-wide packing reports **3.38x** (1.787 -> 0.529 ns/element). On this toolchain it
is **1.25x**. The direction is right, the magnitude is not reproduced.

Q2_0 fused decode+pack:

```
buffered (f32 block, then pack) : 4.573 ns/weight
fused    (decode 8, pack 8)     : 5.304 ns/weight   0.86x   <- SLOWER
outputs identical               : yes (0 differing cells)
throughput, fused               : 188.5 M weights/s
```

The commit reports fusion at **1.21x-1.52x faster**. Here it is **14% slower**. Correctness is not in
question -- the outputs are cell-identical -- but the performance claim is toolchain-dependent and
currently stated as if it were universal.

### Likely cause, and what would settle it

These are `gcc 16.1.0 -O2` numbers on Zen 2; the published ones were presumably taken with a different
compiler. The fusion removes a 256-byte f32 round trip, which is exactly the kind of win a compiler can
also obtain by keeping the block in registers -- so `-O2` on a different compiler can plausibly erase it.
To settle it: run `tools/f16_pack_all` under both toolchains on the same machine, and state the
compiler alongside every ns/element figure.

## What this says about the repository

The correctness story is strong and now independently reproduced: 2^32 exhaustive, both lane paths,
all 14 formats, mutation-tested gates, all passing on a second machine and a second compiler.

The performance story needs a toolchain column. Two of the three headline speedups measured here do
not appear on mingw gcc, and one is a regression. That is not a defect in the code -- it is a claim
that has not been scoped to the conditions it was measured under.
