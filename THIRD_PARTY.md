# Prior art, licences, and what was and was not copied

This file exists because a novelty claim is also a licensing claim. If a technique is old, saying so is not
modesty — it is the difference between an original implementation and an unattributed copy, and it tells a reader
whether this repository's licence can actually be relied on.

## Conclusion first

**No code in this repository was copied from any of the sources below.** Both directions of the conversion were
written from the IEEE 754 binary16 and binary32 definitions, then proved exhaustively over all 65 536 patterns.
The sources are cited because they establish that the technique is prior art, so that no novelty is claimed for
it.

The licence of this repository (WaefreBeorn Umbrella License v3.0, SPDX `WaefreBeorn-Umbrella-3.0`) therefore
applies to the whole of it, with no third-party code to carry along.

## The sources

| Source | What it establishes | Licence | Code used here |
|---|---|---|---|
| **"Half to float done quick"**, Fabian Giesen (ryg), 2012 — <https://fgiesen.wordpress.com/2012/03/28/half-to-float-done-quic/> | The bit-manipulation approach for both directions, including the table-free form and the floating-point "magic number" trick for narrowing | The article states no licence, and the companion gist (`rygorous/2156668`, "float->half variants") carries no licence file | **None.** Read for prior-art attribution only |
| **Imath `half.h`**, Academy Software Foundation — <https://github.com/AcademySoftwareFoundation/Imath/blob/main/src/Imath/half.h> | Long-standing industrial scalar and table implementation, with the same subnormal renormalisation | BSD-3-Clause | **None.** Its structure informed what to test, not what to write |
| **`x448/float16`** (Go) — <https://github.com/x448/float16> | Same rules in another language; a reference for edge-case coverage | MIT (Copyright (c) 2019 Montgomery Edwards⁴⁴⁸ and Faye Amacker) | **None** |
| **`half.sourceforge.net`** (C++) | Another independent implementation of the same rules | zlib-style | **None** |
| **llama.cpp / ggml** `simd-mappings.h` — `GGML_FP16_TO_FP32` | Shows the production pattern: a lookup table on baseline targets, `F16C` intrinsic when available | MIT | **None** |
| **Intel `F16C`** (`vcvtph2ps`, `vcvtps2ph`); **ARM** `VCVT.F32.F16` | Hardware conversion, correctly rounded, faster than any scalar path here | Instruction set; intrinsics are compiler-provided | **None** — not used, and not claimed to be beaten |
| **IEEE 754-2019** | The definition of binary16 and binary32, and that widening is exact while narrowing is inexact | Standard | **The specification this code implements** |
| **GGUF specification** (`ggml/docs/gguf.md`) | Tensor data and scalar fields are little-endian | MIT (ggml) | **None** — used to justify the `big_endian = 0` argument at every read site |

## Why the endianness argument is not decoration

The engine this was extracted from loaded every f16 scale factor as

```c
memcpy(&d_bits, block, 2);      /* host endian */
```

which is correct on x86 and **silently reversed on a big-endian target**. 22 such sites were found and rewritten
to state the order GGUF defines:

```c
d_bits = wubu_f16_from_bytes((const uint8_t *)(block), 0);   /* GGUF is little-endian by spec */
```

Verified after the rewrite: real model, three tokens, logits identical to the last printed digit.

That is the honest provenance of this repository's central API decision — not a design flourish, but a bug found
in the code it came from.

## What this repository does not claim

- It does not claim the algorithm is new. It is not; see the table.
- It does not claim to be faster than `F16C`. Measured: `clz` form 0.793 ns/value, loop form 1.203 ns/value on
  half-random bit patterns — and `F16C` converts eight values per instruction, which beats both.
- It does not claim a speedup on typical data. The 1.52x is measured on a distribution chosen to maximise
  subnormals, which is the loop form's worst case. On real weight scales, which are almost all normal, the two
  forms converge, because the normal path is identical in both.
- It does not claim parity loss is impossible in general. **Widening** cannot lose parity: it assembles the same
  value. **Narrowing** can, because rounding is a property of binary16, not of the method.

## If you reuse this

WaefreBeorn Umbrella License v3.0 (see `LICENSE`). No attribution to the sources above is required by their
licences because no code from them is present, but citing them is good practice and this file is here to be
copied alongside the code if you redistribute it.
