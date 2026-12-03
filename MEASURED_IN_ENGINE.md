# Measured in an engine, not in a microbenchmark

The three axes of this repository were built on synthetic tensors. This is the same census read off a running
26.07 B-parameter MoE engine (IQ2_XXS experts, mixed `Q2_0` / `NVFP4` down projections, `q8_K` activations, RTX 5050
laptop, sm_120). `make census` is the gate; every number below is what it prints.

## Stacking: values per register, and per 512-bit vector

| codes | per 32-bit word | per 512-bit vector (16 words) |
| --- | --: | --: |
| `i4` (E2M1 / Q2 codes) | 8 | **128** |
| `i8` (q8_K activations) | 4 | **64** |
| `f16` | 2 | **32** |

Those three counts are the whole density argument: the same 16-register vector operation consumes 128 `i4` values,
64 `i8`, or 32 `f16`. A kernel that dequantises to `f16` before the dot gives up 4x the values per instruction before
it has done any arithmetic.

## Bytes per group, with the metadata counted

| format | group | scale metadata | bytes / group | row | rb measured | census |
| --- | --: | --- | --: | --: | --: | --: |
| `Q8_0`  | 32  | 2 B `f16` | 34 | 1152 | --   | 1224 |
| `Q2_0`  | 64  | 2 B `f16` | 18 | 1152 | **324** | 324 |
| `NVFP4` | 64  | 4 x 1 B `UE4M3` | 36 | 1152 | **648** | 648 |
| `q8_K`  | 256 | 4 B `d` + 16 x `i16` | 292 | 2304 | **2628** | 2628 |

The `rb` column is not derived -- it is the row bytes the engine reports for the tensor at parse time, which is why the
census can fail: if the arithmetic stops matching the format, the gate says so.

## The tail that truncation drops

`1152 % 32 == 0` (36 whole groups) and `1152 % 256 == 144` -- **4.5 q8_K groups**. Quantising a 1152-value row through a
256-element group path leaves 144 values unstacked; they keep whatever the buffer held. Measured effect on this engine:
**374x relative error** versus the reference, while the kernel itself was correct and its own parity probe read 1e-07.

Two lessons that belong to the stacking axis rather than to any kernel:

1. A group size is a **contract with the row length**, and it must be checked (`wb_pack_group_fits` in WuBuHIVE), not
   assumed.
2. The right answer for a row that does not divide is a tail path that carries the **same exact arithmetic**, never a
   silent truncation, and never a wider group chosen because it is faster.

## External confirmation of the width argument

An independent engine (`llm.asm`, ~500 KB of pure NASM, Qwen3.5-35B-A3B on an RTX 3090) reports 1.24x-1.36x over
`llama.cpp`'s own `Q8_0` kernel using an **INT8 x INT8** inner loop (`vpmaddubsw` / `vpmaddwd`) with **FP16 block scales
through `vcvtph2ps`**, and 44-46 % over its CUDA path in bare metal. Same conclusion as the census: keep the codes packed,
keep the scale per group, and never materialise floats per element.
