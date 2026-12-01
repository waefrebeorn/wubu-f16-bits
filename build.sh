#!/usr/bin/env bash
# build.sh - build and run every gate WITHOUT make.
#
# Why this exists: the Makefile assumes `make` is installed. On the Windows/MSYS2 box this was first
# validated on (Ryzen 5 3600, mingw-w64 gcc) there is no `make`, so the entire suite -- including the
# exhaustive proofs -- could not be built by the documented path. A test suite you cannot compile is a
# test suite that does not run, and a claim measured only on one toolchain is a claim about that
# toolchain.
#
# Usage:
#   ./build.sh              build everything, then run the correctness gates
#   ./build.sh --exhaustive also run the 2^32 f32 proof and the F16C window proof (slow)
#   ./build.sh --bench      also run the packing benchmark (numbers are machine-specific)
#
# Compiler: $CC (default: gcc). On MSYS2 use the mingw64 gcc explicitly, e.g.
#   CC=/c/msys64/mingw64/bin/gcc.exe ./build.sh --exhaustive

set -euo pipefail
cd "$(dirname "$0")"

CC="${CC:-gcc}"
CFLAGS="-O2 -std=c11 -Wall -Wextra"
OUT=build
mkdir -p "$OUT"

run_exhaustive=0
run_bench=0
for a in "$@"; do
    case "$a" in
        --exhaustive) run_exhaustive=1 ;;
        --bench)      run_bench=1 ;;
        *) echo "unknown argument: $a" >&2; exit 2 ;;
    esac
done

echo "== toolchain"
"$CC" --version | head -1

echo
echo "== building correctness gates"
# Same flags the Makefile uses, so a difference between the two paths is a difference in the inputs,
# not in the build recipe.
"$CC" $CFLAGS -I src -o "$OUT/f16_oracle"          tests/f16_oracle.c -lm
"$CC" $CFLAGS -I src -o "$OUT/f16_wide"            tests/f16_wide.c -lm
"$CC" $CFLAGS -I src -o "$OUT/f16_quant_slots"     tests/f16_quant_slots.c -lm
# The lane path, built twice: once with F16C, once forced onto the bit-exact fallback. -march=native is
# deliberately not used for the fallback build; the Makefile forces -mno-f16c -msse4.2 and the whole
# point is that both builds assert the same results.
"$CC" $CFLAGS -march=native -I src -o "$OUT/f16_lanes"     tests/f16_lanes.c -lm
"$CC" $CFLAGS -mno-f16c -msse4.2 -I src -o "$OUT/f16_lanes_bit" tests/f16_lanes.c -lm

echo "== building tools"
"$CC" $CFLAGS -I src -o "$OUT/f16_bench"      tools/f16_bench.c -lm      2>/dev/null || echo "   (f16_bench: skipped)"
"$CC" $CFLAGS -I src -o "$OUT/f16_pack_all"   tools/f16_pack_all.c -lm
if [ "$run_exhaustive" = 1 ]; then
    "$CC" $CFLAGS -I src -o "$OUT/f16_f32_exhaustive" tests/f16_f32_exhaustive.c -lm
    "$CC" $CFLAGS -march=native -I src -o "$OUT/f16_f16c_exhaustive" tests/f16_f16c_exhaustive.c -lm
fi

echo
echo "== correctness gates"
fail=0
for t in f16_oracle f16_wide f16_lanes f16_lanes_bit f16_quant_slots; do
    printf '%-18s ' "$t"
    if [ "$t" = "f16_oracle" ]; then
        out=$("$OUT/$t" --selftest 2>&1) || fail=1
        # The oracle reports its verdict inline ("... 0 failed") rather than a leading PASS line.
        if printf '%s\n' "$out" | grep -q '0 failed'; then line="PASS (0 failed)"; else line="FAIL"; fail=1; fi
    else
        out=$("$OUT/$t" 2>&1) || fail=1
        line=$(printf '%s\n' "$out" | grep -E '^(PASS|FAIL)' | tail -1 || true)
    fi
    echo "${line:-NO VERDICT}"
done

if [ "$run_exhaustive" = 1 ]; then
    echo
    echo "== exhaustive proofs (slow)"
    printf '%-18s ' "f32->f16 (2^32)";  "$OUT/f16_f32_exhaustive"  || fail=1
    printf '%-18s ' "F16C windows";     "$OUT/f16_f16c_exhaustive" || fail=1
fi

if [ "$run_bench" = 1 ]; then
    echo
    echo "== packing benchmark (machine-specific numbers)"
    "$OUT/f16_pack_all"
fi

echo
if [ "$fail" = 0 ]; then echo "ALL GATES PASSED"; else echo "GATES FAILED"; exit 1; fi
