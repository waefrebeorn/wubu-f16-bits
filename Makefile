CC ?= cc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

test: tests/f16_oracle tests/f16_wide tests/f16_lanes tests/f16_lanes_bit tests/f16_quant_slots
	./tests/f16_oracle --selftest
	./tests/f16_wide
	./tests/f16_lanes
	./tests/f16_lanes_bit
	./tests/f16_quant_slots

tests/f16_oracle: tests/f16_oracle.c src/wubu_f16_bits.h
	$(CC) $(CFLAGS) -o $@ tests/f16_oracle.c -lm

# The ladder above binary32: f64 and f128, plus the slot container mode.
tests/f16_wide: tests/f16_wide.c src/wubu_f16_bits.h
	$(CC) $(CFLAGS) -o $@ tests/f16_wide.c -lm

# The lane path, built twice: with F16C (vcvtph2ps/vcvtps2ph) and forced onto the bit-exact fallback. Same source,
# same assertions -- a fallback nobody compiles is a fallback nobody knows is broken.
tests/f16_lanes: tests/f16_lanes.c src/wubu_f16_bits.h
	$(CC) $(CFLAGS) -march=native -I src -o $@ tests/f16_lanes.c -lm

tests/f16_lanes_bit: tests/f16_lanes.c src/wubu_f16_bits.h
	$(CC) $(CFLAGS) -mno-f16c -msse4.2 -I src -o $@ tests/f16_lanes.c -lm

# Every quant format the brain reads: block size reconstructed from ggml's struct fields, tiling into 16-cell
# registers, slot expansion, and the fixed-scale range bound. A wrong block size shifts every following weight by
# one cell and the model still emits plausible tokens, which is exactly why this is a gate.
tests/f16_quant_slots: tests/f16_quant_slots.c src/wubu_f16_bits.h
	$(CC) $(CFLAGS) -I src -o $@ tests/f16_quant_slots.c -lm

# A gate that cannot fail is not a gate: each mutant must make the exhaustive test fail.
# Mutant sources live under mut/ so that ../src/wubu_f16_bits.h resolves exactly as it does for the real test.
mutants: tests/f16_oracle
	@set -e; mkdir -p mut; \
	sed 's/(exp + 112u)/(exp + 113u)/' src/wubu_f16_bits.h > mut/bias.h; \
	sed 's|../src/wubu_f16_bits.h|bias.h|' tests/f16_oracle.c > mut/m1.c; \
	$(CC) $(CFLAGS) -Imut -o mut/m1 mut/m1.c -lm; \
	if ./mut/m1 --selftest >/dev/null; then echo "MUTANT SURVIVED: exponent bias"; exit 1; else echo "caught: exponent bias"; fi; \
	sed 's/(113u - (uint32_t)shift)/(112u - (uint32_t)shift)/' src/wubu_f16_bits.h > mut/sub.h; \
	sed 's|../src/wubu_f16_bits.h|sub.h|' tests/f16_oracle.c > mut/m2.c; \
	$(CC) $(CFLAGS) -Imut -o mut/m2 mut/m2.c -lm; \
	if ./mut/m2 --selftest >/dev/null; then echo "MUTANT SURVIVED: subnormal offset"; exit 1; else echo "caught: subnormal offset"; fi; \
	sed 's/if (rem > 0x1000u || (rem == 0x1000u \&\& (mm \& 1u))) {/if (rem >= 0x1000u) {/' tests/f16_oracle.c > mut/m3.c; \
	$(CC) $(CFLAGS) -Imut -o mut/m3 mut/m3.c -lm; \
	if ./mut/m3 --selftest >/dev/null; then echo "MUTANT SURVIVED: round-half-up"; exit 1; else echo "caught: round-half-up"; fi; \
	sed 's/_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC/_MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC/' src/wubu_f16_bits.h > mut/lanes.h; \
	sed 's|"wubu_f16_bits.h"|"lanes.h"|' tests/f16_lanes.c > mut/m4.c; \
	$(CC) $(CFLAGS) -march=native -Imut -o mut/m4 mut/m4.c -lm; \
	if ./mut/m4 >/dev/null; then echo "MUTANT SURVIVED: f16c rounding mode"; exit 1; else echo "caught: f16c rounding mode"; fi; \
	sed 's/{ "IQ2_XXS",   16, 256,   66,/{ "IQ2_XXS",   16, 256,   64,/' tests/f16_quant_slots.c > mut/m5.c; \
	$(CC) $(CFLAGS) -I src -o mut/m5 mut/m5.c -lm; \
	if ./mut/m5 >/dev/null; then echo "MUTANT SURVIVED: quant block size"; exit 1; else echo "caught: quant block size"; fi; \
	echo "all five mutants caught"

demo: tests/f16_oracle
	@./tests/f16_oracle --bits 3C00
	@./tests/f16_oracle --bits 0001
	@./tests/f16_oracle --bits 03FF
	@./tests/f16_oracle --bits 0400
	@./tests/f16_oracle --bits 7BFF
	@./tests/f16_oracle --bits 7C00

bench: tools/f16_bench
	./tools/f16_bench

tools/f16_bench: tools/f16_bench.c src/wubu_f16_bits.h
	$(CC) $(CFLAGS) -D_POSIX_C_SOURCE=200809L -o $@ tools/f16_bench.c

clean:
	rm -rf tests/f16_oracle tests/f16_wide tests/f16_lanes tests/f16_lanes_bit tests/f16_quant_slots \
	       tests/f16_f32_exhaustive tests/f16_f16c_exhaustive tools/f16_pack_all tools/f16_regpack_bench mut tools/f16_bench tools/f16_f16c_bench tools/f16_lane_bench

.PHONY: test mutants demo bench bench-f16c bench-lane bench-regpack exhaustive-f32 exhaustive-f16c pack-all clean

# "f16 as a register within a register", measured per target. Two separate claims:
#   CPU: f16 SLOTS + vcvtph2ps -- pays only when the working set leaves cache (0.99x in L3, 1.40-1.50x in DRAM).
#   GPU: f16 PACKED LANES (HFMA2) -- pays everywhere the loop is f16-native (1.95x measured on the decode matvec).
bench-f16c: tools/f16_f16c_bench
	@./tools/f16_f16c_bench 1152
	@./tools/f16_f16c_bench 16384

tools/f16_f16c_bench: tools/f16_f16c_bench.c src/wubu_f16_bits.h
	$(CC) $(CFLAGS) -march=native -I src -D_POSIX_C_SOURCE=200809L -o $@ tools/f16_f16c_bench.c -lm

# Needs nvcc; -code=compute_80 emits PTX for the driver to JIT, because CUDA 12.0 predates sm_120 and a SASS-only
# binary fails with "no kernel image is available" while cudaDeviceSynchronize still reports success.
# The branchless encoder must equal the careful one over EVERY f32 pattern. 2^32 takes about 3 s on 16 threads, which
# is too slow for every `make test` run and trivial for a gate that runs on purpose.
# The CPU packing path, proved over the whole f32 domain: vcvtps2ph vs the integer encoder, all 2^32 patterns.
exhaustive-f16c: tests/f16_f16c_exhaustive
	@./tests/f16_f16c_exhaustive

tests/f16_f16c_exhaustive: tests/f16_f16c_exhaustive.c src/wubu_f16_bits.h
	$(CC) $(CFLAGS) -O3 -march=native -fopenmp -I src -D_POSIX_C_SOURCE=200809L -o $@ tests/f16_f16c_exhaustive.c -lm

exhaustive-f32: tests/f16_f32_exhaustive
	@./tests/f16_f32_exhaustive

tests/f16_f32_exhaustive: tests/f16_f32_exhaustive.c src/wubu_f16_bits.h
	$(CC) $(CFLAGS) -O3 -march=native -fopenmp -I src -o $@ tests/f16_f32_exhaustive.c -lm

# Pack every format, and compare packed throughput against fused decode+pack.
census: tools/register_stack_census
	./tools/register_stack_census

tools/register_stack_census: tools/register_stack_census.c
	$(CC) $(CFLAGS) -o $@ $<

pack-all: tools/f16_pack_all
	@./tools/f16_pack_all

tools/f16_pack_all: tools/f16_pack_all.c src/wubu_f16_bits.h
	$(CC) $(CFLAGS) -O3 -march=native -I src -D_POSIX_C_SOURCE=200809L -o $@ tools/f16_pack_all.c -lm

# Register packing: values per register, cycles per value, and the precision contract, in one table.
bench-regpack:
	@command -v nvcc >/dev/null || { echo "nvcc not installed: skipped"; exit 0; }
	nvcc -O3 -arch=compute_80 -code=compute_80 -DENABLE_BF16 -o tools/f16_regpack_bench tools/f16_regpack_bench.cu
	@./tools/f16_regpack_bench
# For a Turing target drop -DENABLE_BF16 and use -arch=compute_75 -code=compute_75: the bf16 row disappears rather
# than reporting a number the part cannot produce.

bench-lane:
	@command -v nvcc >/dev/null || { echo "nvcc not installed: GPU lane bench skipped"; exit 0; }
	nvcc -O3 -arch=compute_80 -code=compute_80 -o tools/f16_lane_bench tools/f16_lane_bench.cu
	@./tools/f16_lane_bench
