CC ?= cc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

test: tests/f16_oracle tests/f16_wide
	./tests/f16_oracle --selftest
	./tests/f16_wide

tests/f16_oracle: tests/f16_oracle.c src/wubu_f16_bits.h
	$(CC) $(CFLAGS) -o $@ tests/f16_oracle.c -lm

# The ladder above binary32: f64 and f128, plus the slot container mode.
tests/f16_wide: tests/f16_wide.c src/wubu_f16_bits.h
	$(CC) $(CFLAGS) -o $@ tests/f16_wide.c -lm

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
	echo "all three mutants caught"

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
	rm -rf tests/f16_oracle tests/f16_wide mut tools/f16_bench

.PHONY: test mutants demo bench clean
