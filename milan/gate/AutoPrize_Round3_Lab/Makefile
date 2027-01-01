CC = /usr/bin/cc
ARCH ?= native
FLAGS = -O3 -march=$(ARCH) -ffast-math -fno-math-errno -funroll-loops
LIB = $(shell python3 harness/blaspath.py)
CHECK = -DEXTERNAL_FP64 -O3 -march=native -fno-fast-math -Wall -Wextra -DDEFAULT_BLAS='"$(LIB)"'
.PHONY: all clean
all: build/bench
build:
	mkdir -p build
build/bench: harness/bench.c harness/blaspath.py Makefile build/ref64.o | build
	$(CC) $(CHECK) $< build/ref64.o -ldl -lm -o $@.tmp && mv $@.tmp $@
build/%.so: entries/%.c | build
	$(CC) $(FLAGS) -fPIC -shared $< -o $@
clean:
	rm -f build/bench build/duel build/four build/guard build/stress build/constants build/signs build/varied build/patchy build/ref64.o build/*.so build/asan-*
build/duel: harness/duel.c harness/bench.c Makefile build/ref64.o | build
	$(CC) $(CHECK) $< build/ref64.o -ldl -lm -o $@.tmp && mv $@.tmp $@
build/guard: harness/guard.c harness/bench.c Makefile build/ref64.o | build
	$(CC) $(CHECK) $< build/ref64.o -ldl -lm -o $@.tmp && mv $@.tmp $@
SANFLAGS = -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all
build/asan-bench: harness/bench.c Makefile build/ref64.o | build
	$(CC) $(CHECK) -O1 $(SANFLAGS) -no-pie $< build/ref64.o -ldl -lm -o $@.tmp && mv $@.tmp $@
build/asan-%.so: entries/%.c | build
	$(CC) $(FLAGS) -O1 $(SANFLAGS) -shared -fPIC $< -o $@

build/ref64.o: harness/ref64.c | build
	$(CC) -O3 -march=native -fno-fast-math -Wall -Wextra -c $< -o $@
build/stress: harness/stress.c harness/bench.c Makefile build/ref64.o | build
	$(CC) $(CHECK) $< build/ref64.o -ldl -lm -o $@
build/four: harness/duel.c harness/bench.c Makefile build/ref64.o | build
	$(CC) $(CHECK) -DSHAPE_COUNT=4 $< build/ref64.o -ldl -lm -o $@.tmp && mv $@.tmp $@
build/constants: harness/constants.c Makefile | build
	$(CC) -O3 -march=native -fno-fast-math -Wall -Wextra $< -ldl -lm -o $@.tmp && mv $@.tmp $@
build/signs: harness/signs.c Makefile | build
	$(CC) -O3 -march=native -fno-fast-math -Wall -Wextra $< -ldl -lm -o $@.tmp && mv $@.tmp $@
build/varied: harness/varied.c Makefile | build
	$(CC) -O3 -march=native -fno-fast-math -Wall -Wextra $< -ldl -lm -o $@.tmp && mv $@.tmp $@
build/patchy: harness/patchy.c Makefile | build
	$(CC) -O3 -march=native -fno-fast-math -Wall -Wextra $< -ldl -lm -o $@.tmp && mv $@.tmp $@
build/tiles: harness/tiles.c Makefile | build
	$(CC) -O3 -march=native -fno-fast-math -Wall -Wextra $< -ldl -lm -o $@.tmp && mv $@.tmp $@
build/paired-check: harness/paired_check.c harness/bench.c Makefile build/ref64.o | build
	$(CC) $(CHECK) $< build/ref64.o -ldl -lm -o $@.tmp && mv $@.tmp $@
build/ladder: harness/ladder.c harness/bench.c Makefile build/ref64.o | build
	$(CC) -O3 -march=native -fno-fast-math $< build/ref64.o -ldl -lm -o $@

build/stripes: extension/stripes.c harness/bench.c build/ref64.o Makefile | build
	$(CC) -O3 -march=native -fno-fast-math $< build/ref64.o -ldl -lm -o $@
build/hard: extension/hard.c Makefile | build
	$(CC) -O3 -march=native -fno-fast-math $< -ldl -lm -o $@

build/irregular: extension/irregular.c harness/bench.c build/ref64.o Makefile | build
	$(CC) -O3 -march=native -fno-fast-math $< build/ref64.o -ldl -lm -o $@
build/scale16: extension/scale16.c harness/bench.c Makefile | build
	$(CC) -O2 -ffp-contract=off $< -ldl -lm -o $@

build/bands build/sparse build/compare: build/%: harness/%.c harness/bench.c Makefile build/ref64.o | build
	$(CC) -O3 -march=native -fno-fast-math $< build/ref64.o -ldl -lm -o $@

build/oscillate build/sparse16 build/grain64: build/%: extension/%.c Makefile | build
	$(CC) -O2 -ffp-contract=off $< -ldl -lm -o $@

build/cancelrank: extension/cancelrank.c Makefile | build
	$(CC) -O3 -march=native -ffp-contract=off $< -ldl -lm -o $@

build/opposed: harness/opposed.c harness/bench.c Makefile build/ref64.o | build
	$(CC) -O3 -march=native -fno-fast-math $< build/ref64.o -ldl -lm -o $@
