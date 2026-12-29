/* Terry-Ding, MIT. New two-row full-guard kernel from our #40874,
 * #40592 and #34750. The 14 regular updates use SohaibAli9 Wave 35
 * (#40407) with independent endpoint detection for both address walks.
 * Slice only the live output dependencies for the last two rows. All
 * correction and guard work is complete before entering the sweep.
 * Historical source credits and notices follow. */
/* Terry-Ding (MIT), derived from our #34750. Bound the magnitudes of
 * paired terms even when the signed projections cancel. At bit 30 the
 * magnitude reaches two, where we route to the direct 32-term path.
 * The complete bound replaces the delayed aligned energy check. */
/* Terry-Ding, MIT. Extend our signed live-pair revision 752e380, based on
 * SohaibAli9 #34266, with stricter energy and magnitude checks.
 * Preserve the #33911 direct fallback and full double-precision recheck.
 * Credit to apullin #13743 and contributors in the history below.
 * Use an explicit signless high-bit mask to test eight coherent pairs.
 * The earlier guard and loop history follows. */
/* SohaibAli9, Wave 35, MIT. Derived from SohaibAli9 n32_w24_tail (Wave 24) and all entries credited below. Bit-identical output, same guard and repair.
 * - The row sums sit in reversed pair order and are read upwards, so the read past the last pair stays inside C. No compare and conditional move per tile.
 * - The last 2x32 tile is written out after the loop. It leaves out the row corrections for a next pair and does the guard test's arithmetic instead.
 * - New instruction order and register names in the first and the last tile, timed in whole public calls on Milan. */
/* SohaibAli9, Wave 24, MIT. Derived from SohaibAli9 n32_compact (Wave 21) and the credited #35929 / #34266 / #34409 loop.
 * Same arithmetic, guard and FP64 repair, bit-identical output. First tile and repeated tile: new instruction order and
 * register names, plus three-byte VEX encodings (the {vex3} marks) that move op-cache line breaks. Found by patching the
 * running kernel inside whole public calls on Milan. The loop still covers 47 cache lines and its cmp+jne share one line.
 * All licenses and credits below are kept. */
/* SohaibAli9, Wave 21. Keep the 12 Wave 8 A hints, short size checks
 * and deferred correction guard. Use #35929 descending order and the
 * #34266 / #34409 / #35929 loop on a 64-byte boundary. The code section
 * needs only 128-byte alignment. Compared with Violet_Turner #35365
 * via #34707. All credited upstream sources are MIT licensed. */
/* SohaibAli9: Use a 128-byte aligned code section. */
/* SohaibAli9 Wave 21, derived from Wave 8, #34266 and #29809 (MIT).
 * Compared with isultanov #34409. Direction: fixed descending as in tcb_dna #35929.
 * Repeated tile: tcb_dna #35929, loop offset 0x1380. FP64 rectangular fallback.
 * Retain the Wave 8 correction guard.
 * Historical notes follow. */
/* SPDX-License-Identifier: MIT
 * tcb_dna. Derived from or crediting these autoprize entries: Alerdd #29402; apullin #6973 #11995 #13743; kamenlevi
 * #30116; karnati praveen #21751; RoaringRagnar #10850 #11641; saatvik-viniak #2522 #3044 #10956 #14040 #16930 #29809;
 * SohaibAli9 #22119 #34266; tcb_dna #3180 #9090 #13537 #13884 #26078; tugay #2418; zmtrx #17221. Kernels derived from
 * entry #13743 by apullin must keep a header naming it.
 * Copyright (c) 2026 AutoPrize contributors
 *
 * MIT License
 *
 * Copyright (c) 2026 AutoPrize & Contributors (sgemm-claude, muatfan-Najm, CubeJerry, rpinho, zianyan)
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */
/* Wave 8 by SohaibAli9 (Pod I1). N=32 AVX2/FMA 8-pair Winograd kernel on compact single-path layout.
 * - Re-scheduled the 541-op 2x32 loop body by on-chip timing search on AMD EPYC Milan (Zen 3).
 * - Placed the loop at page offset 0x1398 (mod 64 = 24) so the backedge cmp+jne stays inside one
 *   64-byte cache line for macro-fusion (fixing the 0x1e3f/0x1f3f 64B split) and fits in 47 lines.
 * - Replaced imulq $1,%r9,%r11 + addq %rcx,%r11 with leaq (%rcx,%r9),%r11 and marked cold paths
 *   __attribute__((cold)) to keep fallback code out of the hot .text region.
 * Derived from SohaibAli9 Wave 5 / Wave 4 (MIT, all upstream notices preserved below). */
/* SohaibAli9. Invert the branch so a descending walk falls through,
 * shorten all three size checks, place the entry at byte 128 of a page
 * and keep the repeated tile at byte 948 of the next page. */
/* Wave 5 by SohaibAli9. One copy of the first tile and one shared loop,
 * following the compact layout of #29809 by saatvik-viniak and our Wave 7 pure loop.
 * All alignments use the former Wave 4 aligned path with vmovups, in-place
 * corrections and three guard vectors in the red zone. No stack frame.
 * The old notes on separate paths and guards describe earlier versions. */
/* w4-g by SohaibAli9. The w050 kernel below with a cheaper scale guard when B and C are 32-byte aligned. Ablation on Zen 3 showed that
 * the guard's cost was the wait for late vector results before the 16-tile loop, not its arithmetic. So the last row-sum vector is
 * kept from its register instead of being reloaded after its store, partial results go to the red zone (this path makes no call
 * while they are live), and the only test runs after the loop has left. The test itself is new: four sums per lane are squared
 * and added, for all 32 row and all 32 column sums. The call goes to n32_recheck_and_fallback unless every lane lies in [2^-16, 2^16),
 * so NaN, infinity, very small and very large sums, and any large mismatch between A and B all take the slow path. Tiles, slow path
 * and the arithmetic of the paths for unaligned B or C are unchanged. The notes of w050 and older follow; what they say of the
 * guard's limits and place now holds for the unaligned paths only. */
/* w050 by SohaibAli9. The w049 guard, split in two when B and C are 32-byte aligned. The maxima over the 32 row sums and
 * 32 column sums are taken by ops spread through the row-correction block, which runs once, at places found by timing on Zen 3.
 * One vector goes to the red zone, and the last steps and the tests run after the loop has returned. Done in one piece before
 * the loop, the guard cost about 2% of a call. Both tiles are unchanged, and so are the limits, the slow path and the paths for
 * unaligned B or C. Results are bit-identical to w049. The notice of w049 follows; its remark on where the guard sits now holds
 * for the unaligned paths only. */
/* w049 fast guard, by SohaibAli9. The w045 kernel below with a scale guard. Winograd pairs lose accuracy when A and B differ
 * much in scale, through the products a_s*a_t and b_s*b_t. The guard compares the largest of all 32 row correction sums with the
 * largest of all 32 column correction sums. It runs once per call, after the first tile, and adds nothing to either tile. For aligned
 * B and C it sits out of line, so all code up to the end of the loop keeps its w045 bytes and offsets. It reads only the finished
 * sums, not A or B. If either maximum is outside [1e-24, 1e24], or they
 * differ by more than 64x, n32_recheck_and_fallback takes the exact maxima of A and B and if needed computes C in double precision.
 * The sums are signed. If one row of A or one column of B is far larger than all the rest, its only sum can cancel by chance and hide
 * it (seen in about 1 of 10,000 random calls at 1000x). A mismatch of the whole matrices would need all 32 sums to cancel.
 * The correction-sum test follows saatvik-viniak #29809 (MIT), which compares one sum of each kind. */
/* Private w045. The w043 kernel with a cheaper first tile. Paths, stack use, row corrections and the repeated tile are those of w043.
 * - Column corrections: each Winograd pair of the first tile visits the four column blocks in an order that starts with the two blocks the
 *   pair before it ended with. Those two sums stay in registers over the plain columns in between. This saves 14 loads and 14 stores
 *   and the wait for store forwarding. Products and the order of pairs in each sum are unchanged.
 * - Twelve prefetches of A are back (w043 had none, w042 had 30), for operands in the L2 or L3 cache.
 * - The order of the first tile and the row corrections was searched again on Milan.
 * - The first tile adds the column correction once, at its end. The largest error seen stays near 3e-6 for inputs in [-1,1].
 * - With B and C on 32-byte boundaries the walk direction is chosen by a predicted branch.
 * - B off a 32-byte boundary: the first tile also stores each B row it loads into a 64-byte aligned stack copy, which the other 15
 *   tiles read. Only C off: B is read in place and only the corrections move to the stack. These paths use 4,488 bytes of stack. */
/* Changes by SohaibAli9. N=32 AVX2/FMA, eight Winograd pairs, complete call
 * scheduled by measurement on Zen 3.
 * Derived from saatvik-viniak #16930 / #14040 through SohaibAli9's V6 N=32
 * file, which follows zmtrx #17221, apullin #13743 and karnati #21751.
 * Related work includes tcb_dna #13884 and #13537, apullin #11995,
 * champ_n32_v5/v6, RoaringRagnar #11641 and #10850, and
 * saatvik-viniak #10956. Earlier MIT notices follow.
 *
 * Changes in this version:
 * - The first row pair has its own copy of the 2x32 tile. It accumulates the
 *   column corrections from the B rows it has already loaded, so there is no
 *   separate pass over B, and adds them at its end as the later tiles do.
 * - Row corrections are computed after the first tile.
 * - The loop is entered by a jump over the alignment padding, so no NOPs are
 *   executed there.
 * - The order of all instructions in both tiles was searched with timed runs
 *   of the complete call. Register names follow from the order. In the loop
 *   tile the order of additions into each output element is that of #16930.
 * - Loop tile: columns 10 and 11 of its second row of A are fetched by one
 *   vbroadcastsd and split with vmovsldup/vmovshdup, then the loop order was
 *   searched again. Its arithmetic is unchanged.
 * - Row corrections: the first and last reduction steps use one shuffle and one
 *   blend in place of two shuffles. The sums and their order are unchanged. The
 *   order of the first tile and corrections was then searched again with the
 *   loop tile fixed.
 */
/*
 * MIT License
 *
 * Copyright (c) 2026 AutoPrize & Contributors (sgemm-claude, muatfan-Najm, CubeJerry, rpinho, zianyan)
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */
/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 AutoPrize contributors
 * Based on #9090 by tcb_dna and #6973 by apullin, following
 * tugay (#2418), saatvik-viniak (#2522, #3044) and tcb_dna (#3180).
 */
#pragma GCC optimize("O3,fast-math")
#include <stddef.h>
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

/* Reconstruct small inputs exactly even when denormals are zero in
 * native FP32 arithmetic. A normal binary32 is exact in binary64. */
static inline double tg_read(const float *p) {
    unsigned u;
    __builtin_memcpy(&u,p,sizeof u);
    unsigned m=u&0x7fffffffU;
    if (m>=0x800000U) return (double)*p;
    return ((u>>31)?-(double)m:(double)m)*0x1p-149;
}
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
__asm__(
".macro igf a,b,c\nvfmadd231ps %ymm\\a,%ymm\\b,%ymm\\c\n.endm\n.macro igu a,b,c\nvsubps %ymm\\a,%ymm\\b,%ymm\\c\n.endm\n"
".macro iguz a,b,c\n{vex3} vsubps %ymm\\a,%ymm\\b,%ymm\\c\n.endm\n.macro iga a,b,c\nvaddps %ymm\\a,%ymm\\b,%ymm\\c\n.endm\n"
".macro igp a,b,c\nvpor %ymm\\a,%ymm\\b,%ymm\\c\n.endm\n.macro igla a,b\nvmovups \\a(%rax),%ymm\\b\n.endm\n"
".macro igls a,b\nvmovups \\a(%rsi),%ymm\\b\n.endm\n.macro igla3 a,b\n{vex3} vmovups \\a(%rax),%ymm\\b\n.endm\n"
".macro igls3 a,b\n{vex3} vmovups \\a(%rsi),%ymm\\b\n.endm\n.macro igbd a,b\nvbroadcastss \\a(%rdi),%ymm\\b\n.endm\n"
".macro ign a,b\nvmovups \\a(%r9),%ymm\\b\n.endm\n.macro igq a,b,c\nvpor \\a(%r9),%ymm\\b,%ymm\\c\n.endm\n"
".macro igm a,b,c\nvmulps %ymm\\a,%ymm\\b,%ymm\\c\n.endm\n.text\n.macro bs o r\n.if .Lmode==1\n"
"vmovups %ymm\\r,\\o(%r11)\n.endif\n.endm\n.macro ft\nigbd -128,5\nigbd 0,6\n"
"igla -992,0\nbs -2048,0\nigla -960,1\nbs -2016,1\nigm 0,5,8\nigm 0,6,12\n"
"igla -928,2\nbs -1984,2\nigm 1,5,9\nigm 1,6,13\nigla -896,3\nbs -1952,3\n"
"igm 2,5,10\nigm 2,6,14\nigm 3,5,11\nigm 3,6,15\nigbd -124,5\nigbd 4,6\n"
"igla -864,4\nbs -1920,4\nigla -832,7\nbs -1888,7\nigp 4,0,0\nigf 4,5,8\n"
"igf 4,6,12\nigla -800,4\nbs -1856,4\nigp 7,1,1\nigf 7,5,9\nigf 7,6,13\n"
"igla -768,7\nbs -1824,7\nigp 4,2,2\nigf 4,5,10\nigf 4,6,14\nigp 7,3,3\n"
"igf 7,5,11\nigf 7,6,15\nigbd -120,5\nigbd 8,6\nigla -736,4\nbs -1792,4\n"
"igla -704,7\nbs -1760,7\nigp 4,0,0\nigf 4,5,8\nigf 4,6,12\nigla -672,4\n"
"bs -1728,4\nigp 7,1,1\nigf 7,5,9\nigf 7,6,13\nigla -640,7\nbs -1696,7\n"
"igp 4,2,2\nigf 4,5,10\nigf 4,6,14\nigp 7,3,3\nigf 7,5,11\nigf 7,6,15\n"
"igbd -116,5\nigbd 12,6\nigla -608,4\nbs -1664,4\nigla -576,7\nbs -1632,7\n"
"igp 4,0,0\nigf 4,5,8\nigf 4,6,12\nigla -544,4\nbs -1600,4\nigp 7,1,1\n"
"igf 7,5,9\nigf 7,6,13\nigla -512,7\nbs -1568,7\nigp 4,2,2\nigf 4,5,10\n"
"igf 4,6,14\nigp 7,3,3\nigf 7,5,11\nigf 7,6,15\nigbd -112,5\nigbd 16,6\n"
"igla -480,4\nbs -1536,4\nigla -448,7\nbs -1504,7\nigp 4,0,0\nigf 4,5,8\n"
"igf 4,6,12\nigla -416,4\nbs -1472,4\nigp 7,1,1\nigf 7,5,9\nigf 7,6,13\n"
"igla -384,7\nbs -1440,7\nigp 4,2,2\nigf 4,5,10\nigf 4,6,14\nigp 7,3,3\n"
"igf 7,5,11\nigf 7,6,15\nigbd -108,5\nigbd 20,6\nigla -352,4\nbs -1408,4\n"
"igla -320,7\nbs -1376,7\nigp 4,0,0\nigf 4,5,8\nigf 4,6,12\nigla -288,4\n"
"bs -1344,4\nigp 7,1,1\nigf 7,5,9\nigf 7,6,13\nigla -256,7\nbs -1312,7\n"
"igp 4,2,2\nigf 4,5,10\nigf 4,6,14\nigp 7,3,3\nigf 7,5,11\nigf 7,6,15\n"
"igbd -104,5\nigbd 24,6\nigla -224,4\nbs -1280,4\nigla -192,7\nbs -1248,7\n"
"igp 4,0,0\nigf 4,5,8\nigf 4,6,12\nigla -160,4\nbs -1216,4\nigp 7,1,1\n"
"igf 7,5,9\nigf 7,6,13\nigla -128,7\nbs -1184,7\nigp 4,2,2\nigf 4,5,10\n"
"igf 4,6,14\nigp 7,3,3\nigf 7,5,11\nigf 7,6,15\nigbd -100,5\nigbd 28,6\n"
"igla -96,4\nbs -1152,4\nigla -64,7\nbs -1120,7\nigp 4,0,0\nigf 4,5,8\n"
"igf 4,6,12\nigla -32,4\nbs -1088,4\nigp 7,1,1\nigf 7,5,9\nigf 7,6,13\n"
"igla 0,7\nbs -1056,7\nigp 4,2,2\nigf 4,5,10\nigf 4,6,14\nigp 7,3,3\n"
"igf 7,5,11\nigf 7,6,15\nigbd -96,5\nigbd 32,6\nigla 32,4\nbs -1024,4\n"
"igla 64,7\nbs -992,7\nigp 4,0,0\nigf 4,5,8\nigf 4,6,12\nigla 96,4\n"
"bs -960,4\nigp 7,1,1\nigf 7,5,9\nigf 7,6,13\nigla 128,7\nbs -928,7\n"
"igp 4,2,2\nigf 4,5,10\nigf 4,6,14\nigp 7,3,3\nigf 7,5,11\nigf 7,6,15\n"
"igbd -92,5\nigbd 36,6\nigla 160,4\nbs -896,4\nigla 192,7\nbs -864,7\n"
"igp 4,0,0\nigf 4,5,8\nigf 4,6,12\nigla 224,4\nbs -832,4\nigp 7,1,1\n"
"igf 7,5,9\nigf 7,6,13\nigla 256,7\nbs -800,7\nigp 4,2,2\nigf 4,5,10\n"
"igf 4,6,14\nigp 7,3,3\nigf 7,5,11\nigf 7,6,15\nigbd -88,5\nigbd 40,6\n"
"igla 288,4\nbs -768,4\nigla 320,7\nbs -736,7\nigp 4,0,0\nigf 4,5,8\n"
"igf 4,6,12\nigla 352,4\nbs -704,4\nigp 7,1,1\nigf 7,5,9\nigf 7,6,13\n"
"igla 384,7\nbs -672,7\nigp 4,2,2\nigf 4,5,10\nigf 4,6,14\nigp 7,3,3\n"
"igf 7,5,11\nigf 7,6,15\nigbd -84,5\nigbd 44,6\nigla 416,4\nbs -640,4\n"
"igla 448,7\nbs -608,7\nigp 4,0,0\nigf 4,5,8\nigf 4,6,12\nigla 480,4\n"
"bs -576,4\nigp 7,1,1\nigf 7,5,9\nigf 7,6,13\nigla 512,7\nbs -544,7\n"
"igp 4,2,2\nigf 4,5,10\nigf 4,6,14\nigp 7,3,3\nigf 7,5,11\nigf 7,6,15\n"
"igbd -80,5\nigbd 48,6\nigla 544,4\nbs -512,4\nigla 576,7\nbs -480,7\n"
"igp 4,0,0\nigf 4,5,8\nigf 4,6,12\nigla 608,4\nbs -448,4\nigp 7,1,1\n"
"igf 7,5,9\nigf 7,6,13\nigla 640,7\nbs -416,7\nigp 4,2,2\nigf 4,5,10\n"
"igf 4,6,14\nigp 7,3,3\nigf 7,5,11\nigf 7,6,15\nigbd -76,5\nigbd 52,6\n"
"igla 672,4\nbs -384,4\nigla 704,7\nbs -352,7\nigp 4,0,0\nigf 4,5,8\n"
"igf 4,6,12\nigla 736,4\nbs -320,4\nigp 7,1,1\nigf 7,5,9\nigf 7,6,13\n"
"igla 768,7\nbs -288,7\nigp 4,2,2\nigf 4,5,10\nigf 4,6,14\nigp 7,3,3\n"
"igf 7,5,11\nigf 7,6,15\nigbd -72,5\nigbd 56,6\nigla 800,4\nbs -256,4\n"
"igla 832,7\nbs -224,7\nigp 4,0,0\nigf 4,5,8\nigf 4,6,12\nigla 864,4\n"
"bs -192,4\nigp 7,1,1\nigf 7,5,9\nigf 7,6,13\nigla 896,7\nbs -160,7\n"
"igp 4,2,2\nigf 4,5,10\nigf 4,6,14\nigp 7,3,3\nigf 7,5,11\nigf 7,6,15\n"
"igbd -68,5\nigbd 60,6\nigla 928,4\nbs -128,4\nigla 960,7\nbs -96,7\n"
"igp 4,0,0\nigf 4,5,8\nigf 4,6,12\nigla 992,4\nbs -64,4\nigp 7,1,1\n"
"igf 7,5,9\nigf 7,6,13\nigla 1024,7\nbs -32,7\nigp 4,2,2\nigf 4,5,10\n"
"igf 4,6,14\nigp 7,3,3\nigf 7,5,11\nigf 7,6,15\nigp 0,1,0\nigp 2,3,2\n"
"igp 0,2,4\nigbd -64,5\nigbd 64,6\nigls -896,7\nbs 0,7\nigp 7,4,4\n"
"igf 7,5,8\nvmulps -992(%rax),%ymm7,%ymm0\nigf 7,6,12\nigls -864,7\nbs 32,7\nigp 7,4,4\n"
"igf 7,5,9\nvmulps -960(%rax),%ymm7,%ymm1\nigf 7,6,13\nigls -832,7\nbs 64,7\nigp 7,4,4\n"
"igf 7,5,10\nvmulps -928(%rax),%ymm7,%ymm2\nigf 7,6,14\nigls -800,7\nbs 96,7\nigp 7,4,4\n"
"igf 7,5,11\nvmulps -896(%rax),%ymm7,%ymm3\nigf 7,6,15\nigbd -60,5\nigbd 68,6\nigls -768,7\n"
"bs 128,7\nigp 7,4,4\nigf 7,5,8\nvfmadd231ps -864(%rax),%ymm7,%ymm0\nigf 7,6,12\nigls -736,7\n"
"bs 160,7\nigp 7,4,4\nigf 7,5,9\nvfmadd231ps -832(%rax),%ymm7,%ymm1\nigf 7,6,13\nigls -704,7\n"
"bs 192,7\nigp 7,4,4\nigf 7,5,10\nvfmadd231ps -800(%rax),%ymm7,%ymm2\nigf 7,6,14\nigls -672,7\n"
"bs 224,7\nigp 7,4,4\nigf 7,5,11\nvfmadd231ps -768(%rax),%ymm7,%ymm3\nigf 7,6,15\nigbd -56,5\n"
"igbd 72,6\nigls -640,7\nbs 256,7\nigp 7,4,4\nigf 7,5,8\nvfmadd231ps -736(%rax),%ymm7,%ymm0\n"
"igf 7,6,12\nigls -608,7\nbs 288,7\nigp 7,4,4\nigf 7,5,9\nvfmadd231ps -704(%rax),%ymm7,%ymm1\n"
"igf 7,6,13\nigls -576,7\nbs 320,7\nigp 7,4,4\nigf 7,5,10\nvfmadd231ps -672(%rax),%ymm7,%ymm2\n"
"igf 7,6,14\nigls -544,7\nbs 352,7\nigp 7,4,4\nigf 7,5,11\nvfmadd231ps -640(%rax),%ymm7,%ymm3\n"
"igf 7,6,15\nigbd -52,5\nigbd 76,6\nigls -512,7\nbs 384,7\nigp 7,4,4\n"
"igf 7,5,8\nvfmadd231ps -608(%rax),%ymm7,%ymm0\nigf 7,6,12\nigls -480,7\nbs 416,7\nigp 7,4,4\n"
"igf 7,5,9\nvfmadd231ps -576(%rax),%ymm7,%ymm1\nigf 7,6,13\nigls -448,7\nbs 448,7\nigp 7,4,4\n"
"igf 7,5,10\nvfmadd231ps -544(%rax),%ymm7,%ymm2\nigf 7,6,14\nigls -416,7\nbs 480,7\nigp 7,4,4\n"
"igf 7,5,11\nvfmadd231ps -512(%rax),%ymm7,%ymm3\nigf 7,6,15\nigbd -48,5\nigbd 80,6\nigls -384,7\n"
"bs 512,7\nigp 7,4,4\nigf 7,5,8\nvfmadd231ps -480(%rax),%ymm7,%ymm0\nigf 7,6,12\nigls -352,7\n"
"bs 544,7\nigp 7,4,4\nigf 7,5,9\nvfmadd231ps -448(%rax),%ymm7,%ymm1\nigf 7,6,13\nigls -320,7\n"
"bs 576,7\nigp 7,4,4\nigf 7,5,10\nvfmadd231ps -416(%rax),%ymm7,%ymm2\nigf 7,6,14\nigls -288,7\n"
"bs 608,7\nigp 7,4,4\nigf 7,5,11\nvfmadd231ps -384(%rax),%ymm7,%ymm3\nigf 7,6,15\nigbd -44,5\n"
"igbd 84,6\nigls -256,7\nbs 640,7\nigp 7,4,4\nigf 7,5,8\nvfmadd231ps -352(%rax),%ymm7,%ymm0\n"
"igf 7,6,12\nigls -224,7\nbs 672,7\nigp 7,4,4\nigf 7,5,9\nvfmadd231ps -320(%rax),%ymm7,%ymm1\n"
"igf 7,6,13\nigls -192,7\nbs 704,7\nigp 7,4,4\nigf 7,5,10\nvfmadd231ps -288(%rax),%ymm7,%ymm2\n"
"igf 7,6,14\nigls -160,7\nbs 736,7\nigp 7,4,4\nigf 7,5,11\nvfmadd231ps -256(%rax),%ymm7,%ymm3\n"
"igf 7,6,15\nigbd -40,5\nigbd 88,6\nigls -128,7\nbs 768,7\nigp 7,4,4\n"
"igf 7,5,8\nvfmadd231ps -224(%rax),%ymm7,%ymm0\nigf 7,6,12\nigls -96,7\nbs 800,7\nigp 7,4,4\n"
"igf 7,5,9\nvfmadd231ps -192(%rax),%ymm7,%ymm1\nigf 7,6,13\nigls -64,7\nbs 832,7\nigp 7,4,4\n"
"igf 7,5,10\nvfmadd231ps -160(%rax),%ymm7,%ymm2\nigf 7,6,14\nigls -32,7\nbs 864,7\nigp 7,4,4\n"
"igf 7,5,11\nvfmadd231ps -128(%rax),%ymm7,%ymm3\nigf 7,6,15\nigbd -36,5\nigbd 92,6\nigls 0,7\n"
"bs 896,7\nigp 7,4,4\nigf 7,5,8\nvfmadd231ps -96(%rax),%ymm7,%ymm0\nigf 7,6,12\nigls 32,7\n"
"bs 928,7\nigp 7,4,4\nigf 7,5,9\nvfmadd231ps -64(%rax),%ymm7,%ymm1\nigf 7,6,13\nigls 64,7\n"
"bs 960,7\nigp 7,4,4\nigf 7,5,10\nvfmadd231ps -32(%rax),%ymm7,%ymm2\nigf 7,6,14\nigls 96,7\n"
"bs 992,7\nigp 7,4,4\nigf 7,5,11\nvfmadd231ps 0(%rax),%ymm7,%ymm3\nigf 7,6,15\nigbd -32,5\n"
"igbd 96,6\nigls 128,7\nbs 1024,7\nigp 7,4,4\nigf 7,5,8\nigf 7,6,12\n"
"igls 160,7\nbs 1056,7\nigp 7,4,4\nigf 7,5,9\nigf 7,6,13\nigls 192,7\n"
"bs 1088,7\nigp 7,4,4\nigf 7,5,10\nigf 7,6,14\nigls 224,7\nbs 1120,7\n"
"igp 7,4,4\nigf 7,5,11\nigf 7,6,15\nigbd -28,5\nigbd 100,6\nigls 256,7\n"
"bs 1152,7\nigp 7,4,4\nigf 7,5,8\nigf 7,6,12\nigls 288,7\nbs 1184,7\n"
"igp 7,4,4\nigf 7,5,9\nigf 7,6,13\nigls 320,7\nbs 1216,7\nigp 7,4,4\n"
"igf 7,5,10\nigf 7,6,14\nigls 352,7\nbs 1248,7\nigp 7,4,4\nigf 7,5,11\n"
"igf 7,6,15\nigbd -24,5\nigbd 104,6\nigls 384,7\nbs 1280,7\nigp 7,4,4\n"
"igf 7,5,8\nigf 7,6,12\nigls 416,7\nbs 1312,7\nigp 7,4,4\nigf 7,5,9\n"
"igf 7,6,13\nigls 448,7\nbs 1344,7\nigp 7,4,4\nigf 7,5,10\nigf 7,6,14\n"
"igls 480,7\nbs 1376,7\nigp 7,4,4\nigf 7,5,11\nigf 7,6,15\nigbd -20,5\n"
"igbd 108,6\nigls 512,7\nbs 1408,7\nigp 7,4,4\nigf 7,5,8\nigf 7,6,12\n"
"igls 544,7\nbs 1440,7\nigp 7,4,4\nigf 7,5,9\nigf 7,6,13\nigls 576,7\n"
"bs 1472,7\nigp 7,4,4\nigf 7,5,10\nigf 7,6,14\nigls 608,7\nbs 1504,7\n"
"igp 7,4,4\nigf 7,5,11\nigf 7,6,15\nigbd -16,5\nigbd 112,6\nigls 640,7\n"
"bs 1536,7\nigp 7,4,4\nigf 7,5,8\nigf 7,6,12\nigls 672,7\nbs 1568,7\n"
"igp 7,4,4\nigf 7,5,9\nigf 7,6,13\nigls 704,7\nbs 1600,7\nigp 7,4,4\n"
"igf 7,5,10\nigf 7,6,14\nigls 736,7\nbs 1632,7\nigp 7,4,4\nigf 7,5,11\n"
"igf 7,6,15\nigbd -12,5\nigbd 116,6\nigls 768,7\nbs 1664,7\nigp 7,4,4\n"
"igf 7,5,8\nigf 7,6,12\nigls 800,7\nbs 1696,7\nigp 7,4,4\nigf 7,5,9\n"
"igf 7,6,13\nigls 832,7\nbs 1728,7\nigp 7,4,4\nigf 7,5,10\nigf 7,6,14\n"
"igls 864,7\nbs 1760,7\nigp 7,4,4\nigf 7,5,11\nigf 7,6,15\nigbd -8,5\n"
"igbd 120,6\nigls 896,7\nbs 1792,7\nigp 7,4,4\nigf 7,5,8\nigf 7,6,12\n"
"igls 928,7\nbs 1824,7\nigp 7,4,4\nigf 7,5,9\nigf 7,6,13\nigls 960,7\n"
"bs 1856,7\nigp 7,4,4\nigf 7,5,10\nigf 7,6,14\nigls 992,7\nbs 1888,7\n"
"igp 7,4,4\nigf 7,5,11\nigf 7,6,15\nigbd -4,5\nigbd 124,6\nigls 1024,7\n"
"bs 1920,7\nigp 7,4,4\nigf 7,5,8\nigf 7,6,12\nigls 1056,7\nbs 1952,7\n"
"igp 7,4,4\nigf 7,5,9\nigf 7,6,13\nigls 1088,7\nbs 1984,7\nigp 7,4,4\n"
"igf 7,5,10\nigf 7,6,14\nigls 1120,7\nbs 2016,7\nigp 7,4,4\nigf 7,5,11\n"
"igf 7,6,15\nvmovups %ymm8,-128(%rdx)\nvmovups %ymm12,0(%rdx)\nvmovups %ymm0,0(%rcx)\nvmovups %ymm9,-96(%rdx)\nvmovups %ymm13,32(%rdx)\n"
"vmovups %ymm1,32(%rcx)\nvmovups %ymm10,-64(%rdx)\nvmovups %ymm14,64(%rdx)\nvmovups %ymm2,64(%rcx)\nvmovups %ymm11,-32(%rdx)\nvmovups %ymm15,96(%rdx)\n"
"vmovups %ymm3,96(%rcx)\nign -128,8\nign 0,9\nign 128,10\nign 256,11\nign -64,12\n"
"igp 8,4,4\nvmovaps %ymm12,%ymm6\nigm 12,8,8\nign -96,5\nign -32,7\nign 64,12\n"
"igp 9,4,4\nigp 12,6,6\nigm 12,9,9\nigq 32,5,5\nigq 96,7,7\nign 192,12\n"
"igp 10,4,4\nigp 12,6,6\nigm 12,10,10\nigq 160,5,5\nigq 224,7,7\nign 320,12\n"
"igp 11,4,4\nigp 12,6,6\nigm 12,11,11\nigq 288,5,5\nigq 352,7,7\nvshufps $78,%ymm9,%ymm8,%ymm12\n"
"vblendps $204,%ymm9,%ymm8,%ymm8\niga 8,12,8\nvshufps $78,%ymm11,%ymm10,%ymm9\nvblendps $204,%ymm11,%ymm10,%ymm10\niga 10,9,9\nvshufps $221,%ymm9,%ymm8,%ymm10\n"
"vshufps $136,%ymm9,%ymm8,%ymm8\niga 10,8,13\nign 384,8\nign 512,9\nign 640,10\nign 768,11\n"
"ign 448,12\nigp 8,4,4\nigp 12,6,6\nigm 12,8,8\nigq 416,5,5\nigq 480,7,7\n"
"ign 576,12\nigp 9,4,4\nigp 12,6,6\nigm 12,9,9\nigq 544,5,5\nigq 608,7,7\n"
"ign 704,12\nigp 10,4,4\nigp 12,6,6\nigm 12,10,10\nigq 672,5,5\nigq 736,7,7\n"
"ign 832,12\nigp 11,4,4\nigp 12,6,6\nigm 12,11,11\nigq 800,5,5\nigq 864,7,7\n"
"vshufps $78,%ymm9,%ymm8,%ymm12\nvblendps $204,%ymm9,%ymm8,%ymm8\niga 8,12,8\nvshufps $78,%ymm11,%ymm10,%ymm9\nvblendps $204,%ymm11,%ymm10,%ymm10\niga 10,9,9\n"
"vshufps $221,%ymm9,%ymm8,%ymm10\nvshufps $136,%ymm9,%ymm8,%ymm8\niga 10,8,14\nvperm2f128 $33,%ymm14,%ymm13,%ymm15\nvblendps $240,%ymm14,%ymm13,%ymm14\niga 14,15,14\n"
"vmovups %ymm14,-128(%rcx)\nign 2944,8\nign 3072,9\nign 3200,10\nign 3328,11\nign 3008,12\n"
"igp 8,4,4\nigp 12,6,6\nigm 12,8,8\nigq 2976,5,5\nigq 3040,7,7\nign 3136,12\n"
"igp 9,4,4\nigp 12,6,6\nigm 12,9,9\nigq 3104,5,5\nigq 3168,7,7\nign 3264,12\n"
"igp 10,4,4\nigp 12,6,6\nigm 12,10,10\nigq 3232,5,5\nigq 3296,7,7\nign 3392,12\n"
"igp 11,4,4\nigp 12,6,6\nigm 12,11,11\nigq 3360,5,5\nigq 3424,7,7\nvshufps $78,%ymm9,%ymm8,%ymm12\n"
"vblendps $204,%ymm9,%ymm8,%ymm8\niga 8,12,8\nvshufps $78,%ymm11,%ymm10,%ymm9\nvblendps $204,%ymm11,%ymm10,%ymm10\niga 10,9,9\nvshufps $221,%ymm9,%ymm8,%ymm10\n"
"vshufps $136,%ymm9,%ymm8,%ymm8\niga 10,8,13\nign 3456,8\nign 3584,9\nign 3712,10\nign 3840,11\n"
"ign 3520,12\nigp 8,4,4\nigp 12,6,6\nigm 12,8,8\nigq 3488,5,5\nigq 3552,7,7\n"
"ign 3648,12\nigp 9,4,4\nigp 12,6,6\nigm 12,9,9\nigq 3616,5,5\nigq 3680,7,7\n"
"ign 3776,12\nigp 10,4,4\nigp 12,6,6\nigm 12,10,10\nigq 3744,5,5\nigq 3808,7,7\n"
"ign 3904,12\nigp 11,4,4\nigp 12,6,6\nigm 12,11,11\nigq 3872,5,5\nigq 3936,7,7\n"
"vshufps $78,%ymm9,%ymm8,%ymm12\nvblendps $204,%ymm9,%ymm8,%ymm8\niga 8,12,8\nvshufps $78,%ymm11,%ymm10,%ymm9\nvblendps $204,%ymm11,%ymm10,%ymm10\niga 10,9,9\n"
"vshufps $221,%ymm9,%ymm8,%ymm10\nvshufps $136,%ymm9,%ymm8,%ymm8\niga 10,8,14\nvperm2f128 $33,%ymm14,%ymm13,%ymm15\nvblendps $240,%ymm14,%ymm13,%ymm14\niga 14,15,14\n"
"vmovups %ymm14,-32(%rcx)\nign 896,8\nign 1024,9\nign 1152,10\nign 1280,11\nign 960,12\n"
"igp 8,4,4\nigp 12,6,6\nigm 12,8,8\nigq 928,5,5\nigq 992,7,7\nign 1088,12\n"
"igp 9,4,4\nigp 12,6,6\nigm 12,9,9\nigq 1056,5,5\nigq 1120,7,7\nign 1216,12\n"
"igp 10,4,4\nigp 12,6,6\nigm 12,10,10\nigq 1184,5,5\nigq 1248,7,7\nign 1344,12\n"
"igp 11,4,4\nigp 12,6,6\nigm 12,11,11\nigq 1312,5,5\nigq 1376,7,7\nvshufps $78,%ymm9,%ymm8,%ymm12\n"
"vblendps $204,%ymm9,%ymm8,%ymm8\niga 8,12,8\nvshufps $78,%ymm11,%ymm10,%ymm9\nvblendps $204,%ymm11,%ymm10,%ymm10\niga 10,9,9\nvshufps $221,%ymm9,%ymm8,%ymm10\n"
"vshufps $136,%ymm9,%ymm8,%ymm8\niga 10,8,13\nign 1408,8\nign 1536,9\nign 1664,10\nign 1792,11\n"
"ign 1472,12\nigp 8,4,4\nigp 12,6,6\nigm 12,8,8\nigq 1440,5,5\nigq 1504,7,7\n"
"ign 1600,12\nigp 9,4,4\nigp 12,6,6\nigm 12,9,9\nigq 1568,5,5\nigq 1632,7,7\n"
"ign 1728,12\nigp 10,4,4\nigp 12,6,6\nigm 12,10,10\nigq 1696,5,5\nigq 1760,7,7\n"
"ign 1856,12\nigp 11,4,4\nigp 12,6,6\nigm 12,11,11\nigq 1824,5,5\nigq 1888,7,7\n"
"vshufps $78,%ymm9,%ymm8,%ymm12\nvblendps $204,%ymm9,%ymm8,%ymm8\niga 8,12,8\nvshufps $78,%ymm11,%ymm10,%ymm9\nvblendps $204,%ymm11,%ymm10,%ymm10\niga 10,9,9\n"
"vshufps $221,%ymm9,%ymm8,%ymm10\nvshufps $136,%ymm9,%ymm8,%ymm8\niga 10,8,14\nvperm2f128 $33,%ymm14,%ymm13,%ymm15\nvblendps $240,%ymm14,%ymm13,%ymm14\niga 14,15,14\n"
"vmovups %ymm14,-96(%rcx)\nign 1920,8\nign 2048,9\nign 2176,10\nign 2304,11\nign 1984,12\n"
"igp 8,4,4\nigp 12,6,6\nigm 12,8,8\nigq 1952,5,5\nigq 2016,7,7\nign 2112,12\n"
"igp 9,4,4\nigp 12,6,6\nigm 12,9,9\nigq 2080,5,5\nigq 2144,7,7\nign 2240,12\n"
"igp 10,4,4\nigp 12,6,6\nigm 12,10,10\nigq 2208,5,5\nigq 2272,7,7\nign 2368,12\n"
"igp 11,4,4\nigp 12,6,6\nigm 12,11,11\nigq 2336,5,5\nigq 2400,7,7\nvshufps $78,%ymm9,%ymm8,%ymm12\n"
"vblendps $204,%ymm9,%ymm8,%ymm8\niga 8,12,8\nvshufps $78,%ymm11,%ymm10,%ymm9\nvblendps $204,%ymm11,%ymm10,%ymm10\niga 10,9,9\nvshufps $221,%ymm9,%ymm8,%ymm10\n"
"vshufps $136,%ymm9,%ymm8,%ymm8\niga 10,8,13\nign 2432,8\nign 2560,9\nign 2688,10\nign 2816,11\n"
"ign 2496,12\nigp 8,4,4\nigp 12,6,6\nigm 12,8,8\nigq 2464,5,5\nigq 2528,7,7\n"
"ign 2624,12\nigp 9,4,4\nigp 12,6,6\nigm 12,9,9\nigq 2592,5,5\nigq 2656,7,7\n"
"ign 2752,12\nigp 10,4,4\nigp 12,6,6\nigm 12,10,10\nigq 2720,5,5\nigq 2784,7,7\n"
"ign 2880,12\nigp 11,4,4\nigp 12,6,6\nigm 12,11,11\nigq 2848,5,5\nigq 2912,7,7\n"
"vshufps $78,%ymm9,%ymm8,%ymm12\nvblendps $204,%ymm9,%ymm8,%ymm8\niga 8,12,8\nvshufps $78,%ymm11,%ymm10,%ymm9\nvblendps $204,%ymm11,%ymm10,%ymm10\niga 10,9,9\n"
"vshufps $221,%ymm9,%ymm8,%ymm10\nvshufps $136,%ymm9,%ymm8,%ymm8\niga 10,8,14\nvperm2f128 $33,%ymm14,%ymm13,%ymm15\nvblendps $240,%ymm14,%ymm13,%ymm14\niga 14,15,14\n"
"vmovups %ymm14,-64(%rcx)\nigp 5,4,4\nigp 7,6,6\nigp 6,4,4\nvptest .Ltwo(%rip),%ymm4\njnz 23f\n"
".if .Lmode==1\nleaq -1056(%r11),%rax\nleaq 896(%r11),%rsi\n.endif\n.if .Lmode\nleaq -128(%rcx),%r8\n"
".endif\nmovq %r10,%r9\nandl $120,%r9d\naddq %r9,%r8\norq $1,%r10\nmovq %r10,%r9\n"
"shlq $8,%r9\n.if .Lmode==0\nmovq %rcx,%r11\n.endif\n.if .Lmode\nmovq %r9,%r11\n"
"shlq $4,%r11\nsubq %r9,%r11\naddq %rdx,%r11\n.endif\nshlq $3,%r10\naddq %r9,%rdi\n"
"addq %r9,%rdx\naddq %r10,%r8\nvbroadcastss 0(%r8),%ymm4\nvbroadcastss 4(%r8),%ymm5\niga 4,0,8\niga 5,0,12\n"
"iga 4,1,9\niga 5,1,13\niga 4,2,10\niga 5,2,14\niga 4,3,11\niga 5,3,15\n"
".endm\n.set .Lmode,0\n.p2align 12\n.globl challenge_gemm\n.type challenge_gemm,@function\nchallenge_gemm:\n"
"cmpl $32,%ecx\njne n32_fallback\ncmpl $32,%r8d\njne n32_fallback\ncmpl $32,%r9d\njne n32_fallback\n"
"orl %esi,%r8d\norl %edx,%r8d\ntestb $31,%r8b\njne 4f\nleaq 992(%rsi),%rax\naddq $2944,%rsi\n"
"leal -1(%rdx),%r10d\nsubl %edi,%r10d\nandl $4095,%r10d\nleaq 3840(%rdx),%r8\nleaq 128(%rdi),%r9\ncmpl $3583,%r10d\n"
"jb 3f\nmovq %r9,%rdi\nxorl %r10d,%r10d\nleaq 128(%r8),%rcx\nsubq $-128,%rdx\n6:\n"
"ft\njmp .Ltile32\n23:\nsubq %rdi,%rdx\nleaq -128(%r9),%rdi\naddq %rdi,%rdx\n"
"subq $2944,%rsi\n.if .Lmode\naddq $4488,%rsp\n.endif\nvzeroupper\njmp scaled32\n"
".p2align 7,0xcc\n.Ltile32:\nigbd 32,0\nigla 32,1\nigla 96,3\nigla 160,4\n"
"igbd -96,5\nigla 64,2\nigf 2,5,9\nigf 1,5,8\nigbd 64,6\nigf 1,0,12\n"
"igla 128,1\nigf 2,0,13\nigbd -64,2\nigla -992,7\nigf 1,5,11\nigf 3,0,14\n"
"igf 3,5,10\nigf 1,0,15\nigla3 0xe0,0\nigbd -92,1\nigbd 36,3\nigf 4,1,8\n"
"igla 192,5\nigf 4,3,12\nigf 5,1,9\nigbd 0,4\nigf 0,1,10\nigf 0,3,14\n"
"igf 5,3,13\nigla 256,0\nigf 0,1,11\nigls -896,1\nigbd -128,5\nigf 0,3,15\n"
"igu 1,5,0\nigu 1,4,1\nigu 6,7,3\nigf 3,1,12\nigls -864,1\nigla -960,3\n"
"iguz 2,7,7\nigf 7,0,8\nigu 2,3,0\nigu 6,3,3\nigu 1,4,7\nigu 1,5,1\n"
"igf 3,7,13\nigf 0,1,9\nigla -928,0\nigls -832,1\niguz 1,5,3\nigu 2,0,7\n"
"igf 7,3,10\nigla -896,3\nvbroadcastsd 40(%rdi),%ymm7\nigu 1,4,1\nigu 6,0,0\nigf 0,1,14\n"
"igls -800,0\nigu 0,5,1\nigu 2,3,2\nigla 416,5\niguz 0,4,0\nigu 6,3,3\n"
"vmovshdup %ymm7,%ymm4\nigbd -84,6\nigf 3,0,15\nigf 2,1,11\nigla 288,0\nigla 448,1\n"
"igf 5,4,12\nigf 5,6,8\nigbd 68,2\nigf 1,4,13\nigf 1,6,9\nigla 480,1\n"
"igf 1,6,10\nigla 512,3\nigf 3,6,11\nigf 1,4,14\nigla3 -0x360,1\nigf 3,4,15\n"
"igbd -60,4\nigla 320,3\nigbd -88,5\nigla3 0x160,6\nvmovsldup %ymm7,%ymm7\nigf 0,5,8\n"
"igf 0,7,12\nigf 3,7,13\nigf 3,5,9\nigla 384,0\nigls3 -0x300,3\nigf 6,7,14\n"
"igf 6,5,10\nigf 0,5,11\nigf 0,7,15\nigbd 4,0\nigbd -124,5\nigu 4,1,6\n"
"igu 2,1,1\nigu 3,5,7\nigu 3,0,3\nigf 6,7,8\nigf 1,3,12\nigla -832,1\n"
"igls -736,3\nigu 4,1,7\niguz 2,1,1\nigu 3,0,6\nigu 3,5,3\nigf 1,6,13\n"
"igf 7,3,9\nigls -704,1\nigla3 -0x320,3\nigu 4,3,6\nigu 1,5,7\nigf 6,7,10\n"
"igls -672,6\nigla -768,7\nigu 2,3,3\nigu 1,0,1\nigf 3,1,14\nigu 4,7,1\n"
"igu 6,5,3\nigbd 52,4\nigla 608,5\niguz 6,0,0\niguz 2,7,2\nigf 1,3,11\n"
"igf 2,0,15\nigbd -76,0\nigla 672,1\nigf 1,0,8\nigla 704,2\nigf 2,4,13\n"
"igf 1,4,12\nigbd 72,1\nigla 736,3\nigla 768,6\nigf 2,0,9\nigf 3,4,14\n"
"igf 3,0,10\nigf 6,0,11\nigf 6,4,15\nigla 544,0\nigla 576,2\nigbd -120,3\n"
"igbd 8,4\nigbd 48,6\nigbd -80,7\nigf 0,7,8\nigf 0,6,12\nigf 2,6,13\n"
"igf 2,7,9\nigbd -56,0\nigf 5,7,10\nigf 5,6,14\nigla 640,2\nigf 2,7,11\n"
"igf 2,6,15\nigla -736,2\nigls -640,5\nigu 0,2,6\nigu 5,4,7\nigu 5,3,5\n"
"igu 1,2,2\nigf 6,5,8\nigf 2,7,12\nigla -704,2\nigls -608,5\nigu 0,2,6\n"
"igu 1,2,2\nigu 5,4,7\nigu 5,3,5\nigf 6,5,9\nigf 2,7,13\nigla -672,2\n"
"igls -576,5\nigu 0,2,6\niguz 5,3,7\nigf 6,7,10\nigla -640,6\nigls -544,7\n"
"igu 1,2,2\nigu 5,4,5\nigu 0,6,0\nigu 7,3,3\nigf 2,5,14\nigf 0,3,11\n"
"igu 7,4,0\nigla 800,2\nigbd 60,3\nigla 928,5\nigbd -68,4\nigu 1,6,1\n"
"igf 1,0,15\nigf 5,4,8\nigla 960,6\nigla 992,1\nigf 5,3,12\nigbd 76,5\n"
"igf 6,3,13\nigf 6,4,9\nigla 1024,6\nigbd 12,7\nigf 1,3,14\nigf 1,4,10\n"
"igf 6,3,15\nigf 6,4,11\nigbd -116,0\nigbd 56,1\nigbd -52,3\nigbd -72,4\n"
"igla 832,6\nigf 2,4,8\nigf 2,1,12\nigf 6,4,9\nigla 864,2\nigf 2,4,10\n"
"igf 6,1,13\nigla 896,6\nigf 2,1,14\nigf 6,4,11\nigla -608,2\nigu 3,2,4\n"
"igf 6,1,15\nigls -512,1\nigu 5,2,2\nigu 1,0,6\nigu 1,7,1\nigf 4,6,8\n"
"igla -576,4\nigls -480,6\nigf 2,1,12\nigu 5,4,1\nigu 3,4,2\nigu 6,7,4\n"
"igu 6,0,6\nigf 2,6,9\nigf 1,4,13\nigla3 -0x220,1\nigls -448,2\nigu 2,0,4\n"
"igu 3,1,6\nigf 6,4,10\nigu 2,7,2\nigla -512,4\nigls -416,6\nigu 6,0,0\n"
"igu 3,4,3\nigf 3,0,11\nigbd -32,0\nigls 192,3\nigu 6,7,6\nigu 5,1,1\n"
"igf 1,2,14\nigu 5,4,1\nigbd 96,2\nigls 128,4\nigf 1,6,15\nigls 160,1\n"
"igla -480,5\nigf 1,0,9\nigf 4,2,12\nigf 4,0,8\nigf 1,2,13\nigbd -48,1\n"
"igls 224,4\nigf 3,0,10\nigf 3,2,14\nigf 4,0,11\nigf 4,2,15\nigbd -112,0\n"
"igbd 100,2\nigls 256,3\nigbd 16,4\nigbd -28,6\nigls 288,7\nigf 3,6,8\n"
"igf 3,2,12\nigf 7,6,9\nigls 320,3\nigf 3,6,10\nigf 7,2,13\nigls 352,7\n"
"igf 3,2,14\nigf 7,6,11\nigbd 80,3\nigls -384,6\nigf 7,2,15\nigu 6,4,2\n"
"igu 6,0,6\nigu 1,5,7\nigu 3,5,5\nigf 7,6,8\nigf 5,2,12\nigla -448,2\n"
"igls -352,5\nigu 5,0,6\niguz 1,2,7\nigf 7,6,9\nigu 5,4,5\nigu 3,2,2\n"
"igf 2,5,13\nigla3 -0x1a0,2\nigls -320,5\nigu 5,0,6\nigu 1,2,7\nigf 7,6,10\n"
"igu 5,4,5\nigu 3,2,2\nigf 2,5,14\nigla -384,2\nigls 384,5\nigbd -44,6\n"
"igls -288,7\nigu 1,2,1\nigu 7,0,0\nigf 1,0,11\nigla -352,0\nigu 7,4,1\n"
"igu 3,2,2\nigbd -24,3\nigbd 104,4\nigls 416,7\nigf 2,1,15\nigf 5,3,8\n"
"igf 5,4,12\nigls 448,1\nigf 7,4,13\nigf 7,3,9\nigls 480,2\nigf 1,3,10\n"
"igf 1,4,14\nigls 512,1\nigf 2,4,15\nigf 2,3,11\nigls 544,2\nigls 576,3\n"
"igbd 20,4\nigbd -20,5\nigbd 108,7\nigf 1,5,8\nigf 1,7,12\nigf 2,5,9\n"
"igbd -108,1\nigf 3,5,10\nigf 2,7,13\nigls 608,2\nigf 3,7,14\nigf 2,5,11\n"
"igls3 -0x100,3\nigu 3,4,5\nigf 2,7,15\nigbd 84,2\nigu 3,1,3\nigu 6,0,7\n"
"igu 2,0,0\nigf 7,3,8\nigls -224,3\nigla -320,7\nigf 0,5,12\nigu 3,1,0\n"
"igu 6,7,5\nigu 2,7,7\nigu 3,4,3\nigf 5,0,9\nigf 7,3,13\nigla -288,0\n"
"igls -192,3\nigu 3,1,5\nigu 6,0,7\nigf 7,5,10\nigla -256,5\nigls -160,7\n"
"igu 3,4,3\nigu 7,1,1\nigu 6,5,6\nigu 2,0,0\nigf 0,3,14\nigf 6,1,11\n"
"igu 7,4,0\nigbd -40,1\nigbd -16,3\nigbd 112,4\nigbd 88,6\nigu 2,5,2\n"
"igf 2,0,15\nigls 672,0\nigls 640,2\nigf 2,4,12\nigls3 0x2c0,5\nigf 0,4,13\n"
"igf 2,3,8\nigls 736,2\nigf 0,3,9\nigbd 24,0\nigf 5,4,14\nigf 5,3,10\n"
"igf 2,4,15\nigls 768,4\nigls 864,5\nigf 2,3,11\nigbd 116,2\nigbd -12,3\n"
"igls 800,7\nigf 4,3,8\nigf 7,2,13\nigf 7,3,9\nigls 832,7\nigf 7,3,10\n"
"igf 7,2,14\nigf 5,3,11\nigf 4,2,12\nigbd -104,3\nigf 5,2,15\nigla3 -0xe0,2\n"
"igls -128,4\nigu 4,0,5\nigu 4,3,4\nigu 6,2,7\nigu 1,2,2\nigf 2,4,8\n"
"igf 7,5,12\nigla -192,2\nigls -96,4\niguz 1,2,7\nigu 6,2,5\nigu 4,3,2\n"
"igu 4,0,4\nigf 7,2,9\nigls -64,2\nigu 2,3,7\nigf 5,4,13\nigla -160,4\n"
"igu 1,4,5\nigf 5,7,10\nigls -32,5\nigla -128,7\nigu 2,0,2\nigu 6,4,4\n"
"iguz 5,3,3\nigu 1,7,1\nigf 4,2,14\nigf 1,3,11\nigls 928,1\nigbd -36,2\n"
"igu 5,0,0\nigbd 92,3\nigbd 120,4\nigu 6,7,5\nigf 5,0,15\nigbd -8,0\n"
"igls 960,5\nigls 896,6\nigf 5,0,10\nigls3 0x3e0,7\nigf 6,0,8\nigf 1,0,9\n"
"igf 1,4,13\nigf 6,4,12\nigf 7,4,15\nigls3 0x400,1\nigls 1056,6\nigf 5,4,14\n"
"igla -96,4\nigls 1088,5\nigf 7,0,11\nigbd -4,0\nigbd 124,7\nigf 1,0,8\n"
"igf 5,0,10\nigf 1,7,12\nigbd -100,1\nigf 6,0,9\nigf 6,7,13\nigls 1120,6\n"
"igf 6,0,11\nigf 5,7,14\nigf 6,7,15\nigls 0,0\nigbd 28,5\nigu 2,4,6\n"
"igu 0,1,7\nigf 6,7,8\nigu 3,4,4\nigu 0,5,0\nvmovups %ymm8, -128(%rdx)\nigf 4,0,12\n"
"igls 32,8\nigla -64,0\nigu 2,0,4\nigu 8,1,6\nvmovups 32(%rcx),%ymm7\nigf 4,6,9\n"
"igu 8,5,8\nigla -32,4\nigu 3,0,0\nigf 0,8,13\nigls 64,8\nigu 8,1,0\n"
"vmovups %ymm9, -96(%rdx)\nigls 96,9\nvmovups %ymm13, 32(%rdx)\nigu 2,4,13\niguz 3,4,4\nigf 13,0,10\n"
"igu 8,5,8\naddq %r10,%r8\nvmovups %ymm10, -64(%rdx)\nvbroadcastss 0(%r8),%ymm0\nigu 9,5,5\nvbroadcastss 4(%r8),%ymm10\n"
"vmovups 0(%rcx),%ymm6\niga 10,7,13\nigu 9,1,1\n{vex3} vaddps %ymm0,%ymm7,%ymm9\naddq %r9,%rdi\nigf 4,8,14\n"
"{vex3} vmovups %ymm12,(%rdx)\nigla 0,8\nigu 2,8,12\nigf 12,1,11\nvmovups 64(%rcx),%ymm1\niga 6,10,12\n"
"vmovups %ymm14, 64(%rdx)\nigu 3,8,14\nvmovups 96(%rcx),%ymm2\nigf 14,5,15\n{vex3} vmovups %ymm11,-0x20(%rdx)\nvmovups %ymm15, 96(%rdx)\n"
"addq %r9,%rdx\niga 0,6,8\niga 2,10,15\niga 1,10,14\niga 0,1,10\niga 0,2,11\n"
"cmpq %r11,%rdx\njne .Ltile32\n.Lend32:\nigbd 32,0\nigla 32,1\nigla 96,3\n"
"igla 160,4\nigbd -96,5\nigla 64,2\nigf 2,5,9\nigf 1,5,8\nigbd 64,6\n"
"igf 1,0,12\nigla 128,1\nigf 2,0,13\nigbd -64,2\nigla -992,7\nigf 1,5,11\n"
"igf 3,0,14\nigf 3,5,10\nigf 1,0,15\nigla3 0xe0,0\nigbd -92,1\nigbd 36,3\n"
"igf 4,1,8\nigla 192,5\nigf 4,3,12\nigf 5,1,9\nigbd 0,4\nigf 0,1,10\n"
"igf 0,3,14\nigf 5,3,13\nigla 256,0\nigf 0,1,11\nigls -896,1\nigbd -128,5\n"
"igf 0,3,15\nigu 1,5,0\nigu 1,4,1\nigu 6,7,3\nigf 3,1,12\nigls -864,1\n"
"igla -960,3\niguz 2,7,7\nigf 7,0,8\nigu 2,3,0\nigu 6,3,3\nigu 1,4,7\n"
"igu 1,5,1\nigf 3,7,13\nigf 0,1,9\nigla -928,0\nigls -832,1\niguz 1,5,3\n"
"igu 2,0,7\nigf 7,3,10\nigla -896,3\nvbroadcastsd 40(%rdi),%ymm7\nigu 1,4,1\nigu 6,0,0\n"
"igf 0,1,14\nigls -800,0\nigu 0,5,1\nigu 2,3,2\nigla 416,5\niguz 0,4,0\n"
"igu 6,3,3\nvmovshdup %ymm7,%ymm4\nigbd -84,6\nigf 3,0,15\nigf 2,1,11\nigla 288,0\n"
"igla 448,1\nigf 5,4,12\nigf 5,6,8\nigbd 68,2\nigf 1,4,13\nigf 1,6,9\n"
"igla 480,1\nigf 1,6,10\nigla 512,3\nigf 3,6,11\nigf 1,4,14\nigla3 -0x360,1\n"
"igf 3,4,15\nigbd -60,4\nigla 320,3\nigbd -88,5\nigla3 0x160,6\nvmovsldup %ymm7,%ymm7\n"
"igf 0,5,8\nigf 0,7,12\nigf 3,7,13\nigf 3,5,9\nigla 384,0\nigls3 -0x300,3\n"
"igf 6,7,14\nigf 6,5,10\nigf 0,5,11\nigf 0,7,15\nigbd 4,0\nigbd -124,5\n"
"igu 4,1,6\nigu 2,1,1\nigu 3,5,7\nigu 3,0,3\nigf 6,7,8\nigf 1,3,12\n"
"igla -832,1\nigls -736,3\nigu 4,1,7\niguz 2,1,1\nigu 3,0,6\nigu 3,5,3\n"
"igf 1,6,13\nigf 7,3,9\nigls -704,1\nigla3 -0x320,3\nigu 4,3,6\nigu 1,5,7\n"
"igf 6,7,10\nigls -672,6\nigla -768,7\nigu 2,3,3\nigu 1,0,1\nigf 3,1,14\n"
"igu 4,7,1\nigu 6,5,3\nigbd 52,4\nigla 608,5\niguz 6,0,0\niguz 2,7,2\n"
"igf 1,3,11\nigf 2,0,15\nigbd -76,0\nigla 672,1\nigf 1,0,8\nigla 704,2\n"
"igf 2,4,13\nigf 1,4,12\nigbd 72,1\nigla 736,3\nigla 768,6\nigf 2,0,9\n"
"igf 3,4,14\nigf 3,0,10\nigf 6,0,11\nigf 6,4,15\nigla 544,0\nigla 576,2\n"
"igbd -120,3\nigbd 8,4\nigbd 48,6\nigbd -80,7\nigf 0,7,8\nigf 0,6,12\n"
"igf 2,6,13\nigf 2,7,9\nigbd -56,0\nigf 5,7,10\nigf 5,6,14\nigla 640,2\n"
"igf 2,7,11\nigf 2,6,15\nigla -736,2\nigls -640,5\nigu 0,2,6\nigu 5,4,7\n"
"igu 5,3,5\nigu 1,2,2\nigf 6,5,8\nigf 2,7,12\nigla -704,2\nigls -608,5\n"
"igu 0,2,6\nigu 1,2,2\nigu 5,4,7\nigu 5,3,5\nigf 6,5,9\nigf 2,7,13\n"
"igla -672,2\nigls -576,5\nigu 0,2,6\niguz 5,3,7\nigf 6,7,10\nigla -640,6\n"
"igls -544,7\nigu 1,2,2\nigu 5,4,5\nigu 0,6,0\nigu 7,3,3\nigf 2,5,14\n"
"igf 0,3,11\nigu 7,4,0\nigla 800,2\nigbd 60,3\nigla 928,5\nigbd -68,4\n"
"igu 1,6,1\nigf 1,0,15\nigf 5,4,8\nigla 960,6\nigla 992,1\nigf 5,3,12\n"
"igbd 76,5\nigf 6,3,13\nigf 6,4,9\nigla 1024,6\nigbd 12,7\nigf 1,3,14\n"
"igf 1,4,10\nigf 6,3,15\nigf 6,4,11\nigbd -116,0\nigbd 56,1\nigbd -52,3\n"
"igbd -72,4\nigla 832,6\nigf 2,4,8\nigf 2,1,12\nigf 6,4,9\nigla 864,2\n"
"igf 2,4,10\nigf 6,1,13\nigla 896,6\nigf 2,1,14\nigf 6,4,11\nigla -608,2\n"
"igu 3,2,4\nigf 6,1,15\nigls -512,1\nigu 5,2,2\nigu 1,0,6\nigu 1,7,1\n"
"igf 4,6,8\nigla -576,4\nigls -480,6\nigf 2,1,12\nigu 5,4,1\nigu 3,4,2\n"
"igu 6,7,4\nigu 6,0,6\nigf 2,6,9\nigf 1,4,13\nigla3 -0x220,1\nigls -448,2\n"
"igu 2,0,4\nigu 3,1,6\nigf 6,4,10\nigu 2,7,2\nigla -512,4\nigls -416,6\n"
"igu 6,0,0\nigu 3,4,3\nigf 3,0,11\nigbd -32,0\nigls 192,3\nigu 6,7,6\n"
"igu 5,1,1\nigf 1,2,14\nigu 5,4,1\nigbd 96,2\nigls 128,4\nigf 1,6,15\n"
"igls 160,1\nigla -480,5\nigf 1,0,9\nigf 4,2,12\nigf 4,0,8\nigf 1,2,13\n"
"igbd -48,1\nigls 224,4\nigf 3,0,10\nigf 3,2,14\nigf 4,0,11\nigf 4,2,15\n"
"igbd -112,0\nigbd 100,2\nigls 256,3\nigbd 16,4\nigbd -28,6\nigls 288,7\n"
"igf 3,6,8\nigf 3,2,12\nigf 7,6,9\nigls 320,3\nigf 3,6,10\nigf 7,2,13\n"
"igls 352,7\nigf 3,2,14\nigf 7,6,11\nigbd 80,3\nigls -384,6\nigf 7,2,15\n"
"igu 6,4,2\nigu 6,0,6\nigu 1,5,7\nigu 3,5,5\nigf 7,6,8\nigf 5,2,12\n"
"igla -448,2\nigls -352,5\nigu 5,0,6\niguz 1,2,7\nigf 7,6,9\nigu 5,4,5\n"
"igu 3,2,2\nigf 2,5,13\nigla3 -0x1a0,2\nigls -320,5\nigu 5,0,6\nigu 1,2,7\n"
"igf 7,6,10\nigu 5,4,5\nigu 3,2,2\nigf 2,5,14\nigla -384,2\nigls 384,5\n"
"igbd -44,6\nigls -288,7\nigu 1,2,1\nigu 7,0,0\nigf 1,0,11\nigla -352,0\n"
"igu 7,4,1\nigu 3,2,2\nigbd -24,3\nigbd 104,4\nigls 416,7\nigf 2,1,15\n"
"igf 5,3,8\nigf 5,4,12\nigls 448,1\nigf 7,4,13\nigf 7,3,9\nigls 480,2\n"
"igf 1,3,10\nigf 1,4,14\nigls 512,1\nigf 2,4,15\nigf 2,3,11\nigls 544,2\n"
"igls 576,3\nigbd 20,4\nigbd -20,5\nigbd 108,7\nigf 1,5,8\nigf 1,7,12\n"
"igf 2,5,9\nigbd -108,1\nigf 3,5,10\nigf 2,7,13\nigls 608,2\nigf 3,7,14\n"
"igf 2,5,11\nigls3 -0x100,3\nigu 3,4,5\nigf 2,7,15\nigbd 84,2\nigu 3,1,3\n"
"igu 6,0,7\nigu 2,0,0\nigf 7,3,8\nigls -224,3\nigla -320,7\nigf 0,5,12\n"
"igu 3,1,0\nigu 6,7,5\nigu 2,7,7\nigu 3,4,3\nigf 5,0,9\nigf 7,3,13\n"
"igla -288,0\nigls -192,3\nigu 3,1,5\nigu 6,0,7\nigf 7,5,10\nigla -256,5\n"
"igls -160,7\nigu 3,4,3\nigu 7,1,1\nigu 6,5,6\nigu 2,0,0\nigf 0,3,14\n"
"igf 6,1,11\nigu 7,4,0\nigbd -40,1\nigbd -16,3\nigbd 112,4\nigbd 88,6\n"
"igu 2,5,2\nigf 2,0,15\nigls 672,0\nigls 640,2\nigf 2,4,12\nigls3 0x2c0,5\n"
"igf 0,4,13\nigf 2,3,8\nigls 736,2\nigf 0,3,9\nigbd 24,0\nigf 5,4,14\n"
"igf 5,3,10\nigf 2,4,15\nigls 768,4\nigls 864,5\nigf 2,3,11\nigbd 116,2\n"
"igbd -12,3\nigls 800,7\nigf 4,3,8\nigf 7,2,13\nigf 7,3,9\nigls 832,7\n"
"igf 7,3,10\nigf 7,2,14\nigf 5,3,11\nigf 4,2,12\nigbd -104,3\nigf 5,2,15\n"
"igla3 -0xe0,2\nigls -128,4\nigu 4,0,5\nigu 4,3,4\nigu 6,2,7\nigu 1,2,2\n"
"igf 2,4,8\nigf 7,5,12\nigla -192,2\nigls -96,4\niguz 1,2,7\nigu 6,2,5\n"
"igu 4,3,2\nigu 4,0,4\nigf 7,2,9\nigls -64,2\nigu 2,3,7\nigf 5,4,13\n"
"igla -160,4\nigu 1,4,5\nigf 5,7,10\nigls -32,5\nigla -128,7\nigu 2,0,2\n"
"igu 6,4,4\niguz 5,3,3\nigu 1,7,1\nigf 4,2,14\nigf 1,3,11\nigls 928,1\n"
"igbd -36,2\nigu 5,0,0\nigbd 92,3\nigbd 120,4\nigu 6,7,5\nigf 5,0,15\n"
"igbd -8,0\nigls 960,5\nigls 896,6\nigf 5,0,10\nigls3 0x3e0,7\nigf 6,0,8\n"
"igf 1,0,9\nigf 1,4,13\nigf 6,4,12\nigf 7,4,15\nigls3 0x400,1\nigls 1056,6\n"
"igf 5,4,14\nigla -96,4\nigls 1088,5\nigf 7,0,11\nigbd -4,0\nigbd 124,7\n"
"igf 1,0,8\nigf 5,0,10\nigf 1,7,12\nigbd -100,1\nigf 6,0,9\nigf 6,7,13\n"
"igls 1120,6\nigf 6,0,11\nigf 5,7,14\nigf 6,7,15\nigls 0,0\nigbd 28,5\n"
"igu 2,4,6\nigu 0,1,7\nigf 6,7,8\nigu 3,4,4\nigu 0,5,0\nvmovups %ymm8, -128(%rdx)\n"
"igf 4,0,12\nigls 32,8\nigla -64,0\nigu 2,0,4\nigu 8,1,6\nigf 4,6,9\n"
"igu 8,5,8\nigla -32,4\nigu 3,0,0\nigf 0,8,13\nigls 64,8\nigu 8,1,0\n"
"vmovups %ymm9, -96(%rdx)\nigls 96,9\nvmovups %ymm13, 32(%rdx)\nigu 2,4,13\niguz 3,4,4\nigf 13,0,10\n"
"igu 8,5,8\nvmovups %ymm10, -64(%rdx)\nigu 9,5,5\nigu 9,1,1\nigf 4,8,14\n{vex3} vmovups %ymm12,(%rdx)\n"
"igla 0,8\nigu 2,8,12\nigf 12,1,11\nvmovups %ymm14, 64(%rdx)\nigu 3,8,14\nigf 14,5,15\n"
"{vex3} vmovups %ymm11,-0x20(%rdx)\nvmovups %ymm15, 96(%rdx)\nvzeroupper\nret\n.p2align 4,0xcc\n3:\n"
"addq $3968,%rdi\nmovq %rdx,%rcx\nmovq %r8,%rdx\nmovq %rcx,%r8\nmovq $-1,%r10\nleaq 128(%r8),%rcx\n"
"subq $-128,%rdx\njmp 6b\n.p2align 4,0xcc\n4:\ntestb $31,%sil\nje 5f\n"
"subq $4488,%rsp\nmovq %rsi,(%rsp)\nleaq 64(%rsp),%r11\nandq $-64,%r11\nleaq 4256(%r11),%rcx\nleaq 992(%rsi),%rax\n"
"addq $2944,%rsi\nleal -1(%rdx),%r10d\nsubl %edi,%r10d\nandl $4095,%r10d\nleaq 3840(%rdx),%r8\nleaq 128(%rdi),%r9\n"
"leaq 3968(%rdi),%rdi\ncmpl $3583,%r10d\ncmovaeq %r9,%rdi\ncmovbq %r8,%rdx\nsbbq %r10,%r10\nsubq $-128,%rdx\n"
"addq $2048,%r11\n.set .Lmode,1\nft\ncall .Ltile32\naddq $4488,%rsp\nret\n"
"23:\nsubq %rdi,%rdx\nleaq -128(%r9),%rdi\naddq %rdi,%rdx\nsubq $2944,%rsi\n.if .Lmode\n"
"addq $4488,%rsp\n.endif\nvzeroupper\njmp scaled32\n.p2align 6,0xcc\n5:\n"
"subq $4488,%rsp\nleaq 64(%rsp),%r11\nandq $-64,%r11\nleaq 4256(%r11),%rcx\nleaq 992(%rsi),%rax\naddq $2944,%rsi\n"
"leal -1(%rdx),%r10d\nsubl %edi,%r10d\nandl $4095,%r10d\nleaq 3840(%rdx),%r8\nleaq 128(%rdi),%r9\nleaq 3968(%rdi),%rdi\n"
"cmpl $3583,%r10d\ncmovaeq %r9,%rdi\ncmovbq %r8,%rdx\nsbbq %r10,%r10\nsubq $-128,%rdx\naddq $2048,%r11\n"
".set .Lmode,2\nft\ncall .Ltile32\naddq $4488,%rsp\nret\n23:\n"
"subq %rdi,%rdx\nleaq -128(%r9),%rdi\naddq %rdi,%rdx\nsubq $2944,%rsi\n.if .Lmode\naddq $4488,%rsp\n"
".endif\nvzeroupper\njmp scaled32\n.p2align 6,0xcc\n.set .Lmode,0\n.purgem bs\n"
".purgem ft\n.purgem igf\n.purgem igu\n.purgem iguz\n.purgem iga\n.purgem igp\n"
".purgem igla\n.purgem igls\n.purgem igla3\n.purgem igls3\n.purgem igbd\n.purgem ign\n"
".purgem igq\n.purgem igm\n.size challenge_gemm,.-challenge_gemm\n.pushsection .rodata\n.p2align 5\n.Ltwo:\n"
".rept 8\n.long 0x40000000\n.endr\n.popsection\n"
);

__attribute__((used, noinline, optimize("Os,no-unroll-loops,no-associative-math")))
static void n32_fallback(const float *A, const float *B, float *C, int M, int N, int K)
#else
void challenge_gemm(const float *A, const float *B, float *C, int M, int N, int K)
#endif
{
    if (M<=0 || N<=0) return;
    if (K<=0) {
        for (size_t j=0;j<(size_t)M*N;j++) C[j]=0.0f;
        return;
    }
    /* 3 by 8 tiles, including partial tiles, share the widened B row. */
    for (size_t i=0;i<(size_t)M;i+=3) {
        size_t nr=((size_t)M-i<3 ? (size_t)M-i : 3);
        for (size_t j=0;j<(size_t)N;j+=8) {
            size_t nc=((size_t)N-j<8 ? (size_t)N-j : 8);
            double h[3][8]={{0}};
            for (int k=0;k<K;k++) {
                double b[8];
                for (size_t t=0;t<nc;t++) b[t]=tg_read(B+(size_t)k*N+j+t);
                for (size_t r=0;r<nr;r++) {
                    double a=tg_read(A+(i+r)*K+k);
                    for (size_t t=0;t<nc;t++) h[r][t]+=a*b[t];
                }
            }
            for (size_t r=0;r<nr;r++)
                for (size_t t=0;t<nc;t++) C[(i+r)*N+j+t]=(float)h[r][t];
        }
    }
}

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
static __attribute__((used,noinline,cold)) void scaled32(const float *A,const float *B,float *C) {
 n32_fallback(A,B,C,32,32,32);
}
#endif
