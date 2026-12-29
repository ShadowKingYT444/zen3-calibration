/* Terry-Ding, MIT. Split the complete N32 raw magnitude check
 * over the descending A walk, the paired B walk and a vector check
 * of every remaining B row inside an independently generated last tile.
 * A constrained register schedule places the integer loads in the main loop.
 * Any value at or beyond magnitude two triggers a full widened overwrite.
 * Derived from SohaibAli9 #40407 and our #40913. Credit to saatvik-viniak
 * #40760 for removing hints. Historical notices and obsolete designs follow. */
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
#if defined(__x86_64__) && defined(__ELF__) && !defined(__ILP32__) && defined(__AVX2__) && defined(__FMA__)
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
#if defined(__x86_64__) && defined(__ELF__) && !defined(__ILP32__) && defined(__AVX2__) && defined(__FMA__)
__asm__(
".macro igf a,b,c\nvfmadd231ps %ymm\\a,%ymm\\b,%ymm\\c\n.endm\n.macro igu a,b,c\nvsubps %ymm\\a,%ymm\\b,%ymm\\c\n.endm\n"
".macro iguz a,b,c\n{vex3} vsubps %ymm\\a,%ymm\\b,%ymm\\c\n.endm\n.macro iga a,b,c\nvaddps %ymm\\a,%ymm\\b,%ymm\\c\n.endm\n"
".macro igp a,b,c\nvpor %ymm\\a,%ymm\\b,%ymm\\c\n.endm\n.macro igla a,b\nvmovups \\a(%rax),%ymm\\b\n.endm\n"
".macro igls a,b\nvmovups \\a(%rsi),%ymm\\b\n.endm\n.macro igla3 a,b\n{vex3} vmovups \\a(%rax),%ymm\\b\n.endm\n"
".macro igls3 a,b\n{vex3} vmovups \\a(%rsi),%ymm\\b\n.endm\n.macro igbd a,b\nvbroadcastss \\a(%rdi),%ymm\\b\n.endm\n"
".macro ign a,b\nvmovups \\a(%r9),%ymm\\b\n.endm\n.macro igq a,b,c\nvpor \\a(%r9),%ymm\\b,%ymm\\c\n.endm\n"
".macro igm a,b,c\nvmulps %ymm\\a,%ymm\\b,%ymm\\c\n.endm\n.text\n.p2align 7\n.skip 123,0x90\n"
".Lrect: jmp n32_fallback\n.globl challenge_gemm\n.type challenge_gemm,@function\nchallenge_gemm:\ncmpl $32,%ecx\njne .Lrect\n"
"cmpl $32,%r8d\njne .Lrect\ncmpl $32,%r9d\njne .Lrect\nleaq 992(%rsi),%rax\nleaq 128(%rdi),%r9\n"
"addq $2944,%rsi\nleaq 128(%rdx),%rcx\nigla 64,12\naddq $3968,%rdi\nigls -896,10\nigla 96,11\n"
"igbd 32,8\naddq $3968,%rdx\nleaq -128(%rcx),%r8\nigbd -64,9\nigla 32,13\nigbd -96,14\n"
"igm 13,8,15\nmovq -128(%rdi),%r10\nigla 224,0\nigbd 64,1\nmovq -120(%rdi),%r11\nigla 128,2\n"
"igm 2,14,7\nigm 11,14,5\nigbd 36,4\nigm 2,8,3\nigm 12,8,2\nigm 12,14,12\n"
"igm 13,14,13\nigla 192,6\nigla 160,14\nigm 11,8,11\norq -112(%rdi),%r10\nigbd -92,8\n"
"igf 14,8,13\nigf 6,4,2\nigf 14,4,15\nigf 0,4,11\nigf 0,8,5\nigla 256,14\n"
"igf 6,8,12\nigf 14,8,7\nigf 14,4,3\nigbd -128,14\nigbd 0,8\nigla -992,0\n"
"igu 9,0,4\nigu 10,14,6\nigf 4,6,13\nigu 10,8,6\nigu 1,0,4\nigm 0,10,10\n"
"igf 4,6,15\nigla -960,0\nigls -864,6\nigu 6,14,4\nvmovups %ymm10,0(%rcx)\nigu 9,0,10\n"
"igf 10,4,12\nigm 0,6,10\nigu 1,0,0\nigls -832,4\nigu 6,8,6\nigf 0,6,2\n"
"vmovups %ymm10,32(%rcx)\nigla -928,10\nigu 4,14,0\nigu 9,10,6\nigf 6,0,5\nigu 1,10,0\n"
"iguz 4,8,6\nigf 0,6,11\nigm 10,4,10\nigla -896,0\nigls -800,6\nigu 1,0,1\n"
"igu 6,8,8\nigu 9,0,9\nigbd 4,4\nigu 6,14,14\nigf 9,14,7\nigf 1,8,3\n"
"igla 384,8\nigla 416,9\norq -104(%rdi),%r11\nigla 448,14\nigbd -84,1\nigm 0,6,6\n"
"igf 14,1,12\nigf 9,1,13\norq -96(%rdi),%r10\nigbd 44,0\nigf 14,0,2\nigf 9,0,15\n"
"igla 480,9\nigla 512,14\nigf 9,0,11\nigf 9,1,5\nigf 14,0,3\nigf 14,1,7\n"
"igla 288,9\nigbd 40,14\nigbd -88,1\nigf 9,14,15\nigf 9,1,13\norq -88(%rdi),%r11\n"
"igla 320,9\nigf 9,1,12\nigbd 68,0\nigf 9,14,2\nigf 8,1,7\norq -80(%rdi),%r10\n"
"igla 352,9\nigf 8,14,3\nigf 9,1,5\nigla -800,8\norq -72(%rdi),%r11\nigls3 -0x2c0,1\n"
"igf 9,14,11\nigu 1,4,9\nigu 0,8,14\nigf 14,9,11\nigbd -60,9\nigf 1,8,10\n"
"igbd -124,14\nigu 1,14,1\nigu 9,8,8\nigf 8,1,5\nvmovups %ymm10,64(%rcx)\nigls -672,10\n"
"igla -768,8\nigf 10,8,6\nigu 10,14,1\nvmovups %ymm6,96(%rcx)\nigu 9,8,6\nigf 6,1,7\n"
"igu 0,8,8\nigu 10,4,10\nigla -864,1\nigf 8,10,3\nigls -768,10\nigu 0,1,8\n"
"igu 10,4,6\nigf 8,6,15\nigu 10,14,8\nigu 9,1,6\nvfmadd213ps 0(%rcx),%ymm10,%ymm1\nigf 6,8,13\n"
"igls -736,10\nigla -832,8\nigla 576,6\nigu 10,4,4\nigu 0,8,0\nigf 0,4,2\n"
"igbd 72,0\nigu 10,14,14\nigla 704,4\nigu 9,8,9\nigf 9,14,12\nigla 672,9\n"
"orq -64(%rdi),%r10\nigbd -76,14\nvfmadd213ps 32(%rcx),%ymm10,%ymm8\norq -56(%rdi),%r11\nigbd 52,10\nigf 4,10,2\n"
"igf 9,14,13\nigf 4,14,12\nigf 9,10,15\nigbd 48,9\nigla 768,4\nigf 4,14,7\n"
"igf 4,10,3\nigla 736,4\nigf 4,10,11\nigf 4,14,5\nigla 544,10\nigf 10,9,15\n"
"igbd -80,14\nigla 640,4\nigf 4,14,7\nigf 10,14,13\nigbd -56,10\nigf 6,9,2\n"
"igf 6,14,12\nigbd -120,6\nigf 4,9,3\nigla 608,4\nigf 4,9,11\norq -48(%rdi),%r10\n"
"igla -736,9\nigf 4,14,5\nigls3 -0x280,14\nigf 14,9,1\nvmovups %ymm1,0(%rcx)\nigu 0,9,1\n"
"igu 10,9,9\nigu 14,6,4\nigf 9,4,13\nigbd 8,9\nigu 14,9,14\nigls -608,4\n"
"igf 1,14,15\nigla -704,14\nigf 4,14,8\nvmovups %ymm8,32(%rcx)\nigu 4,9,1\nigu 4,6,8\n"
"igu 10,14,4\nigu 0,14,14\nigf 4,8,12\nigls -576,8\nigla -672,4\nigf 14,1,2\n"
"igu 10,4,14\nigu 8,6,1\nigf 14,1,5\nigu 0,4,14\nigu 8,9,1\nvfmadd213ps 64(%rcx),%ymm8,%ymm4\n"
"igla -640,8\nigf 14,1,11\nigls -544,14\nigu 10,8,10\norq -40(%rdi),%r11\nigla 992,1\n"
"igu 0,8,0\nigu 14,6,6\nvfmadd213ps 96(%rcx),%ymm14,%ymm8\nigu 14,9,9\nigbd -68,14\nigf 10,6,7\n"
"igla 928,10\nigf 0,9,3\norq -32(%rdi),%r10\nigbd 76,9\nigf 10,14,13\nigla 1024,0\n"
"orq -24(%rdi),%r11\nigbd 60,6\nigf 1,14,5\nigf 1,6,11\nigla 960,1\nigf 1,14,12\n"
"igf 1,6,2\nigf 0,6,3\nigbd 56,1\nigf 10,6,15\nigbd -72,10\nigf 0,14,7\n"
"orq -16(%rdi),%r10\nigla 800,14\nigla 832,6\nigf 14,10,13\nigf 14,1,15\nigf 6,10,12\n"
"igla 864,14\nigf 6,1,2\nigbd -52,0\nigf 14,10,5\nigf 14,1,11\norq -8(%rdi),%r11\n"
"igla 896,14\nigf 14,1,3\nigf 14,10,7\nigls -448,10\norq 0(%rdi),%r10\nigla -544,14\n"
"igbd 12,6\nigf 10,14,4\nvmovups %ymm4,64(%rcx)\nigu 0,14,1\nigu 9,14,14\nigu 10,6,4\n"
"igf 14,4,11\nigbd -116,14\nigu 10,14,10\nigla -512,4\nigf 1,10,5\nigls -416,10\n"
"igu 10,14,1\nigf 10,4,8\nvmovups %ymm8,96(%rcx)\nigu 0,4,8\nigu 10,6,10\nigu 9,4,4\n"
"igf 8,1,7\nigf 4,10,3\nigla -608,10\nigu 0,10,8\nigls -512,1\nigu 1,14,4\n"
"igf 8,4,13\nigls -480,8\nigu 9,10,4\nvfmadd213ps 0(%rcx),%ymm1,%ymm10\nigu 1,6,1\nigu 8,14,14\n"
"igf 4,1,15\nigla3 -0x240,1\nigu 8,6,6\nigu 0,1,0\nigls 256,4\nigu 9,1,9\n"
"vfmadd213ps 32(%rcx),%ymm8,%ymm1\nigf 0,14,12\nigls 160,8\nigbd 96,14\nigbd -32,0\nigf 9,6,2\n"
"orq 8(%rdi),%r11\nigls 128,9\nigbd 16,6\nigf 8,14,2\nigf 8,0,12\norq 16(%rdi),%r10\n"
"igls3 0xc0,8\nigf 9,0,13\nigf 9,14,15\nigf 8,0,5\nigf 8,14,11\nigls 224,8\n"
"igbd 100,9\nigf 8,0,7\nigf 8,14,3\nigbd 80,8\norq 24(%rdi),%r11\nigls 352,14\n"
"igbd -28,0\nigf 4,9,15\nigf 4,0,13\nigls 288,4\nigf 4,0,12\nigf 14,0,7\n"
"igf 4,9,2\nigls 320,4\nigf 4,0,5\nigf 4,9,11\nigla -480,0\nigf 14,9,3\n"
"igls -384,9\nigu 8,0,4\nigu 9,6,14\nigf 4,14,15\nigbd -48,14\nigf 9,0,10\n"
"igbd -112,4\nigu 14,0,0\nigu 9,4,9\nigf 0,9,13\nvmovups %ymm10,0(%rcx)\nigls -352,10\n"
"igla -448,9\nigu 14,9,0\nigf 10,9,1\nvmovups %ymm1,32(%rcx)\nigu 10,4,1\nigu 10,6,10\n"
"igf 0,1,12\nigu 8,9,9\nigla -416,1\nigls -320,0\nigf 9,10,2\nigu 8,1,9\n"
"igu 0,6,10\nigf 9,10,11\nigu 0,4,10\nigu 14,1,9\nvfmadd213ps 64(%rcx),%ymm0,%ymm1\nigf 9,10,5\n"
"igbd 104,10\norq 32(%rdi),%r10\nigla -384,9\nigls -288,0\nigu 8,9,8\nigu 0,4,4\n"
"igu 14,9,14\nigu 0,6,6\nigf 14,4,7\nigbd -108,14\nigbd -24,4\nigf 8,6,3\n"
"orq 40(%rdi),%r11\nigls 576,8\nigls3 0x180,6\nvfmadd213ps 96(%rcx),%ymm0,%ymm9\nigls 480,0\nigf 6,10,15\n"
"igf 0,10,3\nigf 0,4,7\norq 48(%rdi),%r10\nigls 416,0\nigf 0,10,2\nigf 6,4,13\n"
"igf 0,4,12\nigls 448,6\norq 56(%rdi),%r11\nigls 512,0\nigf 6,4,5\nigls 544,4\n"
"igf 6,10,11\nigbd -20,10\nigf 0,10,13\nigf 4,10,12\nigbd 108,6\nigf 4,6,2\n"
"orq 64(%rdi),%r10\nigls 608,4\nigf 8,6,11\nigf 8,10,5\nigf 0,6,15\nigf 4,6,3\n"
"igbd -44,8\nigf 4,10,7\nigla -288,10\nigls3 -0xc0,0\nigu 0,14,4\nigu 8,10,6\n"
"igf 6,4,5\nigbd 20,6\nigf 0,10,1\nigbd 84,4\nigu 4,10,10\nigu 0,6,0\n"
"igf 10,0,11\nvmovups %ymm1,64(%rcx)\nigls -160,10\nigla -256,1\nigf 10,1,9\nigu 10,14,0\n"
"vmovups %ymm9,96(%rcx)\nigu 8,1,9\nigu 10,6,10\nigu 4,1,1\nigf 1,10,3\nigf 9,0,7\n"
"igla -352,10\nigls -256,9\nigu 8,10,0\nigu 9,14,1\nigf 0,1,13\nigu 4,10,0\n"
"vfmadd213ps 0(%rcx),%ymm9,%ymm10\nigla -320,1\nigu 9,6,9\nigf 0,9,15\nigu 8,1,8\norq 72(%rdi),%r11\n"
"igls -224,9\nigu 4,1,0\nigla -224,4\nigu 9,6,6\nigf 0,6,2\norq 80(%rdi),%r10\n"
"igls3 0x2a0,0\nigu 9,14,14\nvfmadd213ps 32(%rcx),%ymm9,%ymm1\nigls 736,9\nigbd 88,6\nigf 8,14,12\n"
"orq 88(%rdi),%r11\nigbd -16,8\nigbd 112,14\nigf 0,14,2\nigf 0,8,12\norq 96(%rdi),%r10\n"
"igls 640,0\nigf 0,14,15\nigf 0,8,13\nigls 704,0\nigf 9,8,7\nigf 0,8,5\n"
"igls 768,8\nigf 0,14,11\nigf 9,14,3\nigls3 0x320,14\nigbd -12,9\nigbd 116,0\n"
"igf 8,0,15\nigf 14,0,2\nigf 8,9,13\norq 104(%rdi),%r11\nigls 832,8\nigf 14,9,12\n"
"igls3 0x360,14\nigf 14,9,7\nigf 14,0,3\norq 112(%rdi),%r10\nigbd 24,14\nigf 8,0,11\n"
"igf 8,9,5\nigls -128,8\nigu 6,4,0\nigu 8,14,9\nigf 0,9,15\nigbd -104,9\n"
"igbd -40,0\nigf 8,4,10\nigu 0,4,4\nvmovups %ymm10,0(%rcx)\nigu 8,9,10\nigf 4,10,13\n"
"igls -96,10\nigu 10,9,8\nigla -192,4\nigf 10,4,1\nvmovups %ymm1,32(%rcx)\niguz 6,4,1\n"
"igu 0,4,4\nigu 10,14,10\nigf 4,8,12\nigf 1,10,2\nigls -64,10\nigla -160,8\n"
"igu 10,9,1\nigu 0,8,4\nigf 4,1,5\nigu 6,8,1\nigu 10,14,4\nvfmadd213ps 64(%rcx),%ymm10,%ymm8\n"
"igf 1,4,11\nigls -32,10\norq 120(%rdi),%r11\nigla3 -0x80,1\nigls 992,4\nigu 6,1,6\n"
"igu 10,14,14\nigu 10,9,9\nigu 0,1,0\nvfmadd213ps 96(%rcx),%ymm10,%ymm1\nigf 0,9,7\nigf 6,14,3\n"
"igbd -8,10\nigls3 0x380,9\nigbd 120,14\norq -992(%rax),%r10\nigls3 0x3a0,0\nigf 9,10,13\n"
"igf 0,10,12\nigf 9,14,15\nigls 1024,9\norq -984(%rax),%r11\nigls3 0x3c0,6\nigf 4,10,7\n"
"igf 6,10,5\nigf 0,14,2\nigf 6,14,11\nigls 64,10\nigbd -4,0\nigf 4,14,3\n"
"igls 1056,14\nigls3 0x440,6\nigbd 124,4\nigf 9,0,13\nigf 14,0,12\nigf 9,4,15\n"
"igf 6,0,5\nigf 14,4,2\nigbd 92,9\nigls3 0x460,14\nigf 6,4,11\nigf 14,0,7\n"
"orq -976(%rax),%r10\nigla -32,0\nigbd -100,6\nigf 14,4,3\norq -968(%rax),%r11\nigbd -36,14\n"
"igf 10,0,8\nigu 10,6,4\nvmovups %ymm8,64(%rcx)\nigu 14,0,8\nigf 8,4,5\nigbd 28,8\n"
"igu 10,8,10\nigu 9,0,0\nigf 0,10,11\nigla 0,10\nigls 96,4\nigu 14,10,0\n"
"igf 4,10,1\nigu 9,10,10\nvmovups %ymm1,96(%rcx)\nigu 4,6,1\nigf 0,1,7\nigu 4,8,0\n"
"igla -96,1\nigf 10,0,3\nigls 0,10\nigu 10,8,4\nigu 9,1,0\nigf 0,4,15\n"
"igu 14,1,0\nigu 10,6,4\nigf 0,4,13\nigla -64,0\nigls 32,4\nigu 14,0,14\n"
"igu 4,8,8\nigu 4,6,6\nigu 9,0,9\nvfmadd213ps 32(%rcx),%ymm4,%ymm0\nigf 9,8,2\nvfmadd213ps 0(%rcx),%ymm10,%ymm1\n"
"ign 3840,10\nigf 14,6,12\nvmovups %ymm0,32(%rcx)\nign 3456,8\nign 3584,9\norq -960(%rax),%r10\n"
"ign 3712,14\nvmulps 3776(%r9),%ymm14,%ymm14\norq -952(%rax),%r11\nvmulps 3904(%r9),%ymm10,%ymm10\nvmulps 3520(%r9),%ymm8,%ymm8\norq -944(%rax),%r10\n"
"vmulps 3648(%r9),%ymm9,%ymm9\nvshufps $78,%ymm10,%ymm14,%ymm0\nvblendps $204,%ymm10,%ymm14,%ymm10\nvblendps $204,%ymm9,%ymm8,%ymm14\nvshufps $78,%ymm9,%ymm8,%ymm8\niga 10,0,10\n"
"iga 14,8,8\nvshufps $136,%ymm8,%ymm10,%ymm9\nvshufps $221,%ymm8,%ymm10,%ymm14\niga 14,9,10\nign 3328,14\nign 2944,8\n"
"vmulps 3008(%r9),%ymm8,%ymm8\nign 3072,9\nvmulps 3392(%r9),%ymm14,%ymm14\nign 3200,0\norq -936(%rax),%r11\nvmulps 3136(%r9),%ymm9,%ymm9\n"
"vmulps 3264(%r9),%ymm0,%ymm0\nvblendps $204,%ymm14,%ymm0,%ymm6\nvblendps $204,%ymm9,%ymm8,%ymm4\nvshufps $78,%ymm9,%ymm8,%ymm8\nvshufps $78,%ymm14,%ymm0,%ymm9\niga 6,9,9\n"
"iga 4,8,8\nvshufps $221,%ymm8,%ymm9,%ymm14\nvshufps $136,%ymm8,%ymm9,%ymm8\nvmovups %ymm1,0(%rcx)\niga 14,8,8\nvperm2f128 $33,%ymm8,%ymm10,%ymm9\n"
"ign 512,14\nvblendps $240,%ymm8,%ymm10,%ymm10\nign 768,8\norq 1056(%rax),%r10\nign 640,0\niga 10,9,10\n"
"ign 384,9\n{vex3} vmovups %ymm10,-0x80(%rcx)\nvmulps 576(%r9),%ymm14,%ymm10\nvmulps 448(%r9),%ymm9,%ymm9\nvshufps $78,%ymm10,%ymm9,%ymm1\nvmulps 832(%r9),%ymm8,%ymm8\n"
"vmulps 704(%r9),%ymm0,%ymm0\nvshufps $78,%ymm8,%ymm0,%ymm6\nvblendps $204,%ymm8,%ymm0,%ymm8\norq 1064(%rax),%r11\nign -128,4\nign 0,14\n"
"vblendps $204,%ymm10,%ymm9,%ymm10\norq 1072(%rax),%r10\nign 256,9\niga 8,6,8\nvmulps -64(%r9),%ymm4,%ymm6\norq 1080(%rax),%r11\n"
"vmulps 320(%r9),%ymm9,%ymm9\nvmulps 64(%r9),%ymm14,%ymm14\nign 128,0\nvmulps 192(%r9),%ymm0,%ymm0\nvblendps $204,%ymm9,%ymm0,%ymm4\nvshufps $78,%ymm9,%ymm0,%ymm9\n"
"vblendps $204,%ymm14,%ymm6,%ymm0\nvshufps $78,%ymm14,%ymm6,%ymm14\niga 10,1,10\niga 4,9,9\niga 0,14,14\nvshufps $221,%ymm10,%ymm8,%ymm0\n"
"vshufps $136,%ymm10,%ymm8,%ymm10\nvshufps $221,%ymm14,%ymm9,%ymm8\nvshufps $136,%ymm14,%ymm9,%ymm9\niga 8,9,8\niga 0,10,10\nign 2816,9\n"
"ign 2560,14\nvperm2f128 $33,%ymm8,%ymm10,%ymm6\nvblendps $240,%ymm8,%ymm10,%ymm10\nvmulps 2880(%r9),%ymm9,%ymm9\nvmulps 2624(%r9),%ymm14,%ymm14\norq 1088(%rax),%r10\n"
"ign 2688,1\nign 2304,4\norq 1096(%rax),%r11\nvmulps 2752(%r9),%ymm1,%ymm8\niga 10,6,10\nvblendps $204,%ymm9,%ymm8,%ymm6\n"
"vshufps $78,%ymm9,%ymm8,%ymm8\nign 2432,9\nvmulps 2496(%r9),%ymm9,%ymm9\nvblendps $204,%ymm14,%ymm9,%ymm0\niga 6,8,8\nvshufps $78,%ymm14,%ymm9,%ymm9\n"
"ign 1792,1\niga 0,9,9\nvmovups %ymm10,-32(%rcx)\nvshufps $221,%ymm9,%ymm8,%ymm14\nvshufps $136,%ymm9,%ymm8,%ymm8\nign 2176,9\n"
"vmulps 2240(%r9),%ymm9,%ymm9\nvmulps 2368(%r9),%ymm4,%ymm10\nign 1920,0\norq 1104(%rax),%r10\nign 2048,6\niga 14,8,8\n"
"vshufps $78,%ymm10,%ymm9,%ymm4\nvmulps 2112(%r9),%ymm6,%ymm14\nvblendps $204,%ymm10,%ymm9,%ymm10\norq 1112(%rax),%r11\nvmulps 1984(%r9),%ymm0,%ymm9\nvmulps 1856(%r9),%ymm1,%ymm0\n"
"ign 1408,1\nvshufps $78,%ymm14,%ymm9,%ymm6\nvblendps $204,%ymm14,%ymm9,%ymm9\nign 1664,14\niga 10,4,10\niga 9,6,9\n"
"vmulps 1728(%r9),%ymm14,%ymm14\nvshufps $136,%ymm9,%ymm10,%ymm6\nvshufps $221,%ymm9,%ymm10,%ymm10\nvshufps $78,%ymm0,%ymm14,%ymm9\nign 1536,4\niga 10,6,10\n"
"vperm2f128 $33,%ymm10,%ymm8,%ymm6\nvblendps $240,%ymm10,%ymm8,%ymm10\niga 10,6,10\nign 1152,8\nign 1280,6\nvmulps 1600(%r9),%ymm4,%ymm4\n"
"vblendps $204,%ymm0,%ymm14,%ymm14\nvmulps 1472(%r9),%ymm1,%ymm1\niga 14,9,9\nvmovups %ymm10,-96(%rcx)\nvblendps $204,%ymm4,%ymm1,%ymm10\nvshufps $78,%ymm4,%ymm1,%ymm14\n"
"iga 10,14,10\nign 896,14\nvmulps 1216(%r9),%ymm8,%ymm8\nvmulps 960(%r9),%ymm14,%ymm14\nvshufps $136,%ymm10,%ymm9,%ymm0\nvshufps $221,%ymm10,%ymm9,%ymm10\n"
"ign 1024,9\nvmulps 1088(%r9),%ymm9,%ymm9\nvmulps 1344(%r9),%ymm6,%ymm1\nvblendps $204,%ymm1,%ymm8,%ymm6\niga 10,0,10\nvmovups 96(%rcx),%ymm0\n"
"vshufps $78,%ymm1,%ymm8,%ymm8\nvshufps $78,%ymm9,%ymm14,%ymm1\nvblendps $204,%ymm9,%ymm14,%ymm9\niga 6,8,8\nvmovups 0(%rcx),%ymm14\niga 9,1,9\n"
"vshufps $136,%ymm9,%ymm8,%ymm1\nvshufps $221,%ymm9,%ymm8,%ymm8\niga 8,1,8\nvblendps $240,%ymm8,%ymm10,%ymm9\nvperm2f128 $33,%ymm8,%ymm10,%ymm10\nmovq %r11,%r9\n"
"iga 9,10,10\nvmovups 32(%rcx),%ymm6\nleaq -928(%rax),%r11\nvmovups %ymm10,-64(%rcx)\nvbroadcastss 0(%r8),%ymm10\nvbroadcastss 4(%r8),%ymm9\n"
"iga 10,14,1\niga 10,0,8\n{vex3} vaddps %ymm1,%ymm13,%ymm13\niga 8,7,8\niga 9,0,1\nvmovups 64(%rcx),%ymm4\n"
"vmovups %ymm8,-32(%rdx)\niga 10,6,7\n{vex3} vaddps %ymm1,%ymm3,%ymm3\niga 9,14,1\niga 9,6,8\niga 1,15,15\n"
"iga 7,12,12\niga 9,4,9\nvmovups %ymm12,-96(%rdx)\niga 8,2,12\niga 10,4,10\n{vex3} vmovups %ymm13,-0x80(%rdx)\n"
"iga 9,11,11\nvmovups %ymm15,0(%rdx)\n{vex3} vmovups %ymm12,0x20(%rdx)\niga 10,5,12\nvmovups %ymm3,96(%rdx)\nvmovups %ymm12,-64(%rdx)\n"
"vmovups %ymm11,64(%rdx)\nsubq $256,%rdx\naddq $8,%r8\nsubq $256,%rdi\nvbroadcastss 0(%r8),%ymm9\nvbroadcastss 4(%r8),%ymm15\n"
"iga 15,14,12\niga 9,4,10\niga 9,0,11\niga 9,14,8\niga 9,6,9\niga 15,6,13\n"
"iga 15,4,14\niga 15,0,15\njmp .Lpair\n.p2align 6,0xcc\n.Lpair:\nigbd 32,0\n"
"igla 32,1\norq -128(%rdi),%r10\nigla 96,3\nigla 160,4\norq -120(%rdi),%r9\nigbd -96,5\n"
"igla 64,2\nigf 2,5,9\nigf 1,5,8\norq -112(%rdi),%r10\nigbd 64,6\nigf 1,0,12\n"
"igla 128,1\nigf 2,0,13\norq -104(%rdi),%r9\nigbd -64,2\nigla -992,7\nigf 1,5,11\n"
"igf 3,0,14\nigf 3,5,10\norq -96(%rdi),%r10\nigbd 36,3\nigf 1,0,15\nigbd -92,1\n"
"igf 4,1,8\nigf 4,3,12\norq -88(%rdi),%r9\nigla3 0xe0,0\nigla 192,5\nigf 5,1,9\n"
"igf 0,1,10\nigf 0,3,14\norq -80(%rdi),%r10\nigbd 0,4\nigf 5,3,13\nigla 256,0\n"
"igf 0,1,11\nigf 0,3,15\norq -72(%rdi),%r9\nigls -896,1\nigbd -128,5\nigu 1,5,0\n"
"igu 1,4,1\nigu 6,7,3\nigf 3,1,12\nigls -864,1\nigla -960,3\niguz 2,7,7\n"
"igf 7,0,8\nigu 2,3,0\nigu 6,3,3\nigu 1,4,7\nigu 1,5,1\nigf 3,7,13\n"
"igf 0,1,9\nigla -928,0\nigls -832,1\niguz 1,5,3\nigu 2,0,7\nigf 7,3,10\n"
"igla -896,3\nigu 1,4,1\nigu 6,0,0\nvbroadcastsd 40(%rdi),%ymm7\nigf 0,1,14\nigls -800,0\n"
"igu 0,5,1\nigu 2,3,2\norq -64(%rdi),%r10\nigla 416,5\niguz 0,4,0\nigu 6,3,3\n"
"vmovshdup %ymm7,%ymm4\nigbd -84,6\nigf 3,0,15\nigf 2,1,11\nigla 288,0\nigla 448,1\n"
"igf 5,4,12\nigf 5,6,8\norq -56(%rdi),%r9\nigbd 68,2\nigf 1,4,13\nigf 1,6,9\n"
"igla 480,1\nigf 1,6,10\norq -48(%rdi),%r10\nigla 512,3\nigf 3,6,11\nigf 1,4,14\n"
"igla3 -0x360,1\nigf 3,4,15\norq -40(%rdi),%r9\nigbd -60,4\nigbd -88,5\nvmovsldup %ymm7,%ymm7\n"
"igf 0,5,8\nigf 0,7,12\norq -32(%rdi),%r10\nigla 320,3\nigla3 0x160,6\nigf 3,7,13\n"
"igf 3,5,9\nigf 6,7,14\norq -24(%rdi),%r9\nigla 384,0\nigls3 -0x300,3\nigf 6,5,10\n"
"igf 0,5,11\nigf 0,7,15\norq -16(%rdi),%r10\nigbd 4,0\nigbd -124,5\nigu 4,1,6\n"
"igu 2,1,1\nigu 3,5,7\nigu 3,0,3\nigf 6,7,8\nigf 1,3,12\nigla -832,1\n"
"igls -736,3\nigu 4,1,7\niguz 2,1,1\nigu 3,0,6\nigu 3,5,3\nigf 1,6,13\n"
"igf 7,3,9\nigls -704,1\nigla3 -0x320,3\nigu 4,3,6\nigu 1,5,7\nigf 6,7,10\n"
"igls -672,6\nigla -768,7\nigu 2,3,3\nigu 1,0,1\nigf 3,1,14\nigu 4,7,1\n"
"igu 6,5,3\nigbd 52,4\nigla 608,5\niguz 6,0,0\niguz 2,7,2\nigf 1,3,11\n"
"igf 2,0,15\nigbd -76,0\nigla 672,1\nigf 1,0,8\nigla 704,2\nigf 2,4,13\n"
"igf 1,4,12\nigbd 72,1\norq -8(%rdi),%r9\nigla 736,3\nigla 768,6\nigf 2,0,9\n"
"igf 3,4,14\nigf 3,0,10\nigla 576,2\nigf 6,0,11\nigf 6,4,15\nigla 544,0\n"
"orq 0(%rdi),%r10\nigbd -120,3\nigbd 48,6\nigf 0,6,12\nigf 2,6,13\norq 8(%rdi),%r9\n"
"igbd 8,4\nigbd -80,7\nigf 0,7,8\nigf 2,7,9\nigf 5,7,10\norq 16(%rdi),%r10\n"
"igbd -56,0\nigf 5,6,14\nigla 640,2\nigf 2,7,11\nigf 2,6,15\norq 24(%rdi),%r9\n"
"igla -736,2\nigls -640,5\nigu 0,2,6\nigu 5,4,7\nigu 5,3,5\nigu 1,2,2\n"
"igf 6,5,8\nigf 2,7,12\nigla -704,2\nigls -608,5\nigu 0,2,6\nigu 1,2,2\n"
"igu 5,4,7\nigu 5,3,5\nigf 6,5,9\nigf 2,7,13\nigla -672,2\nigls -576,5\n"
"igu 0,2,6\niguz 5,3,7\nigf 6,7,10\nigla -640,6\nigls -544,7\nigu 1,2,2\n"
"igu 5,4,5\nigu 0,6,0\nigu 7,3,3\nigf 2,5,14\nigla 800,2\nigla 928,5\n"
"igf 0,3,11\nigu 7,4,0\nigbd 60,3\nigbd -68,4\nigu 1,6,1\norq 32(%rdi),%r10\n"
"igla 960,6\nigf 1,0,15\nigf 5,4,8\nigla 992,1\nigf 5,3,12\norq 40(%rdi),%r9\n"
"igbd 76,5\nigf 6,3,13\nigf 6,4,9\nigla 1024,6\nigf 1,3,14\norq 48(%rdi),%r10\n"
"igbd 12,7\nigf 1,4,10\nigf 6,3,15\nigf 6,4,11\nigbd -116,0\norq 56(%rdi),%r9\n"
"igbd 56,1\nigbd -52,3\nigf 2,1,12\norq 64(%rdi),%r10\nigbd -72,4\nigla 832,6\n"
"igf 2,4,8\nigf 6,4,9\nigf 6,1,13\norq 72(%rdi),%r9\nigla 864,2\nigf 2,4,10\n"
"igla 896,6\nigf 2,1,14\nigf 6,4,11\nigf 6,1,15\nigla -608,2\nigu 3,2,4\n"
"igls -512,1\nigu 5,2,2\nigu 1,0,6\nigu 1,7,1\nigf 4,6,8\nigla -576,4\n"
"igls -480,6\nigf 2,1,12\nigu 5,4,1\nigu 3,4,2\nigu 6,7,4\nigu 6,0,6\n"
"igf 2,6,9\nigf 1,4,13\nigla3 -0x220,1\nigls -448,2\nigu 2,0,4\nigu 3,1,6\n"
"igf 6,4,10\nigu 2,7,2\nigla -512,4\nigls -416,6\nigu 6,0,0\nigu 3,4,3\n"
"igf 3,0,11\nigbd -32,0\nigls 192,3\nigu 6,7,6\nigu 5,1,1\nigf 1,2,14\n"
"igu 5,4,1\nigbd 96,2\nigls 128,4\nigf 1,6,15\nigls 160,1\nigla -480,5\n"
"igf 1,0,9\nigf 4,2,12\nigf 4,0,8\norq 80(%rdi),%r10\nigls 224,4\nigf 1,2,13\n"
"igbd -48,1\nigf 3,0,10\nigf 4,0,11\norq 88(%rdi),%r9\nigbd -112,0\nigf 3,2,14\n"
"igf 4,2,15\nigbd 100,2\norq 96(%rdi),%r10\nigls 256,3\nigbd 16,4\nigf 3,2,12\n"
"orq 104(%rdi),%r9\nigbd -28,6\nigls 288,7\nigf 3,6,8\nigf 7,6,9\nigf 7,2,13\n"
"orq 112(%rdi),%r10\nigls 320,3\nigf 3,6,10\nigls 352,7\nigf 3,2,14\nigf 7,6,11\n"
"igf 7,2,15\nigbd 80,3\nigls -384,6\nigu 6,4,2\nigu 6,0,6\nigu 1,5,7\n"
"igu 3,5,5\nigf 7,6,8\nigf 5,2,12\nigla -448,2\nigls -352,5\nigu 5,0,6\n"
"iguz 1,2,7\nigf 7,6,9\nigu 5,4,5\nigu 3,2,2\nigf 2,5,13\nigla3 -0x1a0,2\n"
"igls -320,5\nigu 5,0,6\nigu 1,2,7\nigf 7,6,10\nigu 5,4,5\nigbd -44,6\n"
"igls -288,7\nigu 3,2,2\nigf 2,5,14\nigla -384,2\nigls 384,5\nigu 1,2,1\n"
"igu 7,0,0\nigf 1,0,11\nigla -352,0\nigu 7,4,1\nigu 3,2,2\nigbd -24,3\n"
"orq 120(%rdi),%r9\nigbd 104,4\nigls 416,7\nigf 2,1,15\nigf 5,3,8\nigf 5,4,12\n"
"igls 448,1\nigf 7,4,13\nigls 480,2\nigf 1,3,10\nigf 1,4,14\norq 0(%r11),%r10\n"
"igls 512,1\nigf 7,3,9\nigf 2,4,15\nigf 2,3,11\nigls 544,2\norq 8(%r11),%r9\n"
"igls 576,3\nigbd -20,5\nigf 1,5,8\nigf 2,5,9\nigf 3,5,10\norq 16(%r11),%r10\n"
"igbd 20,4\nigbd 108,7\nigf 1,7,12\nigf 2,7,13\nigf 3,7,14\norq 24(%r11),%r9\n"
"igbd -108,1\nigls 608,2\nigf 2,5,11\nigf 2,7,15\nigu 6,0,7\norq 32(%r11),%r10\n"
"igls3 -0x100,3\nigu 3,4,5\nigbd 84,2\nigu 3,1,3\nigf 7,3,8\norq 40(%r11),%r9\n"
"igls -224,3\nigu 2,0,0\nigla -320,7\nigf 0,5,12\nigu 3,1,0\nigu 6,7,5\n"
"igu 2,7,7\nigu 3,4,3\nigf 5,0,9\nigf 7,3,13\nigla -288,0\nigls -192,3\n"
"igu 3,1,5\nigu 6,0,7\nigf 7,5,10\nigla -256,5\nigls -160,7\nigu 3,4,3\n"
"igu 7,1,1\nigu 6,5,6\nigu 2,0,0\nigf 6,1,11\nigbd -40,1\nigbd 88,6\n"
"igf 0,3,14\nigu 7,4,0\nigbd -16,3\nigbd 112,4\nigu 2,5,2\norq 48(%r11),%r10\n"
"igls3 0x2c0,5\nigf 2,0,15\nigls 640,2\nigf 2,4,12\norq 56(%r11),%r9\nigls 672,0\n"
"igf 0,4,13\nigf 2,3,8\nigls 736,2\nigf 0,3,9\norq 2048(%r11),%r10\nigbd 24,0\n"
"igf 5,4,14\nigf 5,3,10\nigf 2,4,15\nigls 768,4\norq 2056(%r11),%r9\nigls 864,5\n"
"igf 2,3,11\nigbd -12,3\nigf 4,3,8\norq 2064(%r11),%r10\nigbd 116,2\nigls 800,7\n"
"igf 7,2,13\nigf 7,3,9\nigf 5,3,11\norq 2072(%r11),%r9\nigls 832,7\nigf 7,3,10\n"
"igf 7,2,14\nigf 4,2,12\nigbd -104,3\nigf 5,2,15\nigla3 -0xe0,2\nigls -128,4\n"
"igu 4,0,5\nigu 4,3,4\nigu 6,2,7\nigu 1,2,2\nigf 2,4,8\nigf 7,5,12\n"
"igla -192,2\nigls -96,4\niguz 1,2,7\nigu 6,2,5\nigu 4,3,2\nigu 4,0,4\n"
"igf 7,2,9\nigls -64,2\nigf 5,4,13\nigla -160,4\nigu 2,3,7\nigu 1,4,5\n"
"igf 5,7,10\nigls -32,5\nigla -128,7\nigu 2,0,2\nigu 6,4,4\niguz 5,3,3\n"
"igu 1,7,1\nigf 1,3,11\nigls 928,1\nigbd 92,3\nigf 4,2,14\nigbd -36,2\n"
"igu 5,0,0\nigbd 120,4\nigu 6,7,5\norq 2080(%r11),%r10\nigls 896,6\nigf 5,0,15\n"
"igbd -8,0\nigf 6,0,8\norq 2088(%r11),%r9\nigls 960,5\nigf 5,0,10\nigls3 0x3e0,7\n"
"igf 1,0,9\nigf 1,4,13\norq 2096(%r11),%r10\nigls3 0x400,1\nigf 6,4,12\nigf 7,4,15\n"
"igls 1056,6\nigf 5,4,14\norq 2104(%r11),%r9\nigla -96,4\nigf 7,0,11\nigbd -4,0\n"
"igf 1,0,8\naddq $64,%r11\nigls 1088,5\nigbd 124,7\nigf 5,0,10\nigf 1,7,12\n"
"igf 6,0,9\nigf 6,7,13\nigbd -100,1\nigls 1120,6\nigf 6,0,11\nigf 5,7,14\n"
"igf 6,7,15\nigu 2,4,6\nigls 0,0\nigbd 28,5\nigu 0,1,7\nigf 6,7,8\n"
"igu 3,4,4\nigu 0,5,0\nvmovups %ymm8, -128(%rdx)\nigf 4,0,12\nigls 32,8\nigla -64,0\n"
"igu 2,0,4\nigu 8,1,6\nvmovups 32(%rcx),%ymm7\nigf 4,6,9\nigu 8,5,8\nigla -32,4\n"
"igu 3,0,0\nigf 0,8,13\nigls 64,8\nigu 8,1,0\nvmovups %ymm9, -96(%rdx)\nigls 96,9\n"
"vmovups %ymm13, 32(%rdx)\nigu 2,4,13\niguz 3,4,4\nigf 13,0,10\nigu 8,5,8\naddq $8,%r8\n"
"vmovups %ymm10, -64(%rdx)\nvbroadcastss 0(%r8),%ymm0\nigu 9,5,5\nvbroadcastss 4(%r8),%ymm10\nvmovups 0(%rcx),%ymm6\niga 10,7,13\n"
"igu 9,1,1\n{vex3} vaddps %ymm0,%ymm7,%ymm9\nsubq $256,%rdi\nigf 4,8,14\n{vex3} vmovups %ymm12,(%rdx)\nigla 0,8\n"
"igu 2,8,12\nigf 12,1,11\nvmovups 64(%rcx),%ymm1\niga 6,10,12\nvmovups %ymm14, 64(%rdx)\nigu 3,8,14\n"
"vmovups 96(%rcx),%ymm2\nigf 14,5,15\n{vex3} vmovups %ymm11,-0x20(%rdx)\nvmovups %ymm15, 96(%rdx)\nsubq $256,%rdx\niga 0,6,8\n"
"iga 2,10,15\niga 1,10,14\niga 0,1,10\niga 0,2,11\ncmpq %rcx,%rdx\njne .Lpair\n"
".Lterminal:\nigbd -96,0\norq -128(%rdi),%r10\nigbd 32,1\nigla 32,6\nigf 6,0,8\n"
"igf 6,1,12\nigla 64,7\nigf 7,0,9\nigf 7,1,13\nigla 96,4\nigf 4,0,10\n"
"igp 4,6,6\nigf 4,1,14\norq -120(%rdi),%r9\nigla 128,5\nigf 5,0,11\nigp 5,7,7\n"
"igf 5,1,15\nigbd -92,0\nigbd 36,1\nigla 160,2\nigf 2,0,8\nigp 2,6,6\n"
"igf 2,1,12\nigla 192,3\nigf 3,0,9\norq -112(%rdi),%r10\nigp 3,7,7\nigf 3,1,13\n"
"igla 224,4\nigf 4,0,10\nigp 4,6,6\nigf 4,1,14\nigla 256,5\nigf 5,0,11\n"
"igp 5,7,7\nigf 5,1,15\nigp 7,6,6\nvptest .Ltwo(%rip),%ymm6\njne .Lwide\norq -104(%rdi),%r9\n"
"igbd -128,0\nigbd -64,1\nigbd 0,2\nigbd 64,3\nigla -992,4\nigls -896,5\n"
"igu 5,0,6\nigu 1,4,7\nigf 7,6,8\nigu 5,2,5\nigu 3,4,4\nigf 4,5,12\n"
"orq -96(%rdi),%r10\nigla -960,4\nigls -864,5\nigu 5,0,6\nigu 1,4,7\nigf 7,6,9\n"
"igu 5,2,5\nigu 3,4,4\nigf 4,5,13\nigla -928,4\nigls -832,5\nigu 5,0,6\n"
"igu 1,4,7\norq -88(%rdi),%r9\nigf 7,6,10\nigu 5,2,5\nigu 3,4,4\nigf 4,5,14\n"
"igla -896,4\nigls -800,5\nigu 5,0,6\nigu 1,4,7\nigf 7,6,11\nigu 5,2,5\n"
"igu 3,4,4\nigf 4,5,15\norq -80(%rdi),%r10\nigbd -84,0\nigbd 44,1\nigla 416,6\n"
"igf 6,0,8\nigf 6,1,12\nigla 448,7\nigf 7,0,9\nigf 7,1,13\nigla 480,4\n"
"igf 4,0,10\nigp 4,6,6\norq -72(%rdi),%r9\nigf 4,1,14\nigla 512,5\nigf 5,0,11\n"
"igp 5,7,7\nigf 5,1,15\nigbd -88,0\nigbd 40,1\nigla 288,2\nigf 2,0,8\n"
"igp 2,6,6\nigf 2,1,12\nigla 320,3\norq -64(%rdi),%r10\nigf 3,0,9\nigp 3,7,7\n"
"igf 3,1,13\nigla 352,4\nigf 4,0,10\nigp 4,6,6\nigf 4,1,14\nigla 384,5\n"
"igf 5,0,11\nigp 5,7,7\nigf 5,1,15\nigp 7,6,6\norq -56(%rdi),%r9\nvptest .Ltwo(%rip),%ymm6\n"
"jne .Lwide\nigbd -124,0\nigbd -60,1\nigbd 4,2\nigbd 68,3\nigla -864,4\n"
"igls -768,5\nigu 5,0,6\nigu 1,4,7\nigf 7,6,8\nigu 5,2,5\nigu 3,4,4\n"
"orq -48(%rdi),%r10\nigf 4,5,12\nigla -832,4\nigls -736,5\nigu 5,0,6\nigu 1,4,7\n"
"igf 7,6,9\nigu 5,2,5\nigu 3,4,4\nigf 4,5,13\nigla -800,4\nigls -704,5\n"
"igu 5,0,6\norq -40(%rdi),%r9\nigu 1,4,7\nigf 7,6,10\nigu 5,2,5\nigu 3,4,4\n"
"igf 4,5,14\nigla -768,4\nigls -672,5\nigu 5,0,6\nigu 1,4,7\nigf 7,6,11\n"
"igu 5,2,5\nigu 3,4,4\norq -32(%rdi),%r10\nigf 4,5,15\nigbd -76,0\nigbd 52,1\n"
"igla 672,6\nigf 6,0,8\nigf 6,1,12\nigla 704,7\nigf 7,0,9\nigf 7,1,13\n"
"igla 736,4\nigf 4,0,10\norq -24(%rdi),%r9\nigp 4,6,6\nigf 4,1,14\nigla 768,5\n"
"igf 5,0,11\nigp 5,7,7\nigf 5,1,15\nigbd -80,0\nigbd 48,1\nigla 544,2\n"
"igf 2,0,8\nigp 2,6,6\nigf 2,1,12\norq -16(%rdi),%r10\nigla 576,3\nigf 3,0,9\n"
"igp 3,7,7\nigf 3,1,13\nigla 608,4\nigf 4,0,10\nigp 4,6,6\nigf 4,1,14\n"
"igla 640,5\nigf 5,0,11\nigp 5,7,7\nigf 5,1,15\norq -8(%rdi),%r9\nigp 7,6,6\n"
"vptest .Ltwo(%rip),%ymm6\njne .Lwide\nigbd -120,0\nigbd -56,1\nigbd 8,2\nigbd 72,3\n"
"igla -736,4\nigls -640,5\nigu 5,0,6\nigu 1,4,7\nigf 7,6,8\nigu 5,2,5\n"
"orq 0(%rdi),%r10\nigu 3,4,4\nigf 4,5,12\nigla -704,4\nigls -608,5\nigu 5,0,6\n"
"igu 1,4,7\nigf 7,6,9\nigu 5,2,5\nigu 3,4,4\nigf 4,5,13\nigla -672,4\n"
"igls -576,5\norq 8(%rdi),%r9\nigu 5,0,6\nigu 1,4,7\nigf 7,6,10\nigu 5,2,5\n"
"igu 3,4,4\nigf 4,5,14\nigla -640,4\nigls -544,5\nigu 5,0,6\nigu 1,4,7\n"
"igf 7,6,11\nigu 5,2,5\norq 16(%rdi),%r10\nigu 3,4,4\nigf 4,5,15\nigbd -68,0\n"
"igbd 60,1\nigla 928,6\nigf 6,0,8\nigf 6,1,12\nigla 960,7\nigf 7,0,9\n"
"igf 7,1,13\nigla 992,4\norq 24(%rdi),%r9\nigf 4,0,10\nigp 4,6,6\nigf 4,1,14\n"
"igla 1024,5\nigf 5,0,11\nigp 5,7,7\nigf 5,1,15\nigbd -72,0\nigbd 56,1\n"
"igla 800,2\nigf 2,0,8\nigp 2,6,6\norq 32(%rdi),%r10\nigf 2,1,12\nigla 832,3\n"
"igf 3,0,9\nigp 3,7,7\nigf 3,1,13\nigla 864,4\nigf 4,0,10\nigp 4,6,6\n"
"igf 4,1,14\nigla 896,5\nigf 5,0,11\nigp 5,7,7\norq 40(%rdi),%r9\nigf 5,1,15\n"
"igp 7,6,6\nvptest .Ltwo(%rip),%ymm6\njne .Lwide\nigbd -116,0\nigbd -52,1\nigbd 12,2\n"
"igbd 76,3\nigla -608,4\nigls -512,5\nigu 5,0,6\nigu 1,4,7\nigf 7,6,8\n"
"orq 48(%rdi),%r10\nigu 5,2,5\nigu 3,4,4\nigf 4,5,12\nigla -576,4\nigls -480,5\n"
"igu 5,0,6\nigu 1,4,7\nigf 7,6,9\nigu 5,2,5\nigu 3,4,4\nigf 4,5,13\n"
"igla -544,4\norq 56(%rdi),%r9\nigls -448,5\nigu 5,0,6\nigu 1,4,7\nigf 7,6,10\n"
"igu 5,2,5\nigu 3,4,4\nigf 4,5,14\nigla -512,4\nigls -416,5\nigu 5,0,6\n"
"igu 1,4,7\nigf 7,6,11\norq 64(%rdi),%r10\nigu 5,2,5\nigu 3,4,4\nigf 4,5,15\n"
"igbd -32,0\nigbd 96,1\nigls 128,6\nigf 6,0,8\nigf 6,1,12\nigls 160,7\n"
"igf 7,0,9\nigf 7,1,13\norq 72(%rdi),%r9\nigls 192,4\nigf 4,0,10\nigp 4,6,6\n"
"igf 4,1,14\nigls 224,5\nigf 5,0,11\nigp 5,7,7\nigf 5,1,15\nigbd -28,0\n"
"igbd 100,1\nigls 256,2\nigf 2,0,8\norq 80(%rdi),%r10\nigp 2,6,6\nigf 2,1,12\n"
"igls 288,3\nigf 3,0,9\nigp 3,7,7\nigf 3,1,13\nigls 320,4\nigf 4,0,10\n"
"igp 4,6,6\nigf 4,1,14\nigls 352,5\nigf 5,0,11\norq 88(%rdi),%r9\nigp 5,7,7\n"
"igf 5,1,15\nigp 7,6,6\nvptest .Ltwo(%rip),%ymm6\njne .Lwide\nigbd -112,0\nigbd -48,1\n"
"igbd 16,2\nigbd 80,3\nigla -480,4\nigls -384,5\nigu 5,0,6\nigu 1,4,7\n"
"orq 96(%rdi),%r10\nigf 7,6,8\nigu 5,2,5\nigu 3,4,4\nigf 4,5,12\nigla -448,4\n"
"igls -352,5\nigu 5,0,6\nigu 1,4,7\nigf 7,6,9\nigu 5,2,5\nigu 3,4,4\n"
"igf 4,5,13\norq 104(%rdi),%r9\nigla -416,4\nigls -320,5\nigu 5,0,6\nigu 1,4,7\n"
"igf 7,6,10\nigu 5,2,5\nigu 3,4,4\nigf 4,5,14\nigla -384,4\nigls -288,5\n"
"igu 5,0,6\nigu 1,4,7\norq 112(%rdi),%r10\nigf 7,6,11\nigu 5,2,5\nigu 3,4,4\n"
"igf 4,5,15\nigbd -24,0\nigbd 104,1\nigls 384,6\nigf 6,0,8\nigf 6,1,12\n"
"igls 416,7\nigf 7,0,9\norq 120(%rdi),%r9\nigf 7,1,13\nigls 448,4\nigf 4,0,10\n"
"igp 4,6,6\nigf 4,1,14\nigls 480,5\nigf 5,0,11\nigp 5,7,7\nigf 5,1,15\n"
"igbd -20,0\nigbd 108,1\nigls 512,2\norq 0(%r11),%r10\nigf 2,0,8\nigp 2,6,6\n"
"igf 2,1,12\nigls 544,3\nigf 3,0,9\nigp 3,7,7\nigf 3,1,13\nigls 576,4\n"
"igf 4,0,10\nigp 4,6,6\nigf 4,1,14\nigls 608,5\norq 8(%r11),%r9\nigf 5,0,11\n"
"igp 5,7,7\nigf 5,1,15\nigp 7,6,6\nvptest .Ltwo(%rip),%ymm6\njne .Lwide\nigbd -108,0\n"
"igbd -44,1\nigbd 20,2\nigbd 84,3\nigla -352,4\nigls -256,5\nigu 5,0,6\n"
"orq 16(%r11),%r10\nigu 1,4,7\nigf 7,6,8\nigu 5,2,5\nigu 3,4,4\nigf 4,5,12\n"
"igla -320,4\nigls -224,5\nigu 5,0,6\nigu 1,4,7\nigf 7,6,9\nigu 5,2,5\n"
"igu 3,4,4\norq 24(%r11),%r9\nigf 4,5,13\nigla -288,4\nigls -192,5\nigu 5,0,6\n"
"igu 1,4,7\nigf 7,6,10\nigu 5,2,5\nigu 3,4,4\nigf 4,5,14\nigla -256,4\n"
"igls -160,5\nigu 5,0,6\norq 32(%r11),%r10\nigu 1,4,7\nigf 7,6,11\nigu 5,2,5\n"
"igu 3,4,4\nigf 4,5,15\nigbd -16,0\nigbd 112,1\nigls 640,6\nigf 6,0,8\n"
"igf 6,1,12\nigls 672,7\norq 40(%r11),%r9\nigf 7,0,9\nigf 7,1,13\nigls 704,4\n"
"igf 4,0,10\nigp 4,6,6\nigf 4,1,14\nigls 736,5\nigf 5,0,11\nigp 5,7,7\n"
"igf 5,1,15\nigbd -12,0\nigbd 116,1\norq 48(%r11),%r10\nigls 768,2\nigf 2,0,8\n"
"igp 2,6,6\nigf 2,1,12\nigls 800,3\nigf 3,0,9\nigp 3,7,7\nigf 3,1,13\n"
"igls 832,4\nigf 4,0,10\nigp 4,6,6\nigf 4,1,14\norq 56(%r11),%r9\nigls 864,5\n"
"igf 5,0,11\nigp 5,7,7\nigf 5,1,15\nigp 7,6,6\nvptest .Ltwo(%rip),%ymm6\njne .Lwide\n"
"igbd -104,0\nigbd -40,1\nigbd 24,2\nigbd 88,3\nigla -224,4\nigls -128,5\n"
"orq 2048(%r11),%r10\nigu 5,0,6\nigu 1,4,7\nigf 7,6,8\nigu 5,2,5\nigu 3,4,4\n"
"igf 4,5,12\nigla -192,4\nigls -96,5\nigu 5,0,6\nigu 1,4,7\nigf 7,6,9\n"
"igu 5,2,5\norq 2056(%r11),%r9\nigu 3,4,4\nigf 4,5,13\nigla -160,4\nigls -64,5\n"
"igu 5,0,6\nigu 1,4,7\nigf 7,6,10\nigu 5,2,5\nigu 3,4,4\nigf 4,5,14\n"
"igla -128,4\nigls -32,5\norq 2064(%r11),%r10\nigu 5,0,6\nigu 1,4,7\nigf 7,6,11\n"
"igu 5,2,5\nigu 3,4,4\nigf 4,5,15\nigbd -8,0\nigbd 120,1\nigls 896,6\n"
"igf 6,0,8\nigf 6,1,12\norq 2072(%r11),%r9\nigls 928,7\nigf 7,0,9\nigf 7,1,13\n"
"igls 960,4\nigf 4,0,10\nigp 4,6,6\nigf 4,1,14\nigls 992,5\nigf 5,0,11\n"
"igp 5,7,7\nigf 5,1,15\nigbd -4,0\norq 2080(%r11),%r10\nigbd 124,1\nigls 1024,2\n"
"igf 2,0,8\nigp 2,6,6\nigf 2,1,12\nigls 1056,3\nigf 3,0,9\nigp 3,7,7\n"
"igf 3,1,13\nigls 1088,4\nigf 4,0,10\nigp 4,6,6\norq 2088(%r11),%r9\nigf 4,1,14\n"
"igls 1120,5\nigf 5,0,11\nigp 5,7,7\nigf 5,1,15\nigp 7,6,6\nvptest .Ltwo(%rip),%ymm6\n"
"jne .Lwide\nigbd -100,0\nigbd -36,1\nigbd 28,2\nigbd 92,3\nigla -96,4\n"
"orq 2096(%r11),%r10\nigls 0,5\nigu 5,0,6\nigu 1,4,7\nigf 7,6,8\nigu 5,2,5\n"
"igu 3,4,4\nigf 4,5,12\nigla -64,4\nigls 32,5\nigu 5,0,6\nigu 1,4,7\n"
"igf 7,6,9\norq 2104(%r11),%r9\nigu 5,2,5\nigu 3,4,4\nigf 4,5,13\nigla -32,4\n"
"igls 64,5\nigu 5,0,6\nigu 1,4,7\nigf 7,6,10\nigu 5,2,5\nigu 3,4,4\n"
"igf 4,5,14\nigla 0,4\nigls 96,5\nigu 5,0,6\nigu 1,4,7\nigf 7,6,11\n"
"igu 5,2,5\nigu 3,4,4\nigf 4,5,15\nvmovups %ymm8,-128(%rdx)\nvmovups %ymm9,-96(%rdx)\nvmovups %ymm10,-64(%rdx)\n"
"vmovups %ymm11,-32(%rdx)\nvmovups %ymm12,0(%rdx)\nvmovups %ymm13,32(%rdx)\nvmovups %ymm14,64(%rdx)\nvmovups %ymm15,96(%rdx)\norq %r10,%r9\n"
"movabsq $0x4000000040000000,%r8\ntestq %r8,%r9\njne .Lwide\nvzeroupper\nret\n.Lwide:\n"
"subq $128,%rdi\nsubq $2944,%rsi\nsubq $128,%rdx\nvzeroupper\njmp scaled32\n.size challenge_gemm,.-challenge_gemm\n"
".pushsection .rodata\n.p2align 5\n.Ltwo:\n.rept 8\n.long 0x40000000\n.endr\n"
".popsection\n.purgem igf\n.purgem igu\n.purgem iguz\n.purgem iga\n.purgem igp\n"
".purgem igla\n.purgem igls\n.purgem igla3\n.purgem igls3\n.purgem igbd\n.purgem ign\n"
".purgem igq\n.purgem igm\n"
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

#if defined(__x86_64__) && defined(__ELF__) && !defined(__ILP32__) && defined(__AVX2__) && defined(__FMA__)
static __attribute__((used,noinline,cold)) void scaled32(const float *A,const float *B,float *C) {
 n32_fallback(A,B,C,32,32,32);
}
#endif
