/* Terry-Ding, MIT. Adapt the 2x32 contractions of Amaraaa123 #62378
 * (MIT). Credit also to the N32 paired-difference experiment based on
 * Atreides #62724 and Amaraaa123 #62641 (MIT). New A correction pass
 * emits 32 rows of 32 adjacent-row differences and reads them twice,
 * removing all mixed row subtractions from the repeated tile. Direct
 * depths have been assigned to two groups by remaining update count.
 * Split each B self-product projection into two eight-deep chains.
 * Every raw input contributes to the weighted energy bound. Each row
 * or column is charged all paired squares, 45/64 of early direct and
 * 45/128 of late direct squares. The sum of the two maxima times 34
 * must be below 1667 times a lower bound on the product of input peaks.
 * The scratch selector comes from SohaibAli9 #61765 (MIT). Recovery
 * uses Terry-Ding #41747 helpers from our N64 sprint. Older credits
 * and notices below refer to those earlier implementations. */
/* SohaibAli9 2026 MIT, Wave 127. Finish C+32 with four correction vectors in registers using two B cursors. Align wrapped FMAs by redistributing VEX prefixes at fixed loop size after DaysSky #60315 (MIT). Retain all 32 energy updates and W125 limits. Register reuse inspired by Lexovian #60322 (MIT). */
/* SohaibAli9 2026 MIT. Share the half-width correction code across all layouts. Rotate column stores for C+32, bypass vector zero in a register, and load the first three vectors from the previous pass. Balance parallel energy chains. Workspace displacement -128, text skip 2176. */
/* SohaibAli9 2026 MIT, Wave 125. Adapt the DaysSky #59778 panel (FairwayIntel #59440, idpitt_dev #59333, coroutinely #50238, Lexovian #59382, MIT). Keep W121 correction energies and the streaming wrap path. Put the older input in VEX.vvvv in 384 FMAs (Lexovian #59518, MIT). */
/* SohaibAli9 2026 MIT, Wave 121. The aligned correction pass sums the B columns in two passes, columns 32..63 and then 0..31, which leaves four more registers for temporaries. New instruction order from a timing search on Zen 3. The scale guard keeps every energy term, comparison and fallback of Wave 120. Adjacent assembly strings are joined to save source bytes. */
/* SohaibAli9 2026 MIT, Wave 120. Place the aligned XI body before the entry at 256-byte alignment, as in coroutinely #50238. */
/* SohaibAli9 2026 MIT, Wave 102. Tune cursor setup and energy reduction scheduling in XI. Preserve the prefix energy coverage and all log comparisons. */
/* SohaibAli9 2026 MIT, Wave 102. Compare every lane of both energy vectors to the first aggregate B lane. Check the reference exponent before using the ratios. All earlier descriptions refer to earlier versions. */
/* SohaibAli9 2026 MIT, Wave 102. Fuse the negated B products into each running column sum. Accumulate energy after every update, including both halves of each pair. The log ratio accounts for the greater energy of prefix sums. Earlier notes describe previous variants. */
/* SohaibAli9 2026 MIT, Wave 102. All 32 energy contributions retained. Compare the lane energies and screen extreme magnitudes. Upstream notes below describe their original versions. */
/* SohaibAli9 2026 MIT, Wave 101. Reordered independent XI loads, additions and FMAs on Zen 3. */
/* SohaibAli9 2026 MIT, Wave 101. Correction pass with low temporaries, padded to its former length. */
/* SohaibAli9 2026 MIT, Wave 98. Exchange temporary registers 10 and 11 in XI. All products and partial sums retained. */
/* SohaibAli9 2026 MIT, Wave 98. Reordered independent XI loads, additions and FMAs on Zen 3. */
/* SohaibAli9 2026 MIT, Wave 98. Unsigned energy bounds and older operand in vvvv at gap 20. All products and partial sums retained. */
/* SohaibAli9 2026 MIT. Replace magnitude maxima with eight lane energies over all products and partial sums. Reject energy spread above three exponent steps, imbalance or extreme energies. */
/* SohaibAli9 2026 MIT. Independent chains for products and partial sums. */
/* SohaibAli9 2026 MIT, Wave 87. Adapt CR410 entry and overlap reductions with stores. All 32 product checks and both lane ranges retained. */
/* SohaibAli9 2026 MIT, Wave 87. Interleave the pair reductions. Align wrapped entry. */
/* SohaibAli9 2026, MIT. Scale-invariant pair guard on our Wave 55 / pair-guard schedule.
 * Removes fixed-band spot-checking in SETUP_qf; tracks unsigned-max shifted magnitudes
 * of all A and B pair products and partial sums in XI_qf via vpaddd+vpmaxud, keeping the
 * fast path active across ordinary uniform scales [2^-32, 2^+32) while falling back to
 * double accumulation on scale imbalance (>8x), extreme exponents, NaN/Inf, or outliers. */
/* SohaibAli9 2026, MIT. Based on our Wave 55 schedule.
 * A failed scale or pair test now goes directly to double accumulation.
 * This avoids re-enabling a cancellation-prone path when both matrices
 * have large spikes. The W55 notes below describe the original version. */
/* SohaibAli9 (MIT, 2026), Wave 55. From our n64_w31_low (lineage, credits and MIT licence follow; upstream entries #34540, #33340, #30594, #30420, #26516,
 * #25127, #24968, #16920, #12473, #8776). The range guard now covers every Winograd pair. The correction pass already forms each product
 * a_s*a_t and b_s*b_t; every partial sum of two of them is ORed into a register, and bit 30 of the result is clear only if all are below 2 in size
 * (NaN and Inf set it). With a sampled entry of A and of B in [0.25,2), that bounds the extra rounding error of the pairs. If a test fails, all entries
 * are scanned before C is written: the exact maxima choose this path or plain sums of products. New instruction order in that pass, from a timing search. */
/* SohaibAli9 (MIT, 2026), Wave 31. From our n64_cr31_slot0. Columns 0..31 of every row pair now run before columns 32..63,
 * so the column sums of the first panel are still in ymm0..3 when its tile starts and are not loaded again (the panel order
 * of our CR-62 file, whose lineage and credits follow below). The row pair that wraps a page keeps the old order.
 * The workspace starts 128 bytes below its page end instead of 64. Same products and sums; all earlier credits and the MIT licence follow. */
/* SohaibAli9 (MIT, 2026). Stream wrapped stores and keep each direct A broadcast in FMA source 1 (AT&T order). */
/* SohaibAli9 (MIT, 2026) Wave 10. Rotate Wave 6 temporaries and test operand order as in Violet Turner #34540 (MIT). */
/* SohaibAli9 (MIT, 2026), Wave 6. From our #33340 (Praveen #30594 tile and frame). The correction pass reads A upwards and
 * B downwards, so the rows of A the first tiles need and the rows of B just summed are the most recently used lines.
 * Both halves run whole, one after the other: switching halves every 16 rows only helped when A, B and C shared a page offset. */
/* SohaibAli9 (MIT, 2026), Wave 2. From n64_shift.c. Keep the B and C rotation for C at +32B. Restore Praveen #30594 page selection with a 32-bit LEA for page B+6. The previous selector shifted the bit reversal constant instead of B. */
/* Copyright (c) 2026 SohaibAli9. MIT.
 * Derived from Praveen #30594. SohaibAli9 checks K first and interleaves
 * a two-ended AVX2 magnitude test with the workspace selector. Derive the
 * input and correction pointers from the counters after reduction. Rebuild
 * the dimensions on a cold edge. Split row shuffles between shuffle and
 * blend, inspired by Violet Turner #32104 (MIT, 2026). As in #30594 the
 * caller fences before publishing streaming stores to another thread.
 */
/* AutoPrize N=64, derived from entry #30420 (MIT); changes: r1 (cached stores off a 64-byte line) and no stack saves around the panels; pointers are recovered from their end values. All earlier credits and the MIT licence follow. */
/* Derived from autoprize entry #26516 by saatvik-viniak; changes by saatvik-viniak: A/B scale check on the largest row and column sums of the paired products, plain sums of products when A and B differ in size (scale checks as in #29169 isultanov and #29463 tcb_dna); instruction order, registers, encodings and loop start of the 2x32 main tile searched on Zen 3 (orders from #26084, #26393, #26441, #26626 by tcb_dna and #26468 by saatvik-viniak); some B rows and row pairs taken in another order. */
/* Derived from autoprize entry #26426 by tcb_dna; changes by saatvik-viniak: instruction order of the 2x32 main tile refined by timing search on Zen 3; arithmetic unchanged. */
/* Derived from autoprize entry #25127 by isultanov (is-n64-24968-waytag-waw0ab-v13), MIT-licensed, itself derived from
 * entry #24968 / #24937 by SohaibAli9 and entry #16920 by Lexovian; their notes and all earlier credits follow.
 * tcb_dna: searches on Zen 3 with timed machine code: new instruction order of the main tile, searched from a plain step pattern, first and last tile parts from an earlier order of ours, 32 of 32 direct rows and 16 of 16 row pairs of B in another order, 2 pairs with the halves swapped; the sums pass in a searched order of its own, and the column sums in another place of the page (offset 2752 in place of the way-tag place); same formula. */
/* Changes by isultanov (v13): on top of n64_v12 (#6 135.054 GF/s), added exact 0-byte-shift
 * register-only A-load WAW breaks (%ymm12 -> %ymm15 on 288/800/-736/-224(%rdi)) in wp_xi,
 * eliminating all remaining A-load and B-load WAW chains with zero reordering or offset shift. */
/* Changes by isultanov (v12): exact 0-byte-shift register-only WAW break on 32(%rcx)/288(%rcx)
 * (%ymm13 -> %ymm14) in n64_v8 wp_xi (preserving #24968 EPYC tile, 8-page way-tag selector, and
 * exact instruction order/byte offsets). */
/* Changes by isultanov: on top of SohaibAli9 #24968 / Lexovian #16920 (MIT, EPYC 7B13 tile +
 * Zen 3 L1D way-tag hash selector), eliminated back-to-back %ymm13 WAW chains in wp_xi by
 * rotating B-column loads across free regs %ymm13/%ymm14 (preserving wp_panel byte-identically). */
/* SPDX-License-Identifier: MIT */
/*
MIT License

Copyright (c) 2026 AutoPrize & Contributors (sgemm-claude, muatfan-Najm, CubeJerry, rpinho, zianyan)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

/* Zen 3 SGEMM for 64 x 64.
 *
 * Changes by SohaibAli9, on top of AutoPrize #16920 by Lexovian:
 *  - The roughly 1050 instructions of the 2 x 32 row tile are the same,
 *    with the same order of additions into each output element, but they are
 *    issued in a new order. The order came from a search that timed complete
 *    64 x 64 calls on an EPYC 7B13. Results are bit-identical to #16920.
 *  - An explicit jump enters the loop. #16920 gets the same effect from the
 *    jump that GAS puts inside .nops 105. With #16920's own loop, falling
 *    into it instead made each call 3 to 5% slower.
 *  - wp_xi handles eight rows of A per pass, as #12473 does, and mixes the
 *    A and B loads more evenly.
 *  - The workspace page is picked at run time. Zen 3 tags L1D ways with a
 *    hash of address bits 12..27. If the workspace shares a hash with a page
 *    of B, each access to one evicts the other and the call runs about 10%
 *    slower. Eight pages are reserved, and the code uses one whose hash
 *    differs from every page of B. The offset in the page keeps the column
 *    sums out of the cache sets used by the active half of B.
 *
 * Upstream credits, all MIT-licensed:
 *  - #16920 by Lexovian, derived from #8776 by apullin: destructive in-place
 *    vaddps in PBI and the wp_xi register rotation.
 *  - #8776 and #7467 by apullin, including the w119 and Astra variants.
 *  - #12473 by tcb_dna: eight-row wp_xi pass.
 *  - #3119 by tugay and #3541 by tcb_dna: the original kernels.
 *  - #2589 and #3033 by saatvik-viniak: the store strategy.
 *
 * Each 2 x 32 tile uses 32 direct products and 16 Winograd pairs.
 * For s = q and t = q + 16, recover the two products as
 *     (a_s + b_t) * (a_t + b_s) - a_s*a_t - b_s*b_t.
 * wp_xi produces the row sums and negated column sums once per call.
 * Compute columns 0..31 first. Both panels start at rows 62 and 63
 * and walk backwards by two. The two direct terms in group j use
 * k = 32+j and 48+j. The Winograd pair uses q = (j+2) mod 16.
 * The aligned workspace is for single-threaded use. As in #3541, fence
 * the streaming stores before publishing C to another thread.
 */
#include <stddef.h>
#if defined(__x86_64__) && defined(__SSE2__)
#include <immintrin.h>
#endif

/* Convert a tiny FP64 result to integral subnormal units first. This
 * preserves its FP32 bits even with FTZ. Bound oversized roundoff at
 * the largest finite FP32 result. */
static inline float tg_narrow(double x) {
    if (x > 0x1.fffffep127) return 0x1.fffffep127f;
    if (x < -0x1.fffffep127) return -0x1.fffffep127f;
    if (__builtin_fabs(x) >= 0x1p-126) return (float)x;
#if defined(__x86_64__) && defined(__SSE2__)
    int i = _mm_cvtsd_si32(_mm_set_sd(x * 0x1p149));
    unsigned u = i < 0 ? 0x80000000u | (unsigned)(-i) : (unsigned)i;
    float y;
    __builtin_memcpy(&y,&u,4);
    return y;
#else
    return (float)x;
#endif
}
/* Reconstruct small inputs exactly even when denormals are zero in
 * native FP32 arithmetic. A normal binary32 is exact in binary64. */
static inline double tg_read(const float *p) {
    unsigned u;
    __builtin_memcpy(&u,p,sizeof u);
    unsigned m=u&0x7fffffffU;
    if (m>=0x800000U) return (double)*p;
    return ((u>>31)?-(double)m:(double)m)*0x1p-149;
}

__attribute__((used,cold,noinline,optimize("O3,no-unroll-loops,no-associative-math")))
static void wide64(const float *A, const float *B, float *C, int M, int N, int K)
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
                for (size_t t=0;t<nc;t++) C[(i+r)*N+j+t]=tg_narrow(h[r][t]);
        }
    }
}
#if defined(__x86_64__) && defined(__ELF__) && !defined(__ILP32__) && defined(__AVX2__) && defined(__FMA__)
__asm__(
".macro T31 st,nt\nmovl $2,%r11d\n5:\nmovl $32,%eax\n.p2align 6\n1:\nvbroadcastss 4(%r10),%ymm0\nvbroadcastss -72(%rdi),%ymm1\nvbroadcastss 56(%rcx),%ymm3\nvmovaps 0(%r8),%ymm4\nvbroadcastss 0(%r10),%ymm5\n"
"vmovaps 96(%r8),%ymm6\nvmovaps 32(%r8),%ymm7\nvaddps %ymm7,%ymm5,%ymm9\nvbroadcastss -8(%rdi),%ymm2\nvaddps %ymm4,%ymm5,%ymm8\nvaddps %ymm6,%ymm5,%ymm11\nvaddps %ymm4,%ymm0,%ymm12\nvmovaps 64(%r8),%ymm4\n"
"vaddps %ymm7,%ymm0,%ymm13\nvaddps %ymm6,%ymm0,%ymm15\nvaddps %ymm4,%ymm5,%ymm10\nvaddps 7680(%rsi),%ymm1,%ymm6\nvaddps %ymm4,%ymm0,%ymm14\nvaddps %ymm3,%ymm6,%ymm5\nvaddps 3584(%rsi),%ymm2,%ymm0\n"
"vaddps 7712(%rsi),%ymm1,%ymm4\nvfmadd231ps %ymm0,%ymm6,%ymm8\nvbroadcastss 120(%rcx),%ymm6\nvaddps 3616(%rsi),%ymm2,%ymm7\nvfmadd231ps %ymm7,%ymm4,%ymm9\nvaddps %ymm6,%ymm0,%ymm0\nvfmadd231ps %ymm0,%ymm5,%ymm12\n"
"vaddps 7744(%rsi),%ymm1,%ymm5\nvaddps %ymm3,%ymm4,%ymm0\nvaddps 3648(%rsi),%ymm2,%ymm4\nvaddps %ymm6,%ymm7,%ymm7\nvfmadd231ps %ymm4,%ymm5,%ymm10\nvaddps 7776(%rsi),%ymm1,%ymm1\nvfmadd231ps %ymm7,%ymm0,%ymm13\n"
"vaddps %ymm6,%ymm4,%ymm4\nvaddps 3680(%rsi),%ymm2,%ymm7\nvaddps %ymm6,%ymm7,%ymm0\nvaddps %ymm3,%ymm5,%ymm2\nvfmadd231ps %ymm7,%ymm1,%ymm11\nvfmadd231ps %ymm4,%ymm2,%ymm14\nvbroadcastss 0(%r9),%ymm2\n"
"vmovups 8192(%rsi),%ymm4\nvbroadcastss 0(%rdi),%ymm6\nvfmadd231ps %ymm4,%ymm6,%ymm8\nvaddps %ymm3,%ymm1,%ymm1\nvmovups 8224(%rsi),%ymm7\nvfmadd231ps %ymm0,%ymm1,%ymm15\nvfmadd231ps %ymm4,%ymm2,%ymm12\n"
"vmovups 8256(%rsi),%ymm0\nvbroadcastss -68(%rdi),%ymm1\nvfmadd231ps %ymm0,%ymm6,%ymm10\nvmovups 8448(%rsi),%ymm4\nvfmadd231ps %ymm0,%ymm2,%ymm14\nvfmadd231ps %ymm7,%ymm2,%ymm13\nvfmadd231ps %ymm7,%ymm6,%ymm9\n"
"vmovups 8288(%rsi),%ymm3\nvfmadd231ps %ymm3,%ymm2,%ymm15\nvfmadd231ps %ymm3,%ymm6,%ymm11\nvbroadcastss 4(%r9),%ymm7\nvbroadcastss 60(%rcx),%ymm3\nvmovups 8480(%rsi),%ymm2\nvfmadd231ps %ymm2,%ymm7,%ymm13\n"
"vbroadcastss 4(%rdi),%ymm6\nvfmadd231ps %ymm2,%ymm6,%ymm9\nvmovups 8512(%rsi),%ymm5\nvfmadd231ps %ymm4,%ymm6,%ymm8\nvfmadd231ps %ymm5,%ymm6,%ymm10\nvfmadd231ps %ymm5,%ymm7,%ymm14\nvfmadd231ps %ymm4,%ymm7,%ymm12\n"
"vbroadcastss -4(%rdi),%ymm2\nvbroadcastss 124(%rcx),%ymm5\nvaddps 3872(%rsi),%ymm2,%ymm4\nvmovups 8544(%rsi),%ymm0\nvfmadd231ps %ymm0,%ymm6,%ymm11\nvaddps 7936(%rsi),%ymm1,%ymm6\nvfmadd231ps %ymm0,%ymm7,%ymm15\n"
"vaddps 3840(%rsi),%ymm2,%ymm7\nvfmadd231ps %ymm7,%ymm6,%ymm8\nvaddps %ymm5,%ymm7,%ymm0\nvaddps %ymm3,%ymm6,%ymm7\nvfmadd231ps %ymm0,%ymm7,%ymm12\nvaddps 7968(%rsi),%ymm1,%ymm6\nvaddps 8000(%rsi),%ymm1,%ymm7\n"
"vaddps %ymm3,%ymm6,%ymm0\nvfmadd231ps %ymm4,%ymm6,%ymm9\nvaddps %ymm5,%ymm4,%ymm6\nvaddps 3904(%rsi),%ymm2,%ymm4\nvfmadd231ps %ymm6,%ymm0,%ymm13\nvaddps %ymm5,%ymm4,%ymm0\nvaddps %ymm3,%ymm7,%ymm6\n"
"vfmadd231ps %ymm4,%ymm7,%ymm10\nvfmadd231ps %ymm0,%ymm6,%ymm14\nvaddps 8032(%rsi),%ymm1,%ymm7\nvaddps %ymm3,%ymm7,%ymm4\nvmovups 8736(%rsi),%ymm6\nvbroadcastss 8(%rdi),%ymm0\nvaddps 3936(%rsi),%ymm2,%ymm1\n"
"vaddps %ymm5,%ymm1,%ymm3\nvmovups 8704(%rsi),%ymm2\nvbroadcastss 8(%r9),%ymm5\nvfmadd231ps %ymm6,%ymm0,%ymm9\nvfmadd231ps %ymm1,%ymm7,%ymm11\nvfmadd231ps %ymm2,%ymm0,%ymm8\nvbroadcastss -40(%rdi),%ymm7\n"
"vfmadd231ps %ymm2,%ymm5,%ymm12\nvbroadcastss -104(%rdi),%ymm1\nvfmadd231ps %ymm3,%ymm4,%ymm15\nvfmadd231ps %ymm6,%ymm5,%ymm13\nvmovups 8768(%rsi),%ymm2\nvmovups 8800(%rsi),%ymm4\nvfmadd231ps %ymm2,%ymm0,%ymm10\n"
"vfmadd231ps %ymm2,%ymm5,%ymm14\nvbroadcastss 12(%r9),%ymm3\nvfmadd231ps %ymm4,%ymm5,%ymm15\nvfmadd231ps %ymm4,%ymm0,%ymm11\nvmovups 8992(%rsi),%ymm6\nvbroadcastss 12(%rdi),%ymm2\nvmovups 8960(%rsi),%ymm5\n"
"vfmadd231ps %ymm5,%ymm3,%ymm12\nvfmadd231ps %ymm5,%ymm2,%ymm8\nvbroadcastss 88(%rcx),%ymm4\nvmovups 9024(%rsi),%ymm5\nvfmadd231ps %ymm6,%ymm3,%ymm13\nvfmadd231ps %ymm6,%ymm2,%ymm9\nvfmadd231ps %ymm5,%ymm3,%ymm14\n"
"vfmadd231ps %ymm5,%ymm2,%ymm10\nvaddps 1536(%rsi),%ymm7,%ymm6\nvmovups 9056(%rsi),%ymm5\nvbroadcastss 24(%rcx),%ymm0\nvfmadd231ps %ymm5,%ymm3,%ymm15\nvfmadd231ps %ymm5,%ymm2,%ymm11\nvaddps 5632(%rsi),%ymm1,%ymm3\n"
"vaddps %ymm0,%ymm3,%ymm2\nvfmadd231ps %ymm3,%ymm6,%ymm8\nvaddps 1600(%rsi),%ymm7,%ymm5\nvaddps %ymm4,%ymm6,%ymm3\nvfmadd231ps %ymm2,%ymm3,%ymm12\nvaddps 1568(%rsi),%ymm7,%ymm6\nvaddps 5696(%rsi),%ymm1,%ymm3\n"
"vaddps 5664(%rsi),%ymm1,%ymm2\nvfmadd231ps %ymm2,%ymm6,%ymm9\nvaddps %ymm4,%ymm6,%ymm6\nvaddps %ymm0,%ymm2,%ymm2\nvfmadd231ps %ymm2,%ymm6,%ymm13\nvaddps 1632(%rsi),%ymm7,%ymm7\nvaddps %ymm0,%ymm3,%ymm2\n"
"vaddps %ymm4,%ymm5,%ymm6\nvfmadd231ps %ymm3,%ymm5,%ymm10\nvfmadd231ps %ymm2,%ymm6,%ymm14\nvbroadcastss 16(%r9),%ymm5\nvmovups 9216(%rsi),%ymm3\nvaddps 5728(%rsi),%ymm1,%ymm6\nvfmadd231ps %ymm6,%ymm7,%ymm11\n"
"vaddps %ymm0,%ymm6,%ymm2\nvbroadcastss -56(%rdi),%ymm1\nvbroadcastss 16(%rdi),%ymm6\nvfmadd231ps %ymm3,%ymm6,%ymm8\nvaddps %ymm4,%ymm7,%ymm0\nvfmadd231ps %ymm2,%ymm0,%ymm15\nvfmadd231ps %ymm3,%ymm5,%ymm12\n"
"vmovups 9248(%rsi),%ymm7\nvmovups 9280(%rsi),%ymm4\nvbroadcastss -120(%rdi),%ymm0\nvmovups 9472(%rsi),%ymm2\nvfmadd231ps %ymm7,%ymm5,%ymm13\nvfmadd231ps %ymm7,%ymm6,%ymm9\nvmovups 9312(%rsi),%ymm3\n"
"vfmadd231ps %ymm4,%ymm6,%ymm10\nvfmadd231ps %ymm4,%ymm5,%ymm14\nvfmadd231ps %ymm3,%ymm5,%ymm15\nvfmadd231ps %ymm3,%ymm6,%ymm11\nvmovups 9504(%rsi),%ymm7\nvbroadcastss 20(%r9),%ymm4\nvbroadcastss 20(%rdi),%ymm5\n"
"vfmadd231ps %ymm2,%ymm5,%ymm8\nvfmadd231ps %ymm2,%ymm4,%ymm12\nvfmadd231ps %ymm7,%ymm5,%ymm9\nvmovups 9536(%rsi),%ymm3\nvfmadd231ps %ymm7,%ymm4,%ymm13\nvfmadd231ps %ymm3,%ymm4,%ymm14\nvfmadd231ps %ymm3,%ymm5,%ymm10\n"
"vbroadcastss 72(%rcx),%ymm7\nvaddps 4608(%rsi),%ymm0,%ymm3\nvbroadcastss 8(%rcx),%ymm6\nvmovups 9568(%rsi),%ymm2\nvfmadd231ps %ymm2,%ymm4,%ymm15\nvfmadd231ps %ymm2,%ymm5,%ymm11\nvaddps 512(%rsi),%ymm1,%ymm4\n"
"vaddps 4640(%rsi),%ymm0,%ymm5\nvfmadd231ps %ymm3,%ymm4,%ymm8\nvaddps %ymm6,%ymm3,%ymm2\nvaddps %ymm7,%ymm4,%ymm3\nvfmadd231ps %ymm2,%ymm3,%ymm12\nvaddps 576(%rsi),%ymm1,%ymm4\nvaddps 544(%rsi),%ymm1,%ymm3\n"
"vaddps 4672(%rsi),%ymm0,%ymm2\nvfmadd231ps %ymm5,%ymm3,%ymm9\nvaddps %ymm7,%ymm3,%ymm3\nvaddps %ymm6,%ymm5,%ymm5\nvfmadd231ps %ymm5,%ymm3,%ymm13\nvaddps %ymm7,%ymm4,%ymm3\nvaddps %ymm6,%ymm2,%ymm5\n"
"vaddps 608(%rsi),%ymm1,%ymm1\nvfmadd231ps %ymm5,%ymm3,%ymm14\nvfmadd231ps %ymm2,%ymm4,%ymm10\nvbroadcastss 24(%r9),%ymm3\nvaddps %ymm7,%ymm1,%ymm5\nvaddps 4704(%rsi),%ymm0,%ymm4\nvmovups 9728(%rsi),%ymm2\n"
"vbroadcastss -36(%rdi),%ymm7\nvfmadd231ps %ymm4,%ymm1,%ymm11\nvbroadcastss 24(%rdi),%ymm0\nvfmadd231ps %ymm2,%ymm0,%ymm8\nvaddps %ymm6,%ymm4,%ymm1\nvfmadd231ps %ymm1,%ymm5,%ymm15\nvfmadd231ps %ymm2,%ymm3,%ymm12\n"
"vmovups 9760(%rsi),%ymm4\nvmovups 9792(%rsi),%ymm6\nvbroadcastss -100(%rdi),%ymm5\nvfmadd231ps %ymm4,%ymm0,%ymm9\nvfmadd231ps %ymm4,%ymm3,%ymm13\nvmovups 9824(%rsi),%ymm1\nvbroadcastss 28(%r9),%ymm2\n"
"vfmadd231ps %ymm6,%ymm0,%ymm10\nvfmadd231ps %ymm6,%ymm3,%ymm14\nvfmadd231ps %ymm1,%ymm3,%ymm15\nvfmadd231ps %ymm1,%ymm0,%ymm11\nvmovups 10016(%rsi),%ymm4\nvbroadcastss 28(%rdi),%ymm6\nvmovups 9984(%rsi),%ymm3\n"
"vfmadd231ps %ymm3,%ymm6,%ymm8\nvfmadd231ps %ymm3,%ymm2,%ymm12\nvbroadcastss 92(%rcx),%ymm1\nvmovups 10048(%rsi),%ymm3\nvfmadd231ps %ymm4,%ymm6,%ymm9\nvfmadd231ps %ymm3,%ymm6,%ymm10\nvfmadd231ps %ymm3,%ymm2,%ymm14\n"
"vbroadcastss 28(%rcx),%ymm3\nvmovups 10080(%rsi),%ymm0\nvfmadd231ps %ymm4,%ymm2,%ymm13\nvaddps 1824(%rsi),%ymm7,%ymm4\nvfmadd231ps %ymm0,%ymm2,%ymm15\nvfmadd231ps %ymm0,%ymm6,%ymm11\nvaddps 1792(%rsi),%ymm7,%ymm2\n"
"vaddps 5888(%rsi),%ymm5,%ymm6\nvfmadd231ps %ymm6,%ymm2,%ymm8\nvaddps %ymm3,%ymm6,%ymm0\nvaddps %ymm1,%ymm2,%ymm6\nvfmadd231ps %ymm0,%ymm6,%ymm12\nvaddps 5920(%rsi),%ymm5,%ymm2\nvfmadd231ps %ymm2,%ymm4,%ymm9\n"
"vaddps 5952(%rsi),%ymm5,%ymm6\nvaddps 1856(%rsi),%ymm7,%ymm0\nvaddps %ymm3,%ymm2,%ymm2\nvaddps %ymm1,%ymm4,%ymm4\nvfmadd231ps %ymm2,%ymm4,%ymm13\nvfmadd231ps %ymm6,%ymm0,%ymm10\nvaddps 5984(%rsi),%ymm5,%ymm4\n"
"vaddps %ymm1,%ymm0,%ymm2\nvaddps 1888(%rsi),%ymm7,%ymm5\nvaddps %ymm3,%ymm6,%ymm0\nvfmadd231ps %ymm0,%ymm2,%ymm14\nvaddps %ymm3,%ymm4,%ymm7\nvbroadcastss 64(%r9),%ymm6\nvaddps %ymm1,%ymm5,%ymm2\n"
"vmovups 12384(%rsi),%ymm0\nvbroadcastss 64(%rdi),%ymm3\nvmovups 12288(%rsi),%ymm1\nvfmadd231ps %ymm1,%ymm3,%ymm8\nvfmadd231ps %ymm4,%ymm5,%ymm11\nvfmadd231ps %ymm7,%ymm2,%ymm15\nvfmadd231ps %ymm1,%ymm6,%ymm12\n"
"vmovups 12320(%rsi),%ymm5\nvmovups 12352(%rsi),%ymm4\nvbroadcastss -28(%rdi),%ymm2\nvfmadd231ps %ymm5,%ymm3,%ymm9\nvfmadd231ps %ymm4,%ymm6,%ymm14\nvbroadcastss 68(%r9),%ymm7\nvmovups 12544(%rsi),%ymm1\n"
"vfmadd231ps %ymm5,%ymm6,%ymm13\nvfmadd231ps %ymm0,%ymm3,%ymm11\nvfmadd231ps %ymm0,%ymm6,%ymm15\nvfmadd231ps %ymm4,%ymm3,%ymm10\nvbroadcastss 68(%rdi),%ymm6\nvbroadcastss -92(%rdi),%ymm0\n"
"vfmadd231ps %ymm1,%ymm7,%ymm12\nvfmadd231ps %ymm1,%ymm6,%ymm8\nvmovups 12576(%rsi),%ymm3\nvbroadcastss 100(%rcx),%ymm4\nvmovups 12608(%rsi),%ymm1\nvfmadd231ps %ymm1,%ymm7,%ymm14\nvfmadd231ps %ymm1,%ymm6,%ymm10\n"
"vfmadd231ps %ymm3,%ymm7,%ymm13\nvfmadd231ps %ymm3,%ymm6,%ymm9\nvaddps 6400(%rsi),%ymm0,%ymm1\nvbroadcastss 36(%rcx),%ymm3\nvmovups 12640(%rsi),%ymm5\nvfmadd231ps %ymm5,%ymm7,%ymm15\nvfmadd231ps %ymm5,%ymm6,%ymm11\n"
"vaddps 2304(%rsi),%ymm2,%ymm7\nvaddps %ymm4,%ymm7,%ymm6\nvfmadd231ps %ymm1,%ymm7,%ymm8\nvaddps 2336(%rsi),%ymm2,%ymm5\nvaddps %ymm3,%ymm1,%ymm7\nvfmadd231ps %ymm7,%ymm6,%ymm12\nvaddps 6432(%rsi),%ymm0,%ymm1\n"
"vfmadd231ps %ymm1,%ymm5,%ymm9\nvaddps %ymm4,%ymm5,%ymm6\nvaddps %ymm3,%ymm1,%ymm7\nvaddps 6464(%rsi),%ymm0,%ymm5\nvaddps 2368(%rsi),%ymm2,%ymm1\nvfmadd231ps %ymm7,%ymm6,%ymm13\nvaddps %ymm3,%ymm5,%ymm6\n"
"vaddps %ymm4,%ymm1,%ymm7\nvfmadd231ps %ymm5,%ymm1,%ymm10\nvfmadd231ps %ymm6,%ymm7,%ymm14\nvaddps 6496(%rsi),%ymm0,%ymm1\nvaddps 2400(%rsi),%ymm2,%ymm5\nvbroadcastss -96(%rdi),%ymm7\nvbroadcastss 72(%rdi),%ymm6\n"
"vaddps %ymm3,%ymm1,%ymm0\nvaddps %ymm4,%ymm5,%ymm2\nvmovups 12800(%rsi),%ymm3\nvbroadcastss 72(%r9),%ymm4\nvfmadd231ps %ymm3,%ymm6,%ymm8\nvfmadd231ps %ymm3,%ymm4,%ymm12\nvmovups 12832(%rsi),%ymm3\n"
"vfmadd231ps %ymm1,%ymm5,%ymm11\nvfmadd231ps %ymm0,%ymm2,%ymm15\nvmovups 12864(%rsi),%ymm5\nvbroadcastss -32(%rdi),%ymm1\nvfmadd231ps %ymm3,%ymm6,%ymm9\nvfmadd231ps %ymm3,%ymm4,%ymm13\nvmovups 12896(%rsi),%ymm2\n"
"vmovups 13056(%rsi),%ymm0\nvfmadd231ps %ymm5,%ymm4,%ymm14\nvfmadd231ps %ymm2,%ymm6,%ymm11\nvfmadd231ps %ymm2,%ymm4,%ymm15\nvfmadd231ps %ymm5,%ymm6,%ymm10\nvmovups 13088(%rsi),%ymm3\nvbroadcastss 76(%r9),%ymm4\n"
"vbroadcastss 76(%rdi),%ymm2\nvfmadd231ps %ymm0,%ymm2,%ymm8\nvfmadd231ps %ymm0,%ymm4,%ymm12\nvbroadcastss 96(%rcx),%ymm5\nvfmadd231ps %ymm3,%ymm4,%ymm13\nvfmadd231ps %ymm3,%ymm2,%ymm9\nvmovups 13120(%rsi),%ymm0\n"
"vfmadd231ps %ymm0,%ymm2,%ymm10\nvfmadd231ps %ymm0,%ymm4,%ymm14\nvaddps 2048(%rsi),%ymm1,%ymm3\nvmovups 13152(%rsi),%ymm0\nvbroadcastss 32(%rcx),%ymm6\nvfmadd231ps %ymm0,%ymm4,%ymm15\nvfmadd231ps %ymm0,%ymm2,%ymm11\n"
"vaddps 6144(%rsi),%ymm7,%ymm4\nvaddps %ymm5,%ymm3,%ymm2\nvfmadd231ps %ymm4,%ymm3,%ymm8\nvaddps %ymm6,%ymm4,%ymm0\nvaddps 2080(%rsi),%ymm1,%ymm3\nvfmadd231ps %ymm0,%ymm2,%ymm12\nvaddps 6176(%rsi),%ymm7,%ymm4\n"
"vfmadd231ps %ymm4,%ymm3,%ymm9\nvaddps %ymm6,%ymm4,%ymm2\nvaddps 2112(%rsi),%ymm1,%ymm0\nvaddps 6208(%rsi),%ymm7,%ymm4\nvaddps %ymm5,%ymm3,%ymm3\nvfmadd231ps %ymm2,%ymm3,%ymm13\nvaddps %ymm5,%ymm0,%ymm3\n"
"vfmadd231ps %ymm4,%ymm0,%ymm10\nvaddps %ymm6,%ymm4,%ymm2\nvaddps 6240(%rsi),%ymm7,%ymm0\nvfmadd231ps %ymm2,%ymm3,%ymm14\nvaddps 2144(%rsi),%ymm1,%ymm4\nvmovups 13312(%rsi),%ymm7\nvmovups 13344(%rsi),%ymm3\n"
"vbroadcastss 80(%r9),%ymm2\nvaddps %ymm6,%ymm0,%ymm1\nvaddps %ymm5,%ymm4,%ymm6\nvbroadcastss 80(%rdi),%ymm5\nvfmadd231ps %ymm7,%ymm5,%ymm8\nvfmadd231ps %ymm7,%ymm2,%ymm12\nvfmadd231ps %ymm0,%ymm4,%ymm11\n"
"vfmadd231ps %ymm1,%ymm6,%ymm15\nvfmadd231ps %ymm3,%ymm5,%ymm9\nvfmadd231ps %ymm3,%ymm2,%ymm13\nvmovups 13376(%rsi),%ymm4\nvmovups 13568(%rsi),%ymm0\nvbroadcastss 84(%rdi),%ymm6\nvmovups 13408(%rsi),%ymm1\n"
"vfmadd231ps %ymm4,%ymm5,%ymm10\nvfmadd231ps %ymm4,%ymm2,%ymm14\nvfmadd231ps %ymm1,%ymm2,%ymm15\nvfmadd231ps %ymm1,%ymm5,%ymm11\nvbroadcastss 84(%r9),%ymm3\nvmovups 13600(%rsi),%ymm4\nvfmadd231ps %ymm0,%ymm6,%ymm8\n"
"vbroadcastss -108(%rdi),%ymm2\nvfmadd231ps %ymm4,%ymm3,%ymm13\nvfmadd231ps %ymm0,%ymm3,%ymm12\nvbroadcastss -44(%rdi),%ymm5\nvfmadd231ps %ymm4,%ymm6,%ymm9\nvmovups 13632(%rsi),%ymm0\nvbroadcastss 84(%rcx),%ymm4\n"
"vfmadd231ps %ymm0,%ymm6,%ymm10\nvfmadd231ps %ymm0,%ymm3,%ymm14\nvaddps 1280(%rsi),%ymm5,%ymm1\nvmovups 13664(%rsi),%ymm0\nvbroadcastss 20(%rcx),%ymm7\nvfmadd231ps %ymm0,%ymm3,%ymm15\nvfmadd231ps %ymm0,%ymm6,%ymm11\n"
"vaddps 5376(%rsi),%ymm2,%ymm3\nvaddps %ymm7,%ymm3,%ymm6\nvfmadd231ps %ymm3,%ymm1,%ymm8\nvaddps 1312(%rsi),%ymm5,%ymm0\nvaddps %ymm4,%ymm1,%ymm3\nvfmadd231ps %ymm6,%ymm3,%ymm12\nvaddps 5408(%rsi),%ymm2,%ymm1\n"
"vaddps %ymm7,%ymm1,%ymm3\nvaddps 5440(%rsi),%ymm2,%ymm6\nvfmadd231ps %ymm1,%ymm0,%ymm9\nvaddps %ymm4,%ymm0,%ymm1\nvaddps 1344(%rsi),%ymm5,%ymm0\nvfmadd231ps %ymm6,%ymm0,%ymm10\nvaddps 5472(%rsi),%ymm2,%ymm2\n"
"vfmadd231ps %ymm3,%ymm1,%ymm13\nvaddps %ymm4,%ymm0,%ymm1\nvaddps %ymm7,%ymm6,%ymm3\nvfmadd231ps %ymm3,%ymm1,%ymm14\nvaddps 1376(%rsi),%ymm5,%ymm0\nvaddps %ymm7,%ymm2,%ymm6\nvbroadcastss 88(%r9),%ymm1\n"
"vaddps %ymm4,%ymm0,%ymm3\nvmovups 13824(%rsi),%ymm5\nvmovups 14080(%rsi),%ymm7\nvbroadcastss 88(%rdi),%ymm4\nvfmadd231ps %ymm5,%ymm4,%ymm8\nvfmadd231ps %ymm5,%ymm1,%ymm12\nvfmadd231ps %ymm6,%ymm3,%ymm15\n"
"vfmadd231ps %ymm2,%ymm0,%ymm11\nvmovups 13856(%rsi),%ymm5\nvmovups 13888(%rsi),%ymm3\nvbroadcastss -64(%rdi),%ymm6\nvmovups 13920(%rsi),%ymm0\nvfmadd231ps %ymm5,%ymm1,%ymm13\nvfmadd231ps %ymm5,%ymm4,%ymm9\n"
"vbroadcastss 92(%r9),%ymm2\nvfmadd231ps %ymm3,%ymm4,%ymm10\nvfmadd231ps %ymm3,%ymm1,%ymm14\nvfmadd231ps %ymm0,%ymm1,%ymm15\nvfmadd231ps %ymm0,%ymm4,%ymm11\nvmovups 14112(%rsi),%ymm5\nvfmadd231ps %ymm7,%ymm2,%ymm12\n"
"vbroadcastss 92(%rdi),%ymm3\nvfmadd231ps %ymm5,%ymm2,%ymm13\nvbroadcastss -128(%rdi),%ymm4\nvbroadcastss 64(%rcx),%ymm0\nvmovups 14144(%rsi),%ymm1\nvfmadd231ps %ymm7,%ymm3,%ymm8\nvfmadd231ps %ymm1,%ymm2,%ymm14\n"
"vfmadd231ps %ymm1,%ymm3,%ymm10\nvfmadd231ps %ymm5,%ymm3,%ymm9\nvaddps 4096(%rsi),%ymm4,%ymm1\nvmovups 14176(%rsi),%ymm5\nvfmadd231ps %ymm5,%ymm3,%ymm11\nvfmadd231ps %ymm5,%ymm2,%ymm15\nvbroadcastss 0(%rcx),%ymm3\n"
"vaddps 0(%rsi),%ymm6,%ymm2\nvaddps %ymm3,%ymm1,%ymm5\nvfmadd231ps %ymm1,%ymm2,%ymm8\nvaddps 32(%rsi),%ymm6,%ymm7\nvaddps %ymm0,%ymm2,%ymm1\nvfmadd231ps %ymm5,%ymm1,%ymm12\nvaddps 4128(%rsi),%ymm4,%ymm2\n"
"vaddps %ymm0,%ymm7,%ymm1\nvaddps %ymm3,%ymm2,%ymm5\nvfmadd231ps %ymm2,%ymm7,%ymm9\nvfmadd231ps %ymm5,%ymm1,%ymm13\nvaddps 64(%rsi),%ymm6,%ymm7\nvaddps 4160(%rsi),%ymm4,%ymm2\nvaddps 96(%rsi),%ymm6,%ymm1\n"
"vaddps %ymm3,%ymm2,%ymm5\nvaddps %ymm0,%ymm7,%ymm6\nvfmadd231ps %ymm2,%ymm7,%ymm10\nvfmadd231ps %ymm5,%ymm6,%ymm14\nvaddps 4192(%rsi),%ymm4,%ymm7\nvmovups 10240(%rsi),%ymm2\nvaddps %ymm3,%ymm7,%ymm6\n"
"vmovups 10272(%rsi),%ymm5\nvbroadcastss 32(%r9),%ymm4\nvaddps %ymm0,%ymm1,%ymm3\nvbroadcastss 32(%rdi),%ymm0\nvfmadd231ps %ymm6,%ymm3,%ymm15\nvfmadd231ps %ymm7,%ymm1,%ymm11\nvbroadcastss -24(%rdi),%ymm3\n"
"vfmadd231ps %ymm2,%ymm4,%ymm12\nvfmadd231ps %ymm2,%ymm0,%ymm8\nvbroadcastss 36(%rdi),%ymm6\nvfmadd231ps %ymm5,%ymm0,%ymm9\nvfmadd231ps %ymm5,%ymm4,%ymm13\nvmovups 10336(%rsi),%ymm1\nvbroadcastss 36(%r9),%ymm7\n"
"vmovups 10304(%rsi),%ymm2\nvfmadd231ps %ymm2,%ymm0,%ymm10\nvfmadd231ps %ymm2,%ymm4,%ymm14\nvmovups 10528(%rsi),%ymm5\nvfmadd231ps %ymm1,%ymm0,%ymm11\nvfmadd231ps %ymm1,%ymm4,%ymm15\nvmovups 10496(%rsi),%ymm2\n"
"vfmadd231ps %ymm2,%ymm6,%ymm8\nvfmadd231ps %ymm2,%ymm7,%ymm12\nvbroadcastss -88(%rdi),%ymm4\nvfmadd231ps %ymm5,%ymm7,%ymm13\nvfmadd231ps %ymm5,%ymm6,%ymm9\nvmovups 10560(%rsi),%ymm1\nvbroadcastss 104(%rcx),%ymm2\n"
"vfmadd231ps %ymm1,%ymm6,%ymm10\nvfmadd231ps %ymm1,%ymm7,%ymm14\nvaddps 2560(%rsi),%ymm3,%ymm0\nvbroadcastss 40(%rcx),%ymm1\nvmovups 10592(%rsi),%ymm5\nvfmadd231ps %ymm5,%ymm7,%ymm15\nvfmadd231ps %ymm5,%ymm6,%ymm11\n"
"vaddps 2592(%rsi),%ymm3,%ymm6\nvaddps 6656(%rsi),%ymm4,%ymm7\nvfmadd231ps %ymm7,%ymm0,%ymm8\nvaddps %ymm1,%ymm7,%ymm5\nvaddps %ymm2,%ymm0,%ymm7\nvfmadd231ps %ymm5,%ymm7,%ymm12\nvaddps 6688(%rsi),%ymm4,%ymm0\n"
"vfmadd231ps %ymm0,%ymm6,%ymm9\nvaddps %ymm2,%ymm6,%ymm7\nvaddps %ymm1,%ymm0,%ymm5\nvfmadd231ps %ymm5,%ymm7,%ymm13\nvaddps 6720(%rsi),%ymm4,%ymm6\nvaddps 2624(%rsi),%ymm3,%ymm0\nvaddps %ymm2,%ymm0,%ymm7\n"
"vfmadd231ps %ymm6,%ymm0,%ymm10\nvaddps %ymm1,%ymm6,%ymm5\nvaddps 2656(%rsi),%ymm3,%ymm0\nvfmadd231ps %ymm5,%ymm7,%ymm14\nvaddps 6752(%rsi),%ymm4,%ymm6\nvaddps %ymm1,%ymm6,%ymm3\nvbroadcastss 40(%r9),%ymm7\n"
"vbroadcastss -20(%rdi),%ymm5\nvaddps %ymm2,%ymm0,%ymm4\nvmovups 10752(%rsi),%ymm1\nvbroadcastss 40(%rdi),%ymm2\nvfmadd231ps %ymm1,%ymm2,%ymm8\nvfmadd231ps %ymm1,%ymm7,%ymm12\nvfmadd231ps %ymm3,%ymm4,%ymm15\n"
"vfmadd231ps %ymm6,%ymm0,%ymm11\nvmovups 11040(%rsi),%ymm1\nvmovups 10848(%rsi),%ymm4\nvbroadcastss -84(%rdi),%ymm3\nvmovups 10784(%rsi),%ymm0\nvfmadd231ps %ymm0,%ymm2,%ymm9\nvfmadd231ps %ymm0,%ymm7,%ymm13\n"
"vmovups 10816(%rsi),%ymm6\nvmovups 11072(%rsi),%ymm0\nvfmadd231ps %ymm6,%ymm2,%ymm10\nvfmadd231ps %ymm6,%ymm7,%ymm14\nvfmadd231ps %ymm4,%ymm2,%ymm11\nvfmadd231ps %ymm4,%ymm7,%ymm15\nvmovups 11008(%rsi),%ymm6\n"
"vbroadcastss 44(%r9),%ymm2\nvfmadd231ps %ymm6,%ymm2,%ymm12\nvfmadd231ps %ymm1,%ymm2,%ymm13\nvbroadcastss 108(%rcx),%ymm4\nvbroadcastss 44(%rdi),%ymm7\nvfmadd231ps %ymm0,%ymm2,%ymm14\nvfmadd231ps %ymm0,%ymm7,%ymm10\n"
"vfmadd231ps %ymm6,%ymm7,%ymm8\nvfmadd231ps %ymm1,%ymm7,%ymm9\nvbroadcastss 44(%rcx),%ymm6\nvaddps 6912(%rsi),%ymm3,%ymm1\nvmovups 11104(%rsi),%ymm0\nvfmadd231ps %ymm0,%ymm2,%ymm15\nvfmadd231ps %ymm0,%ymm7,%ymm11\n"
"vaddps 2816(%rsi),%ymm5,%ymm2\nvaddps %ymm4,%ymm2,%ymm7\nvfmadd231ps %ymm1,%ymm2,%ymm8\nvaddps %ymm6,%ymm1,%ymm0\nvaddps 2848(%rsi),%ymm5,%ymm2\nvfmadd231ps %ymm0,%ymm7,%ymm12\nvaddps 6944(%rsi),%ymm3,%ymm1\n"
"vaddps %ymm4,%ymm2,%ymm7\nvaddps 6976(%rsi),%ymm3,%ymm0\nvfmadd231ps %ymm1,%ymm2,%ymm9\nvaddps %ymm6,%ymm1,%ymm2\nvaddps 2880(%rsi),%ymm5,%ymm1\nvfmadd231ps %ymm2,%ymm7,%ymm13\nvaddps 7008(%rsi),%ymm3,%ymm7\n"
"vaddps 2912(%rsi),%ymm5,%ymm2\nvaddps %ymm6,%ymm0,%ymm5\nvaddps %ymm4,%ymm1,%ymm3\nvfmadd231ps %ymm0,%ymm1,%ymm10\nvfmadd231ps %ymm5,%ymm3,%ymm14\nvmovups 11264(%rsi),%ymm1\nvbroadcastss 48(%rdi),%ymm0\n"
"vbroadcastss -116(%rdi),%ymm3\nvaddps %ymm6,%ymm7,%ymm5\nvaddps %ymm4,%ymm2,%ymm4\nvbroadcastss 48(%r9),%ymm6\nvfmadd231ps %ymm1,%ymm0,%ymm8\nvfmadd231ps %ymm1,%ymm6,%ymm12\nvfmadd231ps %ymm5,%ymm4,%ymm15\n"
"vfmadd231ps %ymm7,%ymm2,%ymm11\nvbroadcastss 52(%rdi),%ymm1\nvbroadcastss -52(%rdi),%ymm2\nvmovups 11328(%rsi),%ymm5\nvmovups 11360(%rsi),%ymm4\nvfmadd231ps %ymm5,%ymm6,%ymm14\nvfmadd231ps %ymm5,%ymm0,%ymm10\n"
"vmovups 11296(%rsi),%ymm7\nvbroadcastss 52(%r9),%ymm5\nvfmadd231ps %ymm4,%ymm0,%ymm11\nvfmadd231ps %ymm4,%ymm6,%ymm15\nvfmadd231ps %ymm7,%ymm0,%ymm9\nvfmadd231ps %ymm7,%ymm6,%ymm13\nvmovups 11552(%rsi),%ymm0\n"
"vmovups 11520(%rsi),%ymm4\nvfmadd231ps %ymm4,%ymm5,%ymm12\nvfmadd231ps %ymm4,%ymm1,%ymm8\nvbroadcastss 76(%rcx),%ymm7\nvmovups 11584(%rsi),%ymm4\nvfmadd231ps %ymm4,%ymm5,%ymm14\nvfmadd231ps %ymm0,%ymm1,%ymm9\n"
"vfmadd231ps %ymm4,%ymm1,%ymm10\nvfmadd231ps %ymm0,%ymm5,%ymm13\nvaddps 4864(%rsi),%ymm3,%ymm0\nvbroadcastss 12(%rcx),%ymm4\nvmovups 11616(%rsi),%ymm6\nvfmadd231ps %ymm6,%ymm5,%ymm15\nvfmadd231ps %ymm6,%ymm1,%ymm11\n"
"vaddps 768(%rsi),%ymm2,%ymm5\nvaddps %ymm7,%ymm5,%ymm1\nvfmadd231ps %ymm0,%ymm5,%ymm8\nvaddps 800(%rsi),%ymm2,%ymm6\nvaddps %ymm4,%ymm0,%ymm5\nvfmadd231ps %ymm5,%ymm1,%ymm12\nvaddps 4896(%rsi),%ymm3,%ymm0\n"
"vfmadd231ps %ymm0,%ymm6,%ymm9\nvaddps %ymm7,%ymm6,%ymm1\nvaddps %ymm4,%ymm0,%ymm5\nvaddps 4928(%rsi),%ymm3,%ymm6\nvaddps 832(%rsi),%ymm2,%ymm0\nvfmadd231ps %ymm5,%ymm1,%ymm13\nvaddps 4960(%rsi),%ymm3,%ymm1\n"
"vaddps %ymm4,%ymm1,%ymm3\nvaddps %ymm4,%ymm6,%ymm5\nvaddps 864(%rsi),%ymm2,%ymm4\nvaddps %ymm7,%ymm4,%ymm2\nvaddps %ymm7,%ymm0,%ymm7\nvfmadd231ps %ymm6,%ymm0,%ymm10\nvmovups 11776(%rsi),%ymm0\n"
"vmovups 11808(%rsi),%ymm6\nvfmadd231ps %ymm5,%ymm7,%ymm14\nvbroadcastss 56(%rdi),%ymm7\nvbroadcastss 56(%r9),%ymm5\nvfmadd231ps %ymm0,%ymm7,%ymm8\nvfmadd231ps %ymm1,%ymm4,%ymm11\nvfmadd231ps %ymm3,%ymm2,%ymm15\n"
"vfmadd231ps %ymm0,%ymm5,%ymm12\nvfmadd231ps %ymm6,%ymm5,%ymm13\nvfmadd231ps %ymm6,%ymm7,%ymm9\nvbroadcastss 60(%rdi),%ymm1\nvmovups 11840(%rsi),%ymm3\nvmovups 12064(%rsi),%ymm2\nvmovups 11872(%rsi),%ymm0\n"
"vfmadd231ps %ymm3,%ymm7,%ymm10\nvfmadd231ps %ymm0,%ymm7,%ymm11\nvfmadd231ps %ymm0,%ymm5,%ymm15\nvfmadd231ps %ymm3,%ymm5,%ymm14\nvbroadcastss -48(%rdi),%ymm6\nvfmadd231ps %ymm2,%ymm1,%ymm9\nvbroadcastss 60(%r9),%ymm7\n"
"vmovups 12096(%rsi),%ymm0\nvfmadd231ps %ymm0,%ymm1,%ymm10\nvfmadd231ps %ymm0,%ymm7,%ymm14\nvfmadd231ps %ymm2,%ymm7,%ymm13\nvbroadcastss -112(%rdi),%ymm5\nvmovups 12032(%rsi),%ymm3\nvbroadcastss 80(%rcx),%ymm0\n"
"vfmadd231ps %ymm3,%ymm7,%ymm12\nvfmadd231ps %ymm3,%ymm1,%ymm8\nvaddps 1024(%rsi),%ymm6,%ymm4\nvbroadcastss 16(%rcx),%ymm3\nvmovups 12128(%rsi),%ymm2\nvfmadd231ps %ymm2,%ymm7,%ymm15\nvfmadd231ps %ymm2,%ymm1,%ymm11\n"
"vaddps 5120(%rsi),%ymm5,%ymm7\nvaddps %ymm0,%ymm4,%ymm1\nvfmadd231ps %ymm7,%ymm4,%ymm8\nvaddps 5152(%rsi),%ymm5,%ymm2\nvaddps %ymm3,%ymm7,%ymm4\nvfmadd231ps %ymm4,%ymm1,%ymm12\nvaddps 1056(%rsi),%ymm6,%ymm7\n"
"vaddps %ymm3,%ymm2,%ymm1\nvaddps %ymm0,%ymm7,%ymm4\nvfmadd231ps %ymm2,%ymm7,%ymm9\nvfmadd231ps %ymm1,%ymm4,%ymm13\nvaddps 5184(%rsi),%ymm5,%ymm7\nvaddps 1088(%rsi),%ymm6,%ymm2\nvaddps 1120(%rsi),%ymm6,%ymm4\n"
"vaddps %ymm0,%ymm2,%ymm1\nvaddps %ymm3,%ymm7,%ymm6\nvaddps 5216(%rsi),%ymm5,%ymm5\nvfmadd231ps %ymm6,%ymm1,%ymm14\nvaddps %ymm3,%ymm5,%ymm1\nvaddps %ymm0,%ymm4,%ymm6\nvmovups 14368(%rsi),%ymm0\n"
"vmovups 14336(%rsi),%ymm3\nvfmadd231ps %ymm7,%ymm2,%ymm10\nvbroadcastss 96(%rdi),%ymm2\nvmovups 14400(%rsi),%ymm7\nvfmadd231ps %ymm3,%ymm2,%ymm8\nvfmadd231ps %ymm5,%ymm4,%ymm11\nvfmadd231ps %ymm1,%ymm6,%ymm15\n"
"vfmadd231ps %ymm0,%ymm2,%ymm9\nvmovups 14624(%rsi),%ymm4\nvbroadcastss 96(%r9),%ymm5\nvmovups 14432(%rsi),%ymm6\nvfmadd231ps %ymm3,%ymm5,%ymm12\nvfmadd231ps %ymm0,%ymm5,%ymm13\nvbroadcastss -16(%rdi),%ymm1\n"
"vbroadcastss 100(%rdi),%ymm3\nvfmadd231ps %ymm7,%ymm5,%ymm14\nvfmadd231ps %ymm7,%ymm2,%ymm10\nvfmadd231ps %ymm6,%ymm5,%ymm15\nvfmadd231ps %ymm6,%ymm2,%ymm11\nvbroadcastss 112(%rcx),%ymm7\nvbroadcastss 100(%r9),%ymm5\n"
"vfmadd231ps %ymm4,%ymm3,%ymm9\nvmovups 14592(%rsi),%ymm2\nvbroadcastss -80(%rdi),%ymm6\nvfmadd231ps %ymm2,%ymm3,%ymm8\nvmovups 14656(%rsi),%ymm0\nvfmadd231ps %ymm4,%ymm5,%ymm13\nvfmadd231ps %ymm0,%ymm5,%ymm14\n"
"vfmadd231ps %ymm0,%ymm3,%ymm10\nvfmadd231ps %ymm2,%ymm5,%ymm12\nvaddps 7168(%rsi),%ymm6,%ymm0\nvmovups 14688(%rsi),%ymm2\nvbroadcastss 48(%rcx),%ymm4\nvfmadd231ps %ymm2,%ymm5,%ymm15\nvfmadd231ps %ymm2,%ymm3,%ymm11\n"
"vaddps 3072(%rsi),%ymm1,%ymm5\nvaddps 7200(%rsi),%ymm6,%ymm3\nvfmadd231ps %ymm0,%ymm5,%ymm8\nvaddps %ymm4,%ymm0,%ymm2\nvaddps %ymm7,%ymm5,%ymm0\nvfmadd231ps %ymm2,%ymm0,%ymm12\nvaddps 7232(%rsi),%ymm6,%ymm5\n"
"vaddps 3104(%rsi),%ymm1,%ymm0\nvaddps 3136(%rsi),%ymm1,%ymm2\nvfmadd231ps %ymm3,%ymm0,%ymm9\nvaddps %ymm7,%ymm0,%ymm0\nvaddps %ymm4,%ymm3,%ymm3\nvfmadd231ps %ymm3,%ymm0,%ymm13\nvfmadd231ps %ymm5,%ymm2,%ymm10\n"
"vaddps 7264(%rsi),%ymm6,%ymm0\nvaddps 3168(%rsi),%ymm1,%ymm3\nvaddps %ymm7,%ymm2,%ymm6\nvaddps %ymm4,%ymm5,%ymm1\nvfmadd231ps %ymm1,%ymm6,%ymm14\nvmovups 14848(%rsi),%ymm2\nvbroadcastss -76(%rdi),%ymm5\n"
"vaddps %ymm7,%ymm3,%ymm6\nvaddps %ymm4,%ymm0,%ymm1\nvbroadcastss 104(%r9),%ymm7\nvbroadcastss 104(%rdi),%ymm4\nvfmadd231ps %ymm2,%ymm4,%ymm8\nvfmadd231ps %ymm2,%ymm7,%ymm12\nvfmadd231ps %ymm0,%ymm3,%ymm11\n"
"vfmadd231ps %ymm1,%ymm6,%ymm15\nvmovups 14912(%rsi),%ymm3\nvmovups 14944(%rsi),%ymm0\nvmovups 14880(%rsi),%ymm6\nvfmadd231ps %ymm3,%ymm7,%ymm14\nvfmadd231ps %ymm6,%ymm4,%ymm9\nvbroadcastss 52(%rcx),%ymm1\n"
"vfmadd231ps %ymm3,%ymm4,%ymm10\nvmovups 15136(%rsi),%ymm3\nvfmadd231ps %ymm0,%ymm4,%ymm11\nvfmadd231ps %ymm0,%ymm7,%ymm15\nvbroadcastss 108(%rdi),%ymm4\nvfmadd231ps %ymm6,%ymm7,%ymm13\nvmovups 15104(%rsi),%ymm0\n"
"vfmadd231ps %ymm0,%ymm4,%ymm8\nvbroadcastss 108(%r9),%ymm7\nvfmadd231ps %ymm3,%ymm7,%ymm13\nvfmadd231ps %ymm0,%ymm7,%ymm12\nvmovups 15168(%rsi),%ymm6\nvfmadd231ps %ymm6,%ymm7,%ymm14\nvbroadcastss -12(%rdi),%ymm0\n"
"vfmadd231ps %ymm3,%ymm4,%ymm9\nvbroadcastss 116(%rcx),%ymm3\nvaddps 3328(%rsi),%ymm0,%ymm2\nvfmadd231ps %ymm6,%ymm4,%ymm10\nvmovups 15200(%rsi),%ymm6\nvfmadd231ps %ymm6,%ymm7,%ymm15\nvfmadd231ps %ymm6,%ymm4,%ymm11\n"
"vaddps 7424(%rsi),%ymm5,%ymm7\nvaddps 3360(%rsi),%ymm0,%ymm4\nvfmadd231ps %ymm2,%ymm7,%ymm8\nvaddps %ymm1,%ymm7,%ymm6\nvaddps %ymm3,%ymm2,%ymm7\nvfmadd231ps %ymm7,%ymm6,%ymm12\nvaddps 7456(%rsi),%ymm5,%ymm2\n"
"vaddps %ymm1,%ymm2,%ymm6\nvaddps 3392(%rsi),%ymm0,%ymm7\nvfmadd231ps %ymm4,%ymm2,%ymm9\nvaddps %ymm3,%ymm4,%ymm2\nvaddps 7488(%rsi),%ymm5,%ymm4\nvfmadd231ps %ymm2,%ymm6,%ymm13\nvaddps 7520(%rsi),%ymm5,%ymm6\n"
"vfmadd231ps %ymm7,%ymm4,%ymm10\nvaddps %ymm1,%ymm4,%ymm2\nvaddps 3424(%rsi),%ymm0,%ymm5\nvaddps %ymm3,%ymm7,%ymm4\nvaddps %ymm3,%ymm5,%ymm0\nvfmadd231ps %ymm5,%ymm6,%ymm11\nvbroadcastss 112(%r9),%ymm7\n"
"vmovups 15360(%rsi),%ymm3\nvmovups 15616(%rsi),%ymm5\nvaddps %ymm1,%ymm6,%ymm6\nvbroadcastss 112(%rdi),%ymm1\nvfmadd231ps %ymm3,%ymm1,%ymm8\nvfmadd231ps %ymm4,%ymm2,%ymm14\nvmovups 15392(%rsi),%ymm2\n"
"vfmadd231ps %ymm3,%ymm7,%ymm12\nvfmadd231ps %ymm0,%ymm6,%ymm15\nvfmadd231ps %ymm2,%ymm7,%ymm13\nvmovups 15680(%rsi),%ymm4\nvmovups 15424(%rsi),%ymm3\nvfmadd231ps %ymm2,%ymm1,%ymm9\nvmovups 15648(%rsi),%ymm0\n"
"vfmadd231ps %ymm3,%ymm1,%ymm10\nvfmadd231ps %ymm3,%ymm7,%ymm14\nvmovups 15456(%rsi),%ymm2\nvbroadcastss 116(%rdi),%ymm3\nvfmadd231ps %ymm2,%ymm7,%ymm15\nvfmadd231ps %ymm2,%ymm1,%ymm11\nvfmadd231ps %ymm5,%ymm3,%ymm8\n"
"vbroadcastss 116(%r9),%ymm7\nvbroadcastss -60(%rdi),%ymm1\nvfmadd231ps %ymm5,%ymm7,%ymm12\nvbroadcastss 68(%rcx),%ymm2\nvbroadcastss -124(%rdi),%ymm5\nvfmadd231ps %ymm4,%ymm7,%ymm14\nvfmadd231ps %ymm4,%ymm3,%ymm10\n"
"vfmadd231ps %ymm0,%ymm3,%ymm9\nvfmadd231ps %ymm0,%ymm7,%ymm13\nvbroadcastss 4(%rcx),%ymm4\nvmovups 15712(%rsi),%ymm0\nvfmadd231ps %ymm0,%ymm3,%ymm11\nvaddps 4384(%rsi),%ymm5,%ymm6\nvaddps 4352(%rsi),%ymm5,%ymm3\n"
"vfmadd231ps %ymm0,%ymm7,%ymm15\nvaddps 256(%rsi),%ymm1,%ymm7\nvfmadd231ps %ymm3,%ymm7,%ymm8\nvaddps %ymm2,%ymm7,%ymm0\nvaddps 288(%rsi),%ymm1,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm9\nvaddps %ymm4,%ymm6,%ymm6\n"
"vaddps %ymm2,%ymm7,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm13\nvaddps 4416(%rsi),%ymm5,%ymm7\nvaddps %ymm4,%ymm3,%ymm6\nvfmadd231ps %ymm6,%ymm0,%ymm12\nvaddps 320(%rsi),%ymm1,%ymm3\nvaddps 4448(%rsi),%ymm5,%ymm0\n"
"vaddps %ymm4,%ymm7,%ymm6\nvaddps %ymm2,%ymm3,%ymm5\nvaddps 352(%rsi),%ymm1,%ymm1\nvfmadd231ps %ymm6,%ymm5,%ymm14\nvbroadcastss 120(%rdi),%ymm5\nvaddps %ymm2,%ymm1,%ymm2\nvaddps %ymm4,%ymm0,%ymm6\n"
"vbroadcastss 120(%r9),%ymm4\nvfmadd231ps %ymm6,%ymm2,%ymm15\nvfmadd231ps %ymm0,%ymm1,%ymm11\nvmovups 15872(%rsi),%ymm0\nvfmadd231ps %ymm0,%ymm4,%ymm12\nvfmadd231ps %ymm7,%ymm3,%ymm10\nvmovups 15904(%rsi),%ymm7\n"
"vbroadcastss 124(%r9),%ymm1\nvfmadd231ps %ymm7,%ymm4,%ymm13\nvfmadd231ps %ymm0,%ymm5,%ymm8\nvmovups 15968(%rsi),%ymm0\nvfmadd231ps %ymm7,%ymm5,%ymm9\nvmovups 15936(%rsi),%ymm2\nvfmadd231ps %ymm2,%ymm4,%ymm14\n"
"vfmadd231ps %ymm2,%ymm5,%ymm10\nvfmadd231ps %ymm0,%ymm4,%ymm15\nvbroadcastss 124(%rdi),%ymm6\nvmovups 16128(%rsi),%ymm3\nvfmadd231ps %ymm3,%ymm1,%ymm12\nvmovups 16160(%rsi),%ymm7\nvfmadd231ps %ymm7,%ymm1,%ymm13\n"
"vfmadd231ps %ymm3,%ymm6,%ymm8\nvmovups 16192(%rsi),%ymm4\n\\st %ymm12,256(%rdx)\nvfmadd231ps %ymm4,%ymm6,%ymm10\nvfmadd231ps %ymm4,%ymm1,%ymm14\nvfmadd231ps %ymm0,%ymm5,%ymm11\n\\st %ymm8,0(%rdx)\n"
"vfmadd231ps %ymm7,%ymm6,%ymm9\n\\st %ymm13,288(%rdx)\nvmovups 16224(%rsi),%ymm2\nvfmadd231ps %ymm2,%ymm1,%ymm15\nvfmadd231ps %ymm2,%ymm6,%ymm11\n\\st %ymm9,32(%rdx)\n\\st %ymm15,352(%rdx)\n\\st %ymm11,96(%rdx)\n"
"\\st %ymm10,64(%rdx)\n\\st %ymm14,320(%rdx)\nsubq $512,%rdx\nsubq $512,%rdi\nsubq $512,%r9\nsubq $128,%rcx\nsubq $8,%r10\ndecl %eax\njnz 1b\ndecl %r11d\njz 8f\naddq $16384,%rdi\naddq $16384,%r9\naddq $16256,%rdx\n"
"addq $4096,%rcx\naddq $256,%r10\nsubq $128,%rsi\nsubq $128,%r8\njmp 5b\n8:\n.if \\nt\nsfence\n.endif\nvzeroupper\nret\n.endm\n.pushsection .bss.wsdraw,\"aw\",@nobits\n.p2align 12\nWS_qf: .zero 40960\n.popsection\n"
".pushsection .rodata\n.p2align 5\n.Lminus31: .fill 8,4,0x80000000\n.Lhalf_w: .fill 8,4,0x3f000000\n.Learly_w: .fill 8,4,0x3f340000\n.Ltwo_w: .fill 8,4,0x40000000\n.Law: .float 34.0\n.Lbw: .float 34.0\n"
".Ltol: .float 1667.0\n.popsection\n.text\n.p2align 7\n.globl challenge_gemm\n.type challenge_gemm,@function\nchallenge_gemm:\nendbr64\nleal -64(%rcx),%eax\nleal -64(%r8),%r10d\nleal -64(%r9),%r11d\norl %r10d,%eax\n"
"orl %r11d,%eax\njnz wide64\nstmxcsr -4(%rsp)\ntestl $0x6000,-4(%rsp)\njnz wide64\nleaq WS_qf(%rip),%r8\nmovq %r8,%rax\nleal 24576(%rsi),%r10d\nxorq %rsi,%rax\nshrl $12,%r10d\nshrq $23,%rax\nmovl %r8d,%r11d\nandl $28,%eax\n"
"shrl $12,%r11d\nmovl $0x73516240,%r9d\nshrxl %eax,%r9d,%eax\nleal -128(%rsi),%r9d\nxorl %r10d,%eax\nandl $4032,%r9d\nsubl %r11d,%eax\nandl $7,%eax\nshll $12,%eax\norl %r9d,%eax\naddq %rax,%r8\nleaq 576(%r8),%r11\n"
"movq %rdi,%rcx\nleaq 288(%r8),%r9\nmovl $16,%eax\nvxorps %xmm14,%xmm14,%xmm14\nvxorps %xmm15,%xmm15,%xmm15\n.p2align 6\n.Lrows:\nvxorps %xmm4,%xmm4,%xmm4\nvxorps %xmm5,%xmm5,%xmm5\nvxorps %xmm6,%xmm6,%xmm6\n"
"vxorps %xmm7,%xmm7,%xmm7\nvmovups 160(%rcx),%ymm8\nvmovups 416(%rcx),%ymm9\nvmovups 672(%rcx),%ymm10\nvmovups 928(%rcx),%ymm11\nvfmadd231ps %ymm8,%ymm8,%ymm4\nvpmaxud %ymm8,%ymm14,%ymm14\n"
"vfmadd231ps %ymm9,%ymm9,%ymm5\nvpmaxud %ymm9,%ymm14,%ymm14\nvfmadd231ps %ymm10,%ymm10,%ymm6\nvpmaxud %ymm10,%ymm14,%ymm14\nvfmadd231ps %ymm11,%ymm11,%ymm7\nvpmaxud %ymm11,%ymm14,%ymm14\nvmovups 224(%rcx),%ymm8\n"
"vmovups 480(%rcx),%ymm9\nvmovups 736(%rcx),%ymm10\nvmovups 992(%rcx),%ymm11\nvfmadd231ps %ymm8,%ymm8,%ymm4\nvpmaxud %ymm8,%ymm14,%ymm14\nvfmadd231ps %ymm9,%ymm9,%ymm5\nvpmaxud %ymm9,%ymm14,%ymm14\n"
"vfmadd231ps %ymm10,%ymm10,%ymm6\nvpmaxud %ymm10,%ymm14,%ymm14\nvfmadd231ps %ymm11,%ymm11,%ymm7\nvpmaxud %ymm11,%ymm14,%ymm14\nvmulps .Lhalf_w(%rip),%ymm4,%ymm4\nvmulps .Lhalf_w(%rip),%ymm5,%ymm5\n"
"vmulps .Lhalf_w(%rip),%ymm6,%ymm6\nvmulps .Lhalf_w(%rip),%ymm7,%ymm7\nvmovups 128(%rcx),%ymm8\nvmovups 384(%rcx),%ymm9\nvmovups 640(%rcx),%ymm10\nvmovups 896(%rcx),%ymm11\nvfmadd231ps %ymm8,%ymm8,%ymm4\n"
"vpmaxud %ymm8,%ymm14,%ymm14\nvfmadd231ps %ymm9,%ymm9,%ymm5\nvpmaxud %ymm9,%ymm14,%ymm14\nvfmadd231ps %ymm10,%ymm10,%ymm6\nvpmaxud %ymm10,%ymm14,%ymm14\nvfmadd231ps %ymm11,%ymm11,%ymm7\nvpmaxud %ymm11,%ymm14,%ymm14\n"
"vmovups 192(%rcx),%ymm8\nvmovups 448(%rcx),%ymm9\nvmovups 704(%rcx),%ymm10\nvmovups 960(%rcx),%ymm11\nvfmadd231ps %ymm8,%ymm8,%ymm4\nvpmaxud %ymm8,%ymm14,%ymm14\nvfmadd231ps %ymm9,%ymm9,%ymm5\n"
"vpmaxud %ymm9,%ymm14,%ymm14\nvfmadd231ps %ymm10,%ymm10,%ymm6\nvpmaxud %ymm10,%ymm14,%ymm14\nvfmadd231ps %ymm11,%ymm11,%ymm7\nvpmaxud %ymm11,%ymm14,%ymm14\nvmulps .Learly_w(%rip),%ymm4,%ymm4\n"
"vmulps .Learly_w(%rip),%ymm5,%ymm5\nvmulps .Learly_w(%rip),%ymm6,%ymm6\nvmulps .Learly_w(%rip),%ymm7,%ymm7\nvmovups 0(%rcx),%ymm8\nvmovups 64(%rcx),%ymm9\nvmovups 256(%rcx),%ymm10\nvmovups 320(%rcx),%ymm11\n"
"vsubps %ymm8,%ymm10,%ymm12\nvmovaps %ymm12,0(%r11)\nvsubps %ymm9,%ymm11,%ymm13\nvmovaps %ymm13,64(%r11)\nvmulps %ymm8,%ymm9,%ymm0\nvsubps %ymm9,%ymm8,%ymm8\nvfmadd231ps %ymm8,%ymm8,%ymm4\nvmulps %ymm10,%ymm11,%ymm1\n"
"vsubps %ymm11,%ymm10,%ymm10\nvfmadd231ps %ymm10,%ymm10,%ymm5\nvmovups 512(%rcx),%ymm8\nvmovups 576(%rcx),%ymm9\nvmovups 768(%rcx),%ymm10\nvmovups 832(%rcx),%ymm11\nvsubps %ymm8,%ymm10,%ymm12\nvmovaps %ymm12,128(%r11)\n"
"vsubps %ymm9,%ymm11,%ymm13\nvmovaps %ymm13,192(%r11)\nvmulps %ymm8,%ymm9,%ymm2\nvsubps %ymm9,%ymm8,%ymm8\nvfmadd231ps %ymm8,%ymm8,%ymm6\nvmulps %ymm10,%ymm11,%ymm3\nvsubps %ymm11,%ymm10,%ymm10\n"
"vfmadd231ps %ymm10,%ymm10,%ymm7\nvmovups 32(%rcx),%ymm8\nvmovups 96(%rcx),%ymm9\nvmovups 288(%rcx),%ymm10\nvmovups 352(%rcx),%ymm11\nvsubps %ymm8,%ymm10,%ymm12\nvmovaps %ymm12,32(%r11)\nvsubps %ymm9,%ymm11,%ymm13\n"
"vmovaps %ymm13,96(%r11)\nvfmadd231ps %ymm8,%ymm9,%ymm0\nvsubps %ymm9,%ymm8,%ymm8\nvfmadd231ps %ymm8,%ymm8,%ymm4\nvfmadd231ps %ymm10,%ymm11,%ymm1\nvsubps %ymm11,%ymm10,%ymm10\nvfmadd231ps %ymm10,%ymm10,%ymm5\n"
"vmovups 544(%rcx),%ymm8\nvmovups 608(%rcx),%ymm9\nvmovups 800(%rcx),%ymm10\nvmovups 864(%rcx),%ymm11\nvsubps %ymm8,%ymm10,%ymm12\nvmovaps %ymm12,160(%r11)\nvsubps %ymm9,%ymm11,%ymm13\nvmovaps %ymm13,224(%r11)\n"
"vfmadd231ps %ymm8,%ymm9,%ymm2\nvsubps %ymm9,%ymm8,%ymm8\nvfmadd231ps %ymm8,%ymm8,%ymm6\nvfmadd231ps %ymm10,%ymm11,%ymm3\nvsubps %ymm11,%ymm10,%ymm10\nvfmadd231ps %ymm10,%ymm10,%ymm7\nvunpcklps %ymm1,%ymm0,%ymm8\n"
"vunpckhps %ymm1,%ymm0,%ymm0\nvaddps %ymm8,%ymm0,%ymm0\nvunpcklps %ymm3,%ymm2,%ymm8\nvunpckhps %ymm3,%ymm2,%ymm2\nvaddps %ymm8,%ymm2,%ymm2\nvblendps $204,%ymm2,%ymm0,%ymm8\nvshufps $78,%ymm2,%ymm0,%ymm0\n"
"vaddps %ymm8,%ymm0,%ymm0\nvextractf128 $1,%ymm0,%xmm8\nvaddps %xmm8,%xmm0,%xmm0\nvxorps .Lminus31(%rip),%xmm0,%xmm8\nvmovaps %xmm8,(%r9)\naddq $256,%r11\nvunpcklps %ymm5,%ymm4,%ymm8\nvunpckhps %ymm5,%ymm4,%ymm4\n"
"vaddps %ymm8,%ymm4,%ymm4\nvunpcklps %ymm7,%ymm6,%ymm8\nvunpckhps %ymm7,%ymm6,%ymm6\nvaddps %ymm8,%ymm6,%ymm6\nvblendps $204,%ymm6,%ymm4,%ymm8\nvshufps $78,%ymm6,%ymm4,%ymm4\nvaddps %ymm8,%ymm4,%ymm4\n"
"vextractf128 $1,%ymm4,%xmm8\nvaddps %xmm8,%xmm4,%xmm4\nvfmadd231ps .Ltwo_w(%rip),%xmm0,%xmm4\nvpmaxud %xmm4,%xmm15,%xmm15\naddq $1024,%rcx\naddq $16,%r9\ndecl %eax\njnz .Lrows\nvpslld $1,%ymm14,%ymm14\n"
"vpsrld $1,%ymm14,%ymm14\nvextracti128 $1,%ymm14,%xmm8\nvpmaxud %xmm8,%xmm14,%xmm14\nvpshufd $78,%xmm14,%xmm8\nvpmaxud %xmm8,%xmm14,%xmm14\nvpshufd $177,%xmm14,%xmm8\nvpmaxud %xmm8,%xmm14,%xmm14\n"
"vpshufd $78,%xmm15,%xmm8\nvpmaxud %xmm8,%xmm15,%xmm15\nvpshufd $177,%xmm15,%xmm8\nvpmaxud %xmm8,%xmm15,%xmm15\nvmovd %xmm14,%r10d\nvmovd %xmm15,%r11d\nleaq 10368(%rsi),%rcx\nleaq 128(%r8),%r9\n"
"vxorps %xmm14,%xmm14,%xmm14\nvxorps %xmm15,%xmm15,%xmm15\n.Lcols:\nvxorps %xmm0,%xmm0,%xmm0\nvxorps %xmm1,%xmm1,%xmm1\nvxorps %xmm2,%xmm2,%xmm2\nvxorps %xmm3,%xmm3,%xmm3\nvxorps %xmm4,%xmm4,%xmm4\n"
"vxorps %xmm5,%xmm5,%xmm5\nvxorps %xmm6,%xmm6,%xmm6\nvxorps %xmm7,%xmm7,%xmm7\nmovl $8,%eax\n.p2align 5\n.Lhalf_cols:\nvmovups 0(%rcx),%ymm8\nvmovups 32(%rcx),%ymm9\nvmovups 64(%rcx),%ymm10\nvmovups 96(%rcx),%ymm11\n"
"vfmadd231ps %ymm8,%ymm8,%ymm4\nvpmaxud %ymm8,%ymm14,%ymm14\nvfmadd231ps %ymm9,%ymm9,%ymm5\nvpmaxud %ymm9,%ymm14,%ymm14\nvfmadd231ps %ymm10,%ymm10,%ymm6\nvpmaxud %ymm10,%ymm14,%ymm14\nvfmadd231ps %ymm11,%ymm11,%ymm7\n"
"vpmaxud %ymm11,%ymm14,%ymm14\nvmovups 4096(%rcx),%ymm8\nvmovups 4128(%rcx),%ymm9\nvmovups 4160(%rcx),%ymm10\nvmovups 4192(%rcx),%ymm11\nvfmadd231ps %ymm8,%ymm8,%ymm4\nvpmaxud %ymm8,%ymm14,%ymm14\n"
"vfmadd231ps %ymm9,%ymm9,%ymm5\nvpmaxud %ymm9,%ymm14,%ymm14\nvfmadd231ps %ymm10,%ymm10,%ymm6\nvpmaxud %ymm10,%ymm14,%ymm14\nvfmadd231ps %ymm11,%ymm11,%ymm7\nvpmaxud %ymm11,%ymm14,%ymm14\naddq $256,%rcx\ndecl %eax\n"
"jnz .Lhalf_cols\nsubq $4096,%rcx\nvmulps .Lhalf_w(%rip),%ymm4,%ymm4\nvmulps .Lhalf_w(%rip),%ymm5,%ymm5\nvmulps .Lhalf_w(%rip),%ymm6,%ymm6\nvmulps .Lhalf_w(%rip),%ymm7,%ymm7\nmovl $8,%eax\n.p2align 5\n.Learly_cols:\n"
"vmovups 0(%rcx),%ymm8\nvmovups 32(%rcx),%ymm9\nvmovups 64(%rcx),%ymm10\nvmovups 96(%rcx),%ymm11\nvfmadd231ps %ymm8,%ymm8,%ymm4\nvpmaxud %ymm8,%ymm14,%ymm14\nvfmadd231ps %ymm9,%ymm9,%ymm5\nvpmaxud %ymm9,%ymm14,%ymm14\n"
"vfmadd231ps %ymm10,%ymm10,%ymm6\nvpmaxud %ymm10,%ymm14,%ymm14\nvfmadd231ps %ymm11,%ymm11,%ymm7\nvpmaxud %ymm11,%ymm14,%ymm14\nvmovups 4096(%rcx),%ymm8\nvmovups 4128(%rcx),%ymm9\nvmovups 4160(%rcx),%ymm10\n"
"vmovups 4192(%rcx),%ymm11\nvfmadd231ps %ymm8,%ymm8,%ymm4\nvpmaxud %ymm8,%ymm14,%ymm14\nvfmadd231ps %ymm9,%ymm9,%ymm5\nvpmaxud %ymm9,%ymm14,%ymm14\nvfmadd231ps %ymm10,%ymm10,%ymm6\nvpmaxud %ymm10,%ymm14,%ymm14\n"
"vfmadd231ps %ymm11,%ymm11,%ymm7\nvpmaxud %ymm11,%ymm14,%ymm14\naddq $256,%rcx\ndecl %eax\njnz .Learly_cols\nsubq $10240,%rcx\nvmulps .Learly_w(%rip),%ymm4,%ymm4\nvmulps .Learly_w(%rip),%ymm5,%ymm5\n"
"vmulps .Learly_w(%rip),%ymm6,%ymm6\nvmulps .Learly_w(%rip),%ymm7,%ymm7\nvxorps %xmm8,%xmm8,%xmm8\nvxorps %xmm9,%xmm9,%xmm9\nvxorps %xmm10,%xmm10,%xmm10\nvxorps %xmm11,%xmm11,%xmm11\nmovl $8,%eax\n.p2align 6\n.Lpcols:\n"
"vmovups 0(%rcx),%ymm12\nvmovups 4096(%rcx),%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm0\nvaddps %ymm13,%ymm12,%ymm12\nvfmadd231ps %ymm12,%ymm12,%ymm4\nvmovups 32(%rcx),%ymm12\nvmovups 4128(%rcx),%ymm13\n"
"vfnmadd231ps %ymm12,%ymm13,%ymm1\nvaddps %ymm13,%ymm12,%ymm12\nvfmadd231ps %ymm12,%ymm12,%ymm5\nvmovups 64(%rcx),%ymm12\nvmovups 4160(%rcx),%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm2\nvaddps %ymm13,%ymm12,%ymm12\n"
"vfmadd231ps %ymm12,%ymm12,%ymm6\nvmovups 96(%rcx),%ymm12\nvmovups 4192(%rcx),%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm3\nvaddps %ymm13,%ymm12,%ymm12\nvfmadd231ps %ymm12,%ymm12,%ymm7\nvmovups 2048(%rcx),%ymm12\n"
"vmovups 6144(%rcx),%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm8\nvaddps %ymm13,%ymm12,%ymm12\nvfmadd231ps %ymm12,%ymm12,%ymm4\nvmovups 2080(%rcx),%ymm12\nvmovups 6176(%rcx),%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm9\n"
"vaddps %ymm13,%ymm12,%ymm12\nvfmadd231ps %ymm12,%ymm12,%ymm5\nvmovups 2112(%rcx),%ymm12\nvmovups 6208(%rcx),%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm10\nvaddps %ymm13,%ymm12,%ymm12\nvfmadd231ps %ymm12,%ymm12,%ymm6\n"
"vmovups 2144(%rcx),%ymm12\nvmovups 6240(%rcx),%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm11\nvaddps %ymm13,%ymm12,%ymm12\nvfmadd231ps %ymm12,%ymm12,%ymm7\naddq $256,%rcx\ndecl %eax\njnz .Lpcols\naddq $2048,%rcx\n"
"vaddps %ymm8,%ymm0,%ymm0\nvaddps %ymm9,%ymm1,%ymm1\nvaddps %ymm10,%ymm2,%ymm2\nvaddps %ymm11,%ymm3,%ymm3\nvfmadd231ps .Ltwo_w(%rip),%ymm0,%ymm4\nvmovaps %ymm0,0(%r9)\nvpmaxud %ymm4,%ymm15,%ymm15\n"
"vfmadd231ps .Ltwo_w(%rip),%ymm1,%ymm5\nvmovaps %ymm1,32(%r9)\nvpmaxud %ymm5,%ymm15,%ymm15\nvfmadd231ps .Ltwo_w(%rip),%ymm2,%ymm6\nvmovaps %ymm2,64(%r9)\nvpmaxud %ymm6,%ymm15,%ymm15\n"
"vfmadd231ps .Ltwo_w(%rip),%ymm3,%ymm7\nvmovaps %ymm3,96(%r9)\nvpmaxud %ymm7,%ymm15,%ymm15\ncmpq %r8,%r9\nje .Lfinish\nsubq $128,%r9\naddq $6016,%rcx\njmp .Lcols\n.Lfinish:\nvpslld $1,%ymm14,%ymm14\n"
"vpsrld $1,%ymm14,%ymm14\nvextracti128 $1,%ymm14,%xmm8\nvpmaxud %xmm8,%xmm14,%xmm14\nvpshufd $78,%xmm14,%xmm8\nvpmaxud %xmm8,%xmm14,%xmm14\nvpshufd $177,%xmm14,%xmm8\nvpmaxud %xmm8,%xmm14,%xmm14\n"
"vextracti128 $1,%ymm15,%xmm8\nvpmaxud %xmm8,%xmm15,%xmm15\nvpshufd $78,%xmm15,%xmm8\nvpmaxud %xmm8,%xmm15,%xmm15\nvpshufd $177,%xmm15,%xmm8\nvpmaxud %xmm8,%xmm15,%xmm15\nvmovd %xmm14,%r9d\nvmovd %xmm15,%eax\n"
"cmpl $0x6c800000,%eax\nja .Lretry\ncmpl $0x6c800000,%r11d\nja .Lretry\nvmovd %r11d,%xmm4\nvmovd %r10d,%xmm5\nsubl $0x2b800000,%r10d\ncmpl $0x28000000,%r10d\nja .Lretry\nsubl $0x2b800000,%r9d\ncmpl $0x28000000,%r9d\n"
"ja .Lretry\nvmulss .Law(%rip),%xmm4,%xmm4\nvmulss %xmm14,%xmm5,%xmm5\nvfmadd231ss .Lbw(%rip),%xmm15,%xmm4\nvmulss .Ltol(%rip),%xmm5,%xmm5\nvucomiss %xmm4,%xmm5\njbe .Lretry\nleaq 4544(%r8),%rcx\nleaq 536(%r8),%r10\n"
"addq $128,%r8\naddq $128,%rsi\nleaq 16256(%rdi),%r9\naddq $16000,%rdi\naddq $16000,%rdx\ntestb $63,%dl\njnz .Lcached31\njmp .Lhot31\n.Lretry:\nmovl $64,%ecx\nmovl $64,%r8d\nmovl $64,%r9d\nvzeroupper\njmp wide64\n"
".size challenge_gemm,.-challenge_gemm\n.p2align 7\n.Lhot31:\nT31 vmovntps,1\n.p2align 7\n.Lcached31:\nT31 vmovups,0\n"
);
#else
void challenge_gemm(const float *A,const float *B,float *C,int M,int N,int K){wide64(A,B,C,M,N,K);}
#endif
