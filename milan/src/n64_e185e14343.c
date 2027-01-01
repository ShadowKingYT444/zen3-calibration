/* Terry-Ding, MIT. Additional safeguard for DAZ with unequal
 * per-depth scales. Test the top two exponent bits of every direct
 * input, independent of sign, with folded-memory integer masks.
 * Route any magnitude >= 2^65 to exact-input FP64. The paired energy
 * already excludes such values in the transformed half. This limits
 * the absolute effect of erasing raw subnormal operands to below
 * 2^-61 per direct term, even when their partners are much larger.
 * Independent-axis test suggested by our General board work. */
/* Terry-Ding, MIT. N64. A new complete paired-energy check with
 * two eight-deep B projection chains. Every transformed coordinate
 * contributes to the energy and to the maximum reduction of x-y (A)
 * or x+y (B). Their absolute magnitudes divided by two are conservative
 * witnesses for the input peaks up to addition rounding. Admit only
 * when the combined maximum paired energies are below 10.125 times
 * the product of the witnesses before division. This bounds all 48
 * accumulator prefixes over every scale, including the direct terms.
 * After the stores, inspect the floating-point status. Any overflow
 * or invalid indication, including pre-existing ones, requests a full
 * scan of C. Nonfinite outputs are recomputed in FP64. MXCSR controls
 * and status are never written by the code. Advice on the status check
 * from our N32 work. Retain SohaibAli9 #61765's 2x32 panel and scratch
 * selector. Exact-input binary64 recovery comes from our #41747 and
 * N64 sprint. Historical descriptions and notices follow. */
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
".text\n.p2align 12\n.skip 2176,0xcc\n.macro PANEL_qf st,cached,wrap=0,edge=vmovntps\nnop\naddq $15872,%rdi\naddq $15872,%rdx\naddq $248,%rcx\nmovl $2,%r10d\n.if (\\cached+\\wrap)==0\n.Lnormal64:\n.endif\n5:\nmovl $32,%r9d\n"
"addq $128,%rdi\nleaq 256(%rdi),%r11\nleaq 256(%rdx),%rax\nvbroadcastss (%rcx),%ymm10\nvbroadcastss 4(%rcx),%ymm11\nvsubps %ymm11,%ymm0,%ymm4\nvsubps %ymm10,%ymm0,%ymm0\nvsubps %ymm11,%ymm1,%ymm5\n"
"vsubps %ymm10,%ymm1,%ymm1\nvsubps %ymm11,%ymm2,%ymm6\nvsubps %ymm10,%ymm2,%ymm2\nvsubps %ymm11,%ymm3,%ymm7\nvsubps %ymm10,%ymm3,%ymm3\n.p2align 7\njmp 1f\n.nops 111\n1:\n.if \\cached\nprefetchw 0(%rdx)\nprefetchw 0(%rax)\n"
"prefetchw 64(%rdx)\nprefetchw 64(%rax)\nprefetchw 124(%rdx)\nprefetchw 124(%rax)\n.endif\n{vex3} vmovups 12576(%rsi),%ymm8\nvbroadcastss 68(%rdi),%ymm9\n{vex3} vmovups 12544(%rsi),%ymm10\n"
"{vex3} vmovups 8448(%rsi),%ymm11\nvbroadcastss -4(%rdi),%ymm12\nvbroadcastss 68(%r11),%ymm13\nvfmadd231ps %ymm13,%ymm10,%ymm4\nvbroadcastss -68(%r11),%ymm14\nvmovups 12640-256*\\wrap(%rsi),%ymm15\n"
"vfmadd231ps %ymm10,%ymm9,%ymm0\nvfmadd231ps %ymm9,%ymm8,%ymm1\nvfmadd231ps %ymm15,%ymm13,%ymm7\nvfmadd231ps %ymm13,%ymm8,%ymm5\n{vex3} vmovups 12608(%rsi),%ymm8\nvfmadd231ps %ymm15,%ymm9,%ymm3\n"
"vfmadd231ps %ymm8,%ymm13,%ymm6\nvbroadcastss -68(%rdi),%ymm10\nvbroadcastss 4(%rdi),%ymm13\nvfmadd231ps %ymm8,%ymm9,%ymm2\nvfmadd231ps %ymm13,%ymm11,%ymm0\n{vex3} vmovups 8480(%rsi),%ymm8\n"
"{vex3} vmovups 8512(%rsi),%ymm9\n{disp32} vbroadcastss 4(%r11),%ymm15\nvfmadd231ps %ymm15,%ymm11,%ymm4\nvmovups 8544-256*\\wrap(%rsi),%ymm11\nvfmadd231ps %ymm8,%ymm13,%ymm1\nvfmadd231ps %ymm15,%ymm8,%ymm5\n"
"vfmadd231ps %ymm9,%ymm13,%ymm2\n{vex3} vmovups 7936(%rsi),%ymm8\nvfmadd231ps %ymm11,%ymm13,%ymm3\nvfmadd231ps %ymm15,%ymm9,%ymm6\nvmovups 3840(%rsi),%ymm9\nvfmadd231ps %ymm11,%ymm15,%ymm7\n"
"vbroadcastss -4(%r11),%ymm11\nvaddps %ymm9,%ymm12,%ymm13\nvaddps %ymm8,%ymm10,%ymm15\nvfmadd231ps %ymm15,%ymm13,%ymm0\nvaddps %ymm9,%ymm11,%ymm9\nvaddps %ymm8,%ymm14,%ymm8\nvfmadd231ps %ymm8,%ymm9,%ymm4\n"
"{vex3} vmovups 7968(%rsi),%ymm13\nvaddps %ymm13,%ymm10,%ymm9\n{vex3} vmovups 3872(%rsi),%ymm8\nvaddps %ymm8,%ymm12,%ymm15\nvaddps %ymm13,%ymm14,%ymm13\nvfmadd231ps %ymm15,%ymm9,%ymm1\nvaddps %ymm8,%ymm11,%ymm8\n"
"{vex3} vmovups 3904(%rsi),%ymm9\nvfmadd231ps %ymm8,%ymm13,%ymm5\n{vex3} vmovups 8000(%rsi),%ymm13\nvaddps %ymm13,%ymm14,%ymm8\nvaddps %ymm13,%ymm10,%ymm13\nvaddps %ymm9,%ymm12,%ymm15\nvfmadd231ps %ymm15,%ymm13,%ymm2\n"
"{vex3} vmovups 3936-256*\\wrap(%rsi),%ymm13\nvaddps %ymm9,%ymm11,%ymm9\nvmovups 8032-256*\\wrap(%rsi),%ymm15\nvaddps %ymm15,%ymm10,%ymm10\nvfmadd231ps %ymm9,%ymm8,%ymm6\nvaddps %ymm13,%ymm12,%ymm8\n"
"vaddps %ymm13,%ymm11,%ymm9\nvfmadd231ps %ymm8,%ymm10,%ymm3\n{disp32} vbroadcastss -60(%rdi),%ymm10\n{disp32} vbroadcastss 0(%r11),%ymm8\nvaddps %ymm15,%ymm14,%ymm11\nvbroadcastss -60(%r11),%ymm12\n"
"vfmadd231ps %ymm11,%ymm9,%ymm7\n{disp32} vbroadcastss 0(%rdi),%ymm9\nvmovups 8256(%rsi),%ymm11\nvmovups 8192(%rsi),%ymm13\nvfmadd231ps %ymm13,%ymm9,%ymm0\nvfmadd231ps %ymm13,%ymm8,%ymm4\nvmovups 8224(%rsi),%ymm14\n"
"vfmadd231ps %ymm14,%ymm8,%ymm5\nvfmadd231ps %ymm14,%ymm9,%ymm1\nvfmadd231ps %ymm11,%ymm9,%ymm2\nvfmadd231ps %ymm11,%ymm8,%ymm6\nvmovups 8288-256*\\wrap(%rsi),%ymm11\nvmovups 12288(%rsi),%ymm13\n"
"{disp32} vbroadcastss 64(%rdi),%ymm14\n{disp32} vbroadcastss 64(%r11),%ymm15\nvfmadd231ps %ymm11,%ymm8,%ymm7\nvfmadd231ps %ymm11,%ymm9,%ymm3\nvfmadd231ps %ymm15,%ymm13,%ymm4\nvfmadd231ps %ymm14,%ymm13,%ymm0\n"
"{vex3} vmovups 12352(%rsi),%ymm8\n{vex3} vmovups 12320(%rsi),%ymm9\nvfmadd231ps %ymm9,%ymm14,%ymm1\nvfmadd231ps %ymm9,%ymm15,%ymm5\nvbroadcastss -124(%rdi),%ymm11\nvfmadd231ps %ymm8,%ymm14,%ymm2\n"
"vbroadcastss -124(%r11),%ymm9\n{vex3} vmovups 12384-256*\\wrap(%rsi),%ymm13\nvfmadd231ps %ymm8,%ymm15,%ymm6\nvfmadd231ps %ymm13,%ymm15,%ymm7\nvfmadd231ps %ymm13,%ymm14,%ymm3\n{disp32} vmovups 4352(%rsi),%ymm8\n"
"vmovups 256(%rsi),%ymm13\nvaddps %ymm8,%ymm9,%ymm14\nvaddps %ymm13,%ymm10,%ymm15\nvaddps %ymm13,%ymm12,%ymm13\nvaddps %ymm8,%ymm11,%ymm8\nvfmadd231ps %ymm8,%ymm15,%ymm0\nvfmadd231ps %ymm13,%ymm14,%ymm4\n"
"vmovups 4384(%rsi),%ymm13\n.if \\wrap\n{vex3} vmovups 288(%rsi),%ymm8\n.else\nvmovups 288(%rsi),%ymm8\n.endif\nvaddps %ymm8,%ymm10,%ymm14\nvaddps %ymm13,%ymm9,%ymm15\nvaddps %ymm13,%ymm11,%ymm13\n"
"vfmadd231ps %ymm13,%ymm14,%ymm1\n.if \\wrap\n{vex3} {disp32} vmovups 4416(%rsi),%ymm14\n.else\n{disp32} vmovups 4416(%rsi),%ymm14\n.endif\nvaddps %ymm8,%ymm12,%ymm8\nvfmadd231ps %ymm8,%ymm15,%ymm5\n"
"vaddps %ymm14,%ymm11,%ymm13\nvaddps %ymm14,%ymm9,%ymm14\n.if \\wrap\n{vex3} vmovups 320(%rsi),%ymm8\n.else\nvmovups 320(%rsi),%ymm8\n.endif\nvaddps %ymm8,%ymm10,%ymm15\nvaddps %ymm8,%ymm12,%ymm8\n"
"vfmadd231ps %ymm8,%ymm14,%ymm6\nvfmadd231ps %ymm15,%ymm13,%ymm2\n{vex3} vmovups 4448-256*\\wrap(%rsi),%ymm13\nvmovups 352-256*\\wrap(%rsi),%ymm8\nvaddps %ymm8,%ymm10,%ymm10\nvaddps %ymm13,%ymm11,%ymm11\n"
"vfmadd231ps %ymm11,%ymm10,%ymm3\nvbroadcastss -72(%rdi),%ymm14\nvbroadcastss 12(%r11),%ymm10\nvaddps %ymm8,%ymm12,%ymm8\nvaddps %ymm13,%ymm9,%ymm9\nvfmadd231ps %ymm9,%ymm8,%ymm7\nvbroadcastss 12(%rdi),%ymm11\n"
"vbroadcastss -8(%rdi),%ymm8\n{vex3} vmovups 9024(%rsi),%ymm9\n{vex3} vmovups 8960(%rsi),%ymm12\nvfmadd231ps %ymm12,%ymm11,%ymm0\nvfmadd231ps %ymm12,%ymm10,%ymm4\n{vex3} vmovups 8992(%rsi),%ymm13\n"
"vfmadd231ps %ymm9,%ymm10,%ymm6\nvfmadd231ps %ymm13,%ymm11,%ymm1\n{disp32} vmovups 9056-256*\\wrap(%rsi),%ymm12\n{vex3} vmovups 13056(%rsi),%ymm15\nvfmadd231ps %ymm13,%ymm10,%ymm5\nvfmadd231ps %ymm9,%ymm11,%ymm2\n"
"vbroadcastss 76(%rdi),%ymm9\nvbroadcastss 76(%r11),%ymm13\nvfmadd231ps %ymm12,%ymm10,%ymm7\nvfmadd231ps %ymm12,%ymm11,%ymm3\nvfmadd231ps %ymm9,%ymm15,%ymm0\n{vex3} vmovups 13120(%rsi),%ymm10\n"
"vbroadcastss -72(%r11),%ymm11\nvfmadd231ps %ymm13,%ymm15,%ymm4\n{vex3} vmovups 13088(%rsi),%ymm12\nvfmadd231ps %ymm12,%ymm9,%ymm1\nvfmadd231ps %ymm12,%ymm13,%ymm5\nvfmadd231ps %ymm10,%ymm9,%ymm2\n"
"vbroadcastss -8(%r11),%ymm12\n{vex3} {disp32} vmovups 13152-256*\\wrap(%rsi),%ymm15\nvfmadd231ps %ymm10,%ymm13,%ymm6\nvfmadd231ps %ymm15,%ymm13,%ymm7\nvfmadd231ps %ymm15,%ymm9,%ymm3\nvmovups 7680(%rsi),%ymm9\n"
"{disp32} vmovups 3584(%rsi),%ymm10\nvaddps %ymm10,%ymm12,%ymm13\nvaddps %ymm10,%ymm8,%ymm10\nvaddps %ymm9,%ymm11,%ymm15\nvaddps %ymm9,%ymm14,%ymm9\nvfmadd231ps %ymm9,%ymm10,%ymm0\nvfmadd231ps %ymm15,%ymm13,%ymm4\n"
"{disp32} vmovups 7712(%rsi),%ymm10\nvaddps %ymm10,%ymm14,%ymm9\nvaddps %ymm10,%ymm11,%ymm13\nvmovups 3616(%rsi),%ymm15\nvaddps %ymm15,%ymm8,%ymm10\nvfmadd231ps %ymm10,%ymm9,%ymm1\nvmovups 3648(%rsi),%ymm9\n"
"vaddps %ymm15,%ymm12,%ymm15\nvfmadd231ps %ymm15,%ymm13,%ymm5\n{disp32} vmovups 7744(%rsi),%ymm10\nvaddps %ymm10,%ymm14,%ymm13\nvaddps %ymm9,%ymm8,%ymm15\nvfmadd231ps %ymm15,%ymm13,%ymm2\n"
"{vex3} {disp32} vmovups 3680-256*\\wrap(%rsi),%ymm15\nvmovups 7776-256*\\wrap(%rsi),%ymm13\nvaddps %ymm10,%ymm11,%ymm10\nvaddps %ymm9,%ymm12,%ymm9\nvfmadd231ps %ymm9,%ymm10,%ymm6\nvaddps %ymm13,%ymm11,%ymm11\n"
"vbroadcastss -20(%rdi),%ymm10\nvbroadcastss 8(%r11),%ymm9\nvaddps %ymm13,%ymm14,%ymm13\nvaddps %ymm15,%ymm12,%ymm12\nvaddps %ymm15,%ymm8,%ymm8\nvfmadd231ps %ymm8,%ymm13,%ymm3\nvbroadcastss -20(%r11),%ymm13\n"
"vbroadcastss 72(%r11),%ymm14\n{vex3} vmovups 12832(%rsi),%ymm8\n{disp32} vmovups 12800(%rsi),%ymm15\nvfmadd231ps %ymm12,%ymm11,%ymm7\nvfmadd231ps %ymm15,%ymm14,%ymm4\nvbroadcastss 72(%rdi),%ymm11\n"
"{vex3} vmovups 12864(%rsi),%ymm12\nvfmadd231ps %ymm11,%ymm15,%ymm0\nvfmadd231ps %ymm11,%ymm8,%ymm1\nvfmadd231ps %ymm8,%ymm14,%ymm5\nvfmadd231ps %ymm12,%ymm11,%ymm2\n{vex3} vmovups 12896-256*\\wrap(%rsi),%ymm8\n"
"vmovups 8704(%rsi),%ymm15\nvfmadd231ps %ymm8,%ymm14,%ymm7\nvfmadd231ps %ymm8,%ymm11,%ymm3\nvfmadd231ps %ymm12,%ymm14,%ymm6\nvbroadcastss 8(%rdi),%ymm8\nvbroadcastss -84(%r11),%ymm11\nvfmadd231ps %ymm15,%ymm9,%ymm4\n"
"vfmadd231ps %ymm8,%ymm15,%ymm0\nvmovups 8736(%rsi),%ymm12\nvfmadd231ps %ymm12,%ymm8,%ymm1\nvfmadd231ps %ymm12,%ymm9,%ymm5\n{vex3} vmovups 8768(%rsi),%ymm14\nvfmadd231ps %ymm14,%ymm9,%ymm6\n"
"{disp32} vbroadcastss -84(%rdi),%ymm12\nvmovups 8800-256*\\wrap(%rsi),%ymm15\nvfmadd231ps %ymm14,%ymm8,%ymm2\nvfmadd231ps %ymm15,%ymm9,%ymm7\nvfmadd231ps %ymm15,%ymm8,%ymm3\nvmovups 6912(%rsi),%ymm8\n"
"vmovups 2816(%rsi),%ymm9\nvaddps %ymm8,%ymm12,%ymm14\nvaddps %ymm8,%ymm11,%ymm15\nvaddps %ymm9,%ymm13,%ymm8\nvaddps %ymm9,%ymm10,%ymm9\nvfmadd231ps %ymm9,%ymm14,%ymm0\nvfmadd231ps %ymm8,%ymm15,%ymm4\n"
"vmovups 6944(%rsi),%ymm8\nvaddps %ymm8,%ymm11,%ymm9\nvaddps %ymm8,%ymm12,%ymm14\nvmovups 2848(%rsi),%ymm15\nvaddps %ymm15,%ymm10,%ymm8\nvfmadd231ps %ymm8,%ymm14,%ymm1\nvmovups 6976(%rsi),%ymm14\n"
"vaddps %ymm15,%ymm13,%ymm15\nvfmadd231ps %ymm15,%ymm9,%ymm5\nvaddps %ymm14,%ymm12,%ymm8\nvaddps %ymm14,%ymm11,%ymm9\n{disp32} vmovups 2880(%rsi),%ymm14\nvaddps %ymm14,%ymm10,%ymm15\nvaddps %ymm14,%ymm13,%ymm14\n"
"vfmadd231ps %ymm14,%ymm9,%ymm6\nvfmadd231ps %ymm15,%ymm8,%ymm2\n{vex3} vmovups 7008-256*\\wrap(%rsi),%ymm8\nvmovups 2912-256*\\wrap(%rsi),%ymm9\nvaddps %ymm9,%ymm13,%ymm13\nvaddps %ymm8,%ymm12,%ymm12\n"
"vbroadcastss 84(%r11),%ymm14\nvbroadcastss -116(%r11),%ymm15\nvaddps %ymm8,%ymm11,%ymm8\nvaddps %ymm9,%ymm10,%ymm9\nvbroadcastss 84(%rdi),%ymm10\nvfmadd231ps %ymm9,%ymm12,%ymm3\nvfmadd231ps %ymm8,%ymm13,%ymm7\n"
"vbroadcastss -52(%r11),%ymm8\n{vex3} vmovups 13632(%rsi),%ymm9\n{vex3} vmovups 13568(%rsi),%ymm11\nvfmadd231ps %ymm11,%ymm10,%ymm0\nvfmadd231ps %ymm11,%ymm14,%ymm4\n{vex3} vmovups 13600(%rsi),%ymm12\n"
"vfmadd231ps %ymm12,%ymm14,%ymm5\nvfmadd231ps %ymm12,%ymm10,%ymm1\nvfmadd231ps %ymm9,%ymm14,%ymm6\nvmovups 13664-256*\\wrap(%rsi),%ymm11\n{vex3} {disp32} vmovups 9472(%rsi),%ymm12\nvfmadd231ps %ymm9,%ymm10,%ymm2\n"
"vbroadcastss 20(%r11),%ymm9\nvbroadcastss 20(%rdi),%ymm13\nvfmadd231ps %ymm11,%ymm10,%ymm3\nvfmadd231ps %ymm11,%ymm14,%ymm7\nvfmadd231ps %ymm13,%ymm12,%ymm0\nvfmadd231ps %ymm9,%ymm12,%ymm4\n"
"{vex3} vmovups 9536(%rsi),%ymm10\n{vex3} {disp32} vmovups 9504(%rsi),%ymm11\nvfmadd231ps %ymm10,%ymm13,%ymm2\nvfmadd231ps %ymm10,%ymm9,%ymm6\nvbroadcastss -52(%rdi),%ymm10\nvfmadd231ps %ymm11,%ymm9,%ymm5\n"
"vbroadcastss -116(%rdi),%ymm12\n{vex3} vmovups 9568-256*\\wrap(%rsi),%ymm14\nvfmadd231ps %ymm11,%ymm13,%ymm1\nvfmadd231ps %ymm14,%ymm9,%ymm7\nvmovups 768(%rsi),%ymm9\n{disp32} vmovups 4864(%rsi),%ymm11\n"
"vfmadd231ps %ymm14,%ymm13,%ymm3\nvaddps %ymm11,%ymm12,%ymm13\nvaddps %ymm11,%ymm15,%ymm14\nvaddps %ymm9,%ymm10,%ymm11\nvaddps %ymm9,%ymm8,%ymm9\nvfmadd231ps %ymm9,%ymm14,%ymm4\nvfmadd231ps %ymm11,%ymm13,%ymm0\n"
"{disp32} vmovups 800(%rsi),%ymm11\nvaddps %ymm11,%ymm10,%ymm9\nvaddps %ymm11,%ymm8,%ymm13\nvmovups 4896(%rsi),%ymm14\nvaddps %ymm14,%ymm12,%ymm11\nvfmadd231ps %ymm11,%ymm9,%ymm1\n{disp32} vmovups 832(%rsi),%ymm9\n"
"vaddps %ymm14,%ymm15,%ymm14\nvfmadd231ps %ymm14,%ymm13,%ymm5\nvmovups 4928(%rsi),%ymm11\nvaddps %ymm9,%ymm8,%ymm13\nvaddps %ymm11,%ymm15,%ymm14\nvfmadd231ps %ymm14,%ymm13,%ymm6\n"
"{disp32} vmovups 864-256*\\wrap(%rsi),%ymm13\nvaddps %ymm9,%ymm10,%ymm9\nvaddps %ymm11,%ymm12,%ymm11\n{vex3} {disp32} vmovups 4960-256*\\wrap(%rsi),%ymm14\nvfmadd231ps %ymm11,%ymm9,%ymm2\n"
"vbroadcastss -100(%r11),%ymm9\nvbroadcastss 16(%rdi),%ymm11\nvaddps %ymm13,%ymm8,%ymm8\nvaddps %ymm14,%ymm15,%ymm15\nvfmadd231ps %ymm15,%ymm8,%ymm7\nvaddps %ymm14,%ymm12,%ymm12\nvbroadcastss 16(%r11),%ymm8\n"
"vbroadcastss -36(%rdi),%ymm14\nvaddps %ymm13,%ymm10,%ymm10\nvfmadd231ps %ymm10,%ymm12,%ymm3\n{disp32} vmovups 9248(%rsi),%ymm12\n{disp32} vmovups 9216(%rsi),%ymm13\nvfmadd231ps %ymm13,%ymm8,%ymm4\n"
"vfmadd231ps %ymm13,%ymm11,%ymm0\nvfmadd231ps %ymm12,%ymm11,%ymm1\nvmovups 9280(%rsi),%ymm10\nvfmadd231ps %ymm10,%ymm8,%ymm6\nvmovups 9312-256*\\wrap(%rsi),%ymm13\n{vex3} vmovups 13312(%rsi),%ymm15\n"
"vfmadd231ps %ymm12,%ymm8,%ymm5\nvbroadcastss 80(%rdi),%ymm12\nvfmadd231ps %ymm10,%ymm11,%ymm2\n{disp32} vbroadcastss 80(%r11),%ymm10\nvfmadd231ps %ymm13,%ymm11,%ymm3\nvfmadd231ps %ymm13,%ymm8,%ymm7\n"
"vfmadd231ps %ymm12,%ymm15,%ymm0\nvfmadd231ps %ymm10,%ymm15,%ymm4\n{vex3} vmovups 13376(%rsi),%ymm8\n{vex3} vmovups 13344(%rsi),%ymm11\nvbroadcastss -36(%r11),%ymm13\nvfmadd231ps %ymm11,%ymm12,%ymm1\n"
"vfmadd231ps %ymm11,%ymm10,%ymm5\nvfmadd231ps %ymm8,%ymm12,%ymm2\nvbroadcastss -100(%rdi),%ymm11\n{vex3} vmovups 13408-256*\\wrap(%rsi),%ymm15\nvfmadd231ps %ymm8,%ymm10,%ymm6\nvfmadd231ps %ymm15,%ymm10,%ymm7\n"
"vfmadd231ps %ymm15,%ymm12,%ymm3\nvmovups 5888(%rsi),%ymm8\nvaddps %ymm8,%ymm11,%ymm10\nvaddps %ymm8,%ymm9,%ymm12\n{disp32} vmovups 1792(%rsi),%ymm15\nvaddps %ymm15,%ymm13,%ymm8\nvaddps %ymm15,%ymm14,%ymm15\n"
"vfmadd231ps %ymm15,%ymm10,%ymm0\nvfmadd231ps %ymm8,%ymm12,%ymm4\n{disp32} vmovups 1824(%rsi),%ymm8\nvmovups 5920(%rsi),%ymm10\nvaddps %ymm10,%ymm11,%ymm12\nvaddps %ymm10,%ymm9,%ymm10\nvaddps %ymm8,%ymm14,%ymm15\n"
"vfmadd231ps %ymm15,%ymm12,%ymm1\nvmovups 5952(%rsi),%ymm12\nvaddps %ymm8,%ymm13,%ymm8\nvfmadd231ps %ymm8,%ymm10,%ymm5\nvaddps %ymm12,%ymm11,%ymm10\nvaddps %ymm12,%ymm9,%ymm12\nvmovups 1856(%rsi),%ymm8\n"
"vaddps %ymm8,%ymm14,%ymm15\nvaddps %ymm8,%ymm13,%ymm8\nvfmadd231ps %ymm8,%ymm12,%ymm6\nvfmadd231ps %ymm15,%ymm10,%ymm2\n{vex3} {disp32} vmovups 5984-256*\\wrap(%rsi),%ymm10\nvmovups 1888-256*\\wrap(%rsi),%ymm8\n"
"vaddps %ymm10,%ymm11,%ymm11\nvbroadcastss 28(%rdi),%ymm12\nvaddps %ymm10,%ymm9,%ymm9\nvaddps %ymm8,%ymm13,%ymm10\nvbroadcastss -48(%rdi),%ymm13\nvaddps %ymm8,%ymm14,%ymm8\nvfmadd231ps %ymm10,%ymm9,%ymm7\n"
"vbroadcastss 28(%r11),%ymm9\nvbroadcastss -48(%r11),%ymm10\nvfmadd231ps %ymm8,%ymm11,%ymm3\n{vex3} {disp32} vmovups 10016(%rsi),%ymm8\nvmovups 9984(%rsi),%ymm11\nvfmadd231ps %ymm11,%ymm9,%ymm4\n"
"vfmadd231ps %ymm11,%ymm12,%ymm0\nvfmadd231ps %ymm8,%ymm9,%ymm5\nvfmadd231ps %ymm8,%ymm12,%ymm1\n{disp32} vmovups 14080(%rsi),%ymm8\nvmovups 10048(%rsi),%ymm11\nvfmadd231ps %ymm11,%ymm9,%ymm6\n"
"vfmadd231ps %ymm11,%ymm12,%ymm2\n{disp32} vmovups 10080-256*\\wrap(%rsi),%ymm14\nvbroadcastss 92(%rdi),%ymm11\nvbroadcastss 92(%r11),%ymm15\nvfmadd231ps %ymm14,%ymm9,%ymm7\nvfmadd231ps %ymm14,%ymm12,%ymm3\n"
"vmovups 14144(%rsi),%ymm9\nvfmadd231ps %ymm11,%ymm8,%ymm0\nvfmadd231ps %ymm15,%ymm8,%ymm4\n{vex3} vmovups 14112(%rsi),%ymm8\nvfmadd231ps %ymm9,%ymm11,%ymm2\nvbroadcastss -112(%rdi),%ymm12\n"
"vbroadcastss -112(%r11),%ymm14\nvfmadd231ps %ymm8,%ymm11,%ymm1\nvfmadd231ps %ymm8,%ymm15,%ymm5\nvfmadd231ps %ymm9,%ymm15,%ymm6\nvmovups 14176-256*\\wrap(%rsi),%ymm8\nvfmadd231ps %ymm8,%ymm11,%ymm3\n"
"vfmadd231ps %ymm8,%ymm15,%ymm7\nvmovups 5120(%rsi),%ymm9\nvmovups 1024(%rsi),%ymm8\nvaddps %ymm9,%ymm14,%ymm11\nvaddps %ymm8,%ymm10,%ymm15\nvaddps %ymm8,%ymm13,%ymm8\nvaddps %ymm9,%ymm12,%ymm9\n"
"vfmadd231ps %ymm15,%ymm11,%ymm4\nvfmadd231ps %ymm9,%ymm8,%ymm0\n{disp32} vmovups 1056(%rsi),%ymm8\nvmovups 5152(%rsi),%ymm9\nvaddps %ymm9,%ymm14,%ymm11\nvaddps %ymm9,%ymm12,%ymm9\nvaddps %ymm8,%ymm13,%ymm15\n"
"vfmadd231ps %ymm15,%ymm9,%ymm1\nvmovups 1088(%rsi),%ymm9\nvaddps %ymm8,%ymm10,%ymm8\nvfmadd231ps %ymm8,%ymm11,%ymm5\n{disp32} vmovups 5184(%rsi),%ymm11\nvaddps %ymm11,%ymm14,%ymm15\nvaddps %ymm9,%ymm10,%ymm8\n"
"vaddps %ymm9,%ymm13,%ymm9\nvaddps %ymm11,%ymm12,%ymm11\nvfmadd231ps %ymm11,%ymm9,%ymm2\n{disp32} vmovups 5216-256*\\wrap(%rsi),%ymm11\n{vex3} vmovups 1120-256*\\wrap(%rsi),%ymm9\nvaddps %ymm11,%ymm14,%ymm14\n"
"vaddps %ymm9,%ymm13,%ymm13\nvfmadd231ps %ymm8,%ymm15,%ymm6\nvbroadcastss -96(%rdi),%ymm8\nvbroadcastss 24(%r11),%ymm15\nvaddps %ymm11,%ymm12,%ymm11\nvaddps %ymm9,%ymm10,%ymm9\nvfmadd231ps %ymm11,%ymm13,%ymm3\n"
"vfmadd231ps %ymm9,%ymm14,%ymm7\nvbroadcastss -32(%r11),%ymm10\nvbroadcastss 24(%rdi),%ymm9\n{vex3} vmovups 9760(%rsi),%ymm11\nvfmadd231ps %ymm11,%ymm9,%ymm1\n{vex3} vmovups 9728(%rsi),%ymm12\n"
"vfmadd231ps %ymm12,%ymm15,%ymm4\nvfmadd231ps %ymm12,%ymm9,%ymm0\n{vex3} vmovups 9792(%rsi),%ymm13\nvfmadd231ps %ymm11,%ymm15,%ymm5\nvfmadd231ps %ymm13,%ymm9,%ymm2\n{vex3} vmovups 9824-256*\\wrap(%rsi),%ymm11\n"
"{vex3} vmovups 13824(%rsi),%ymm12\nvfmadd231ps %ymm13,%ymm15,%ymm6\nvbroadcastss 88(%rdi),%ymm13\nvbroadcastss 88(%r11),%ymm14\nvfmadd231ps %ymm11,%ymm9,%ymm3\nvfmadd231ps %ymm11,%ymm15,%ymm7\n"
"{vex3} vmovups 13888(%rsi),%ymm9\nvfmadd231ps %ymm13,%ymm12,%ymm0\nvfmadd231ps %ymm14,%ymm12,%ymm4\nvmovups 13856(%rsi),%ymm11\n{disp32} vbroadcastss -96(%r11),%ymm12\nvfmadd231ps %ymm11,%ymm14,%ymm5\n"
"vfmadd231ps %ymm11,%ymm13,%ymm1\nvfmadd231ps %ymm9,%ymm14,%ymm6\n{disp32} vbroadcastss -32(%rdi),%ymm11\nvmovups 13920-256*\\wrap(%rsi),%ymm15\nvfmadd231ps %ymm15,%ymm13,%ymm3\nvfmadd231ps %ymm15,%ymm14,%ymm7\n"
"vfmadd231ps %ymm9,%ymm13,%ymm2\n{disp32} vmovups 2048(%rsi),%ymm9\n{disp32} vmovups 6144(%rsi),%ymm13\nvaddps %ymm13,%ymm12,%ymm14\nvaddps %ymm9,%ymm11,%ymm15\nvaddps %ymm9,%ymm10,%ymm9\nvaddps %ymm13,%ymm8,%ymm13\n"
"vfmadd231ps %ymm13,%ymm15,%ymm0\nvfmadd231ps %ymm9,%ymm14,%ymm4\nvmovups 6176(%rsi),%ymm9\nvmovups 2080(%rsi),%ymm13\nvaddps %ymm13,%ymm11,%ymm14\nvaddps %ymm9,%ymm12,%ymm15\nvaddps %ymm9,%ymm8,%ymm9\n"
"vfmadd231ps %ymm9,%ymm14,%ymm1\nvmovups 6208(%rsi),%ymm9\nvaddps %ymm9,%ymm12,%ymm14\nvaddps %ymm9,%ymm8,%ymm9\nvaddps %ymm13,%ymm10,%ymm13\nvfmadd231ps %ymm13,%ymm15,%ymm5\nvmovups 2112(%rsi),%ymm13\n"
"vaddps %ymm13,%ymm10,%ymm15\nvaddps %ymm13,%ymm11,%ymm13\nvfmadd231ps %ymm13,%ymm9,%ymm2\nvmovups 6240-256*\\wrap(%rsi),%ymm9\n{vex3} {disp32} vmovups 2144-256*\\wrap(%rsi),%ymm13\nvfmadd231ps %ymm15,%ymm14,%ymm6\n"
"vaddps %ymm13,%ymm11,%ymm11\nvaddps %ymm9,%ymm12,%ymm12\nvaddps %ymm9,%ymm8,%ymm8\nvbroadcastss 36(%r11),%ymm9\nvbroadcastss -104(%rdi),%ymm14\nvaddps %ymm13,%ymm10,%ymm10\nvfmadd231ps %ymm10,%ymm12,%ymm7\n"
"vfmadd231ps %ymm8,%ymm11,%ymm3\nvbroadcastss 36(%rdi),%ymm8\nvbroadcastss -40(%r11),%ymm10\n{disp32} vmovups 10528(%rsi),%ymm11\n{vex3} vmovups 10496(%rsi),%ymm12\nvfmadd231ps %ymm12,%ymm8,%ymm0\n"
"vfmadd231ps %ymm12,%ymm9,%ymm4\nvfmadd231ps %ymm11,%ymm9,%ymm5\nvfmadd231ps %ymm11,%ymm8,%ymm1\nvmovups 10560(%rsi),%ymm11\nvfmadd231ps %ymm11,%ymm8,%ymm2\nvfmadd231ps %ymm11,%ymm9,%ymm6\n"
"{disp32} vmovups 10592-256*\\wrap(%rsi),%ymm12\nvmovups 14592(%rsi),%ymm11\nvbroadcastss 100(%r11),%ymm13\nvbroadcastss 100(%rdi),%ymm15\nvfmadd231ps %ymm12,%ymm9,%ymm7\nvfmadd231ps %ymm12,%ymm8,%ymm3\n"
"vmovups 14656(%rsi),%ymm8\nvfmadd231ps %ymm13,%ymm11,%ymm4\nvfmadd231ps %ymm15,%ymm11,%ymm0\nvmovups 14624(%rsi),%ymm9\nvbroadcastss -40(%rdi),%ymm11\nvfmadd231ps %ymm9,%ymm13,%ymm5\nvfmadd231ps %ymm8,%ymm15,%ymm2\n"
"vfmadd231ps %ymm8,%ymm13,%ymm6\nvbroadcastss -104(%r11),%ymm8\n{vex3} vmovups 14688-256*\\wrap(%rsi),%ymm12\nvfmadd231ps %ymm9,%ymm15,%ymm1\nvfmadd231ps %ymm12,%ymm13,%ymm7\nvfmadd231ps %ymm12,%ymm15,%ymm3\n"
"vmovups 5632(%rsi),%ymm9\nvmovups 1536(%rsi),%ymm12\nvaddps %ymm12,%ymm10,%ymm13\nvaddps %ymm12,%ymm11,%ymm12\nvaddps %ymm9,%ymm8,%ymm15\nvaddps %ymm9,%ymm14,%ymm9\nvfmadd231ps %ymm15,%ymm13,%ymm4\n"
"vfmadd231ps %ymm9,%ymm12,%ymm0\n{disp32} vmovups 1568(%rsi),%ymm12\n{disp32} vmovups 5664(%rsi),%ymm9\nvaddps %ymm12,%ymm11,%ymm13\nvaddps %ymm12,%ymm10,%ymm15\nvaddps %ymm9,%ymm8,%ymm12\nvaddps %ymm9,%ymm14,%ymm9\n"
"vfmadd231ps %ymm9,%ymm13,%ymm1\nvfmadd231ps %ymm12,%ymm15,%ymm5\nvmovups 5696(%rsi),%ymm12\nvmovups 1600(%rsi),%ymm9\nvaddps %ymm9,%ymm11,%ymm13\nvaddps %ymm9,%ymm10,%ymm9\nvaddps %ymm12,%ymm8,%ymm15\n"
"vaddps %ymm12,%ymm14,%ymm12\nvfmadd231ps %ymm12,%ymm13,%ymm2\nvfmadd231ps %ymm15,%ymm9,%ymm6\nvmovups 5728-256*\\wrap(%rsi),%ymm9\n{vex3} vmovups 1632-256*\\wrap(%rsi),%ymm12\nvbroadcastss -28(%rdi),%ymm13\n"
"vbroadcastss 32(%r11),%ymm15\nvaddps %ymm9,%ymm14,%ymm14\nvaddps %ymm12,%ymm11,%ymm11\nvaddps %ymm12,%ymm10,%ymm10\nvaddps %ymm9,%ymm8,%ymm8\nvfmadd231ps %ymm11,%ymm14,%ymm3\nvbroadcastss -92(%r11),%ymm9\n"
"vbroadcastss 32(%rdi),%ymm11\nvfmadd231ps %ymm8,%ymm10,%ymm7\n{vex3} vmovups 10272(%rsi),%ymm8\n{vex3} vmovups 10240(%rsi),%ymm10\nvfmadd231ps %ymm10,%ymm11,%ymm0\nvfmadd231ps %ymm10,%ymm15,%ymm4\n"
"{vex3} vmovups 10304(%rsi),%ymm12\nvfmadd231ps %ymm8,%ymm15,%ymm5\nvfmadd231ps %ymm8,%ymm11,%ymm1\n{disp32} vmovups 10336-256*\\wrap(%rsi),%ymm8\n{vex3} {disp32} vmovups 14336(%rsi),%ymm10\n"
"vfmadd231ps %ymm8,%ymm11,%ymm3\nvfmadd231ps %ymm8,%ymm15,%ymm7\nvbroadcastss 96(%r11),%ymm8\nvbroadcastss 96(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm10,%ymm0\nvfmadd231ps %ymm8,%ymm10,%ymm4\n"
"vfmadd231ps %ymm12,%ymm11,%ymm2\nvfmadd231ps %ymm12,%ymm15,%ymm6\n{vex3} vmovups 14400(%rsi),%ymm10\nvfmadd231ps %ymm10,%ymm8,%ymm6\nvfmadd231ps %ymm10,%ymm14,%ymm2\n{vex3} vmovups 14368(%rsi),%ymm11\n"
"vbroadcastss -28(%r11),%ymm10\nvfmadd231ps %ymm11,%ymm8,%ymm5\nvbroadcastss -92(%rdi),%ymm12\n{vex3} vmovups 14432-256*\\wrap(%rsi),%ymm15\nvfmadd231ps %ymm11,%ymm14,%ymm1\nvfmadd231ps %ymm15,%ymm14,%ymm3\n"
"{disp32} vmovups 6400(%rsi),%ymm11\nvmovups 2304(%rsi),%ymm14\nvfmadd231ps %ymm15,%ymm8,%ymm7\nvaddps %ymm11,%ymm9,%ymm8\nvaddps %ymm14,%ymm10,%ymm15\nvaddps %ymm14,%ymm13,%ymm14\nvaddps %ymm11,%ymm12,%ymm11\n"
"vfmadd231ps %ymm11,%ymm14,%ymm0\nvfmadd231ps %ymm15,%ymm8,%ymm4\nvmovups 6432(%rsi),%ymm8\nvaddps %ymm8,%ymm9,%ymm11\nvaddps %ymm8,%ymm12,%ymm14\nvmovups 2336(%rsi),%ymm15\nvaddps %ymm15,%ymm13,%ymm8\n"
"vfmadd231ps %ymm8,%ymm14,%ymm1\nvmovups 6464(%rsi),%ymm14\nvaddps %ymm15,%ymm10,%ymm15\nvfmadd231ps %ymm15,%ymm11,%ymm5\nvmovups 2368(%rsi),%ymm8\nvaddps %ymm14,%ymm12,%ymm11\nvaddps %ymm8,%ymm13,%ymm15\n"
"vaddps %ymm14,%ymm9,%ymm14\nvaddps %ymm8,%ymm10,%ymm8\nvfmadd231ps %ymm8,%ymm14,%ymm6\nvfmadd231ps %ymm15,%ymm11,%ymm2\nvbroadcastss -88(%r11),%ymm11\nvbroadcastss 52(%rdi),%ymm8\nvmovups 2400-256*\\wrap(%rsi),%ymm14\n"
"{vex3} vmovups 6496-256*\\wrap(%rsi),%ymm15\nvaddps %ymm15,%ymm9,%ymm9\nvaddps %ymm14,%ymm10,%ymm10\nvfmadd231ps %ymm10,%ymm9,%ymm7\nvaddps %ymm14,%ymm13,%ymm13\nvaddps %ymm15,%ymm12,%ymm9\n"
"vfmadd231ps %ymm9,%ymm13,%ymm3\n{vex3} vmovups 11584(%rsi),%ymm10\nvbroadcastss -24(%rdi),%ymm12\n{vex3} vmovups 11520(%rsi),%ymm9\nvbroadcastss 52(%r11),%ymm13\nvfmadd231ps %ymm9,%ymm8,%ymm0\n"
"vfmadd231ps %ymm13,%ymm9,%ymm4\n{vex3} vmovups 11552(%rsi),%ymm9\nvfmadd231ps %ymm9,%ymm13,%ymm5\nvfmadd231ps %ymm9,%ymm8,%ymm1\nvmovups 11616-256*\\wrap(%rsi),%ymm14\n{vex3} vmovups 15360(%rsi),%ymm9\n"
"vfmadd231ps %ymm13,%ymm10,%ymm6\nvfmadd231ps %ymm10,%ymm8,%ymm2\nvbroadcastss 112(%r11),%ymm10\nvbroadcastss 112(%rdi),%ymm15\nvfmadd231ps %ymm14,%ymm8,%ymm3\nvfmadd231ps %ymm14,%ymm13,%ymm7\n"
"vfmadd231ps %ymm15,%ymm9,%ymm0\nvfmadd231ps %ymm10,%ymm9,%ymm4\n{vex3} vmovups 15424(%rsi),%ymm8\n{vex3} {disp32} vmovups 15392(%rsi),%ymm9\nvbroadcastss -88(%rdi),%ymm13\nvfmadd231ps %ymm8,%ymm15,%ymm2\n"
"vbroadcastss -24(%r11),%ymm14\nvfmadd231ps %ymm9,%ymm15,%ymm1\nvfmadd231ps %ymm9,%ymm10,%ymm5\n{vex3} vmovups 15456-256*\\wrap(%rsi),%ymm9\nvfmadd231ps %ymm8,%ymm10,%ymm6\nvfmadd231ps %ymm9,%ymm10,%ymm7\n"
"vfmadd231ps %ymm9,%ymm15,%ymm3\n{disp32} vmovups 6656(%rsi),%ymm8\n{disp32} vmovups 2560(%rsi),%ymm9\nvaddps %ymm8,%ymm11,%ymm10\nvaddps %ymm8,%ymm13,%ymm15\nvaddps %ymm9,%ymm12,%ymm8\nvaddps %ymm9,%ymm14,%ymm9\n"
"vfmadd231ps %ymm9,%ymm10,%ymm4\nvfmadd231ps %ymm8,%ymm15,%ymm0\nvmovups 2592(%rsi),%ymm8\n{disp32} vmovups 6688(%rsi),%ymm9\nvaddps %ymm9,%ymm11,%ymm10\nvaddps %ymm9,%ymm13,%ymm9\nvaddps %ymm8,%ymm12,%ymm15\n"
"vfmadd231ps %ymm15,%ymm9,%ymm1\n{disp32} vmovups 2624(%rsi),%ymm9\nvaddps %ymm8,%ymm14,%ymm8\nvfmadd231ps %ymm8,%ymm10,%ymm5\nvmovups 6720(%rsi),%ymm10\nvaddps %ymm9,%ymm12,%ymm15\nvaddps %ymm10,%ymm13,%ymm8\n"
"vfmadd231ps %ymm8,%ymm15,%ymm2\nvaddps %ymm10,%ymm11,%ymm10\nvaddps %ymm9,%ymm14,%ymm9\nvfmadd231ps %ymm9,%ymm10,%ymm6\nvmovups 6752-256*\\wrap(%rsi),%ymm8\n{vex3} vmovups 2656-256*\\wrap(%rsi),%ymm10\n"
"vaddps %ymm10,%ymm12,%ymm9\nvaddps %ymm8,%ymm13,%ymm12\nvbroadcastss -108(%rdi),%ymm13\nvaddps %ymm10,%ymm14,%ymm10\nvaddps %ymm8,%ymm11,%ymm8\nvbroadcastss 40(%r11),%ymm11\nvfmadd231ps %ymm8,%ymm10,%ymm7\n"
"{disp32} vbroadcastss -44(%r11),%ymm10\nvbroadcastss 40(%rdi),%ymm8\nvmovups 10784(%rsi),%ymm14\nvmovups 10752(%rsi),%ymm15\nvfmadd231ps %ymm12,%ymm9,%ymm3\nvfmadd231ps %ymm15,%ymm11,%ymm4\n"
"vfmadd231ps %ymm15,%ymm8,%ymm0\nvmovups 10816(%rsi),%ymm9\nvfmadd231ps %ymm14,%ymm11,%ymm5\nvfmadd231ps %ymm9,%ymm11,%ymm6\nvfmadd231ps %ymm9,%ymm8,%ymm2\n{vex3} vmovups 10848-256*\\wrap(%rsi),%ymm9\n"
"{vex3} vmovups 14848(%rsi),%ymm12\nvfmadd231ps %ymm14,%ymm8,%ymm1\nvbroadcastss 104(%r11),%ymm14\nvbroadcastss 104(%rdi),%ymm15\nvfmadd231ps %ymm9,%ymm11,%ymm7\nvfmadd231ps %ymm9,%ymm8,%ymm3\n"
"{vex3} vmovups 14912(%rsi),%ymm8\nvfmadd231ps %ymm14,%ymm12,%ymm4\nvfmadd231ps %ymm15,%ymm12,%ymm0\n{vex3} vmovups 14880(%rsi),%ymm9\nvbroadcastss -44(%rdi),%ymm11\nvfmadd231ps %ymm9,%ymm14,%ymm5\n"
"vfmadd231ps %ymm9,%ymm15,%ymm1\nvbroadcastss -108(%r11),%ymm9\nvmovups 14944-256*\\wrap(%rsi),%ymm12\nvfmadd231ps %ymm8,%ymm14,%ymm6\nvfmadd231ps %ymm8,%ymm15,%ymm2\nvfmadd231ps %ymm12,%ymm14,%ymm7\n"
"vmovups 5376(%rsi),%ymm8\nvmovups 1280(%rsi),%ymm14\nvfmadd231ps %ymm12,%ymm15,%ymm3\nvaddps %ymm14,%ymm11,%ymm12\nvaddps %ymm8,%ymm9,%ymm15\nvaddps %ymm8,%ymm13,%ymm8\nvaddps %ymm14,%ymm10,%ymm14\n"
"vfmadd231ps %ymm8,%ymm12,%ymm0\nvfmadd231ps %ymm14,%ymm15,%ymm4\nvmovups 1312(%rsi),%ymm8\nvaddps %ymm8,%ymm10,%ymm12\nvaddps %ymm8,%ymm11,%ymm14\n{disp32} vmovups 5408(%rsi),%ymm15\nvaddps %ymm15,%ymm13,%ymm8\n"
"vfmadd231ps %ymm8,%ymm14,%ymm1\nvmovups 1344(%rsi),%ymm14\nvaddps %ymm15,%ymm9,%ymm15\nvfmadd231ps %ymm15,%ymm12,%ymm5\n{disp32} vmovups 5440(%rsi),%ymm8\nvaddps %ymm8,%ymm9,%ymm12\nvaddps %ymm8,%ymm13,%ymm8\n"
"vaddps %ymm14,%ymm11,%ymm15\nvaddps %ymm14,%ymm10,%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm6\n{vex3} vmovups 1376-256*\\wrap(%rsi),%ymm12\n{disp32} vmovups 5472-256*\\wrap(%rsi),%ymm14\nvfmadd231ps %ymm15,%ymm8,%ymm2\n"
"vaddps %ymm12,%ymm11,%ymm8\nvaddps %ymm14,%ymm13,%ymm11\nvfmadd231ps %ymm11,%ymm8,%ymm3\nvbroadcastss 116(%r11),%ymm13\nvbroadcastss -16(%rdi),%ymm8\nvaddps %ymm14,%ymm9,%ymm9\nvaddps %ymm12,%ymm10,%ymm10\n"
"vfmadd231ps %ymm10,%ymm9,%ymm7\nvbroadcastss -80(%r11),%ymm11\nvbroadcastss 116(%rdi),%ymm9\n{vex3} vmovups 15648(%rsi),%ymm10\nvfmadd231ps %ymm10,%ymm13,%ymm5\n{vex3} vmovups 15616(%rsi),%ymm12\n"
"vfmadd231ps %ymm12,%ymm9,%ymm0\nvfmadd231ps %ymm10,%ymm9,%ymm1\n{vex3} vmovups 15680(%rsi),%ymm10\nvfmadd231ps %ymm12,%ymm13,%ymm4\nvfmadd231ps %ymm10,%ymm13,%ymm6\nvfmadd231ps %ymm10,%ymm9,%ymm2\n"
"{disp32} vbroadcastss 44(%rdi),%ymm10\n{disp32} vmovups 15712-256*\\wrap(%rsi),%ymm12\n{disp32} vbroadcastss 44(%r11),%ymm14\n{disp32} vmovups 11008(%rsi),%ymm15\nvfmadd231ps %ymm12,%ymm9,%ymm3\n"
"vfmadd231ps %ymm12,%ymm13,%ymm7\nvfmadd231ps %ymm15,%ymm10,%ymm0\nvfmadd231ps %ymm15,%ymm14,%ymm4\n{vex3} vmovups 11072(%rsi),%ymm9\n{vex3} vmovups 11040(%rsi),%ymm12\nvbroadcastss -80(%rdi),%ymm13\n"
"vfmadd231ps %ymm12,%ymm10,%ymm1\nvfmadd231ps %ymm12,%ymm14,%ymm5\nvfmadd231ps %ymm9,%ymm10,%ymm2\nvbroadcastss -16(%r11),%ymm12\n{vex3} vmovups 11104-256*\\wrap(%rsi),%ymm15\nvfmadd231ps %ymm9,%ymm14,%ymm6\n"
"vfmadd231ps %ymm15,%ymm14,%ymm7\nvfmadd231ps %ymm15,%ymm10,%ymm3\nvmovups 3072(%rsi),%ymm9\nvmovups 7168(%rsi),%ymm10\nvaddps %ymm9,%ymm12,%ymm14\nvaddps %ymm10,%ymm11,%ymm15\nvaddps %ymm10,%ymm13,%ymm10\n"
"vaddps %ymm9,%ymm8,%ymm9\nvfmadd231ps %ymm9,%ymm10,%ymm0\nvfmadd231ps %ymm15,%ymm14,%ymm4\nvmovups 3104(%rsi),%ymm10\nvmovups 7200(%rsi),%ymm9\nvaddps %ymm10,%ymm12,%ymm14\nvaddps %ymm9,%ymm13,%ymm15\n"
"vaddps %ymm10,%ymm8,%ymm10\nvfmadd231ps %ymm10,%ymm15,%ymm1\nvmovups 3136(%rsi),%ymm10\nvaddps %ymm9,%ymm11,%ymm9\nvfmadd231ps %ymm9,%ymm14,%ymm5\nvmovups 7232(%rsi),%ymm14\nvaddps %ymm14,%ymm11,%ymm15\n"
"vaddps %ymm10,%ymm12,%ymm9\nvfmadd231ps %ymm9,%ymm15,%ymm6\nvaddps %ymm10,%ymm8,%ymm10\nvaddps %ymm14,%ymm13,%ymm14\nvfmadd231ps %ymm14,%ymm10,%ymm2\n{vex3} vmovups 7264-256*\\wrap(%rsi),%ymm9\n"
"vmovups 3168-256*\\wrap(%rsi),%ymm10\nvaddps %ymm9,%ymm13,%ymm13\nvaddps %ymm10,%ymm8,%ymm8\nvfmadd231ps %ymm8,%ymm13,%ymm3\nvbroadcastss 48(%r11),%ymm14\nvbroadcastss -76(%r11),%ymm13\nvaddps %ymm10,%ymm12,%ymm8\n"
"vaddps %ymm9,%ymm11,%ymm9\nvfmadd231ps %ymm9,%ymm8,%ymm7\nvbroadcastss 48(%rdi),%ymm10\nvbroadcastss 108(%rdi),%ymm8\n{disp32} vmovups 11264(%rsi),%ymm9\nvfmadd231ps %ymm9,%ymm14,%ymm4\nvmovups 11328(%rsi),%ymm11\n"
"vfmadd231ps %ymm11,%ymm10,%ymm2\nvfmadd231ps %ymm11,%ymm14,%ymm6\n{vex3} {disp32} vmovups 11296(%rsi),%ymm12\nvfmadd231ps %ymm9,%ymm10,%ymm0\nvfmadd231ps %ymm12,%ymm10,%ymm1\nvmovups 11360-256*\\wrap(%rsi),%ymm9\n"
"{disp32} vbroadcastss -12(%rdi),%ymm11\nvfmadd231ps %ymm9,%ymm10,%ymm3\nvmovups 15104(%rsi),%ymm10\nvbroadcastss 108(%r11),%ymm15\nvfmadd231ps %ymm10,%ymm8,%ymm0\nvfmadd231ps %ymm15,%ymm10,%ymm4\n"
"vfmadd231ps %ymm9,%ymm14,%ymm7\nvfmadd231ps %ymm12,%ymm14,%ymm5\n{vex3} vmovups 15168(%rsi),%ymm9\nvbroadcastss -12(%r11),%ymm10\n{vex3} vmovups 15136(%rsi),%ymm12\nvfmadd231ps %ymm12,%ymm8,%ymm1\n"
"vfmadd231ps %ymm12,%ymm15,%ymm5\nvfmadd231ps %ymm9,%ymm8,%ymm2\nvbroadcastss -76(%rdi),%ymm12\n{vex3} vmovups 15200-256*\\wrap(%rsi),%ymm14\nvfmadd231ps %ymm9,%ymm15,%ymm6\nvfmadd231ps %ymm14,%ymm15,%ymm7\n"
"vmovups 7424(%rsi),%ymm9\n{disp32} vmovups 3328(%rsi),%ymm15\nvfmadd231ps %ymm14,%ymm8,%ymm3\nvaddps %ymm15,%ymm11,%ymm8\nvaddps %ymm9,%ymm12,%ymm14\nvaddps %ymm9,%ymm13,%ymm9\nvaddps %ymm15,%ymm10,%ymm15\n"
"vfmadd231ps %ymm15,%ymm9,%ymm4\nvfmadd231ps %ymm14,%ymm8,%ymm0\nvmovups 7456(%rsi),%ymm8\nvmovups 3360(%rsi),%ymm9\nvaddps %ymm9,%ymm10,%ymm14\nvaddps %ymm8,%ymm12,%ymm15\nvaddps %ymm9,%ymm11,%ymm9\n"
"vfmadd231ps %ymm9,%ymm15,%ymm1\nvmovups 3392(%rsi),%ymm9\nvaddps %ymm8,%ymm13,%ymm8\nvfmadd231ps %ymm8,%ymm14,%ymm5\nvaddps %ymm9,%ymm10,%ymm14\nvaddps %ymm9,%ymm11,%ymm9\nvmovups 7488(%rsi),%ymm8\n"
"vaddps %ymm8,%ymm12,%ymm15\nvaddps %ymm8,%ymm13,%ymm8\nvfmadd231ps %ymm8,%ymm14,%ymm6\nvfmadd231ps %ymm15,%ymm9,%ymm2\n{disp32} vmovups 3424-256*\\wrap(%rsi),%ymm9\n{vex3} vmovups 7520-256*\\wrap(%rsi),%ymm8\n"
"vaddps %ymm8,%ymm12,%ymm12\nvaddps %ymm9,%ymm11,%ymm11\nvfmadd231ps %ymm11,%ymm12,%ymm3\nvbroadcastss 60(%r11),%ymm14\nvbroadcastss -120(%rdi),%ymm12\nvaddps %ymm9,%ymm10,%ymm9\nvaddps %ymm8,%ymm13,%ymm8\n"
"vfmadd231ps %ymm8,%ymm9,%ymm7\nvbroadcastss -56(%r11),%ymm10\nvbroadcastss 60(%rdi),%ymm9\n{vex3} vmovups 12064(%rsi),%ymm8\n{vex3} vmovups 12032(%rsi),%ymm11\nvfmadd231ps %ymm11,%ymm9,%ymm0\n"
"vfmadd231ps %ymm11,%ymm14,%ymm4\n{vex3} vmovups 12096(%rsi),%ymm13\nvfmadd231ps %ymm8,%ymm9,%ymm1\nvfmadd231ps %ymm8,%ymm14,%ymm5\nvfmadd231ps %ymm13,%ymm9,%ymm2\n{vex3} vmovups 12128-256*\\wrap(%rsi),%ymm8\n"
"{disp32} vmovups 16128(%rsi),%ymm11\nvfmadd231ps %ymm13,%ymm14,%ymm6\nvbroadcastss 124(%r11),%ymm13\nvbroadcastss 124(%rdi),%ymm15\nvfmadd231ps %ymm15,%ymm11,%ymm0\nvfmadd231ps %ymm8,%ymm9,%ymm3\n"
"vfmadd231ps %ymm8,%ymm14,%ymm7\nvfmadd231ps %ymm13,%ymm11,%ymm4\nvmovups 16192(%rsi),%ymm8\nvmovups 16160(%rsi),%ymm9\n{disp32} vbroadcastss -56(%rdi),%ymm11\nvfmadd231ps %ymm9,%ymm13,%ymm5\n"
"vfmadd231ps %ymm9,%ymm15,%ymm1\nvfmadd231ps %ymm8,%ymm13,%ymm6\nvbroadcastss -120(%r11),%ymm9\nvmovups 16224-256*\\wrap(%rsi),%ymm14\nvfmadd231ps %ymm8,%ymm15,%ymm2\nvfmadd231ps %ymm14,%ymm13,%ymm7\n"
"vfmadd231ps %ymm14,%ymm15,%ymm3\nvmovups 4608(%rsi),%ymm8\nvmovups 512(%rsi),%ymm13\nvaddps %ymm8,%ymm12,%ymm14\nvaddps %ymm8,%ymm9,%ymm15\nvaddps %ymm13,%ymm10,%ymm8\nvaddps %ymm13,%ymm11,%ymm13\n"
"vfmadd231ps %ymm13,%ymm14,%ymm0\nvfmadd231ps %ymm8,%ymm15,%ymm4\nvmovups 544(%rsi),%ymm8\nvaddps %ymm8,%ymm11,%ymm13\nvaddps %ymm8,%ymm10,%ymm14\nvmovups 4640(%rsi),%ymm15\nvaddps %ymm15,%ymm12,%ymm8\n"
"vfmadd231ps %ymm8,%ymm13,%ymm1\n{disp32} vmovups 576(%rsi),%ymm13\nvaddps %ymm15,%ymm9,%ymm15\nvfmadd231ps %ymm15,%ymm14,%ymm5\nvmovups 4672(%rsi),%ymm8\nvaddps %ymm8,%ymm12,%ymm14\nvaddps %ymm13,%ymm11,%ymm15\n"
"vaddps %ymm8,%ymm9,%ymm8\nvaddps %ymm13,%ymm10,%ymm13\nvfmadd231ps %ymm13,%ymm8,%ymm6\nvfmadd231ps %ymm15,%ymm14,%ymm2\n{vex3} {disp32} vmovups 608-256*\\wrap(%rsi),%ymm8\nvmovups 4704-256*\\wrap(%rsi),%ymm13\n"
"vaddps %ymm8,%ymm11,%ymm11\nvaddps %ymm13,%ymm12,%ymm12\nvfmadd231ps %ymm12,%ymm11,%ymm3\nvbroadcastss -128(%rdi),%ymm14\nvbroadcastss 56(%rdi),%ymm11\nvaddps %ymm8,%ymm10,%ymm8\nvaddps %ymm13,%ymm9,%ymm9\n"
"vfmadd231ps %ymm9,%ymm8,%ymm7\n{vex3} vmovups 11872-256*\\wrap(%rsi),%ymm10\n{vex3} vmovups 11776(%rsi),%ymm8\nvbroadcastss 56(%r11),%ymm9\n{vex3} vmovups 11808(%rsi),%ymm12\nvbroadcastss -64(%rdi),%ymm13\n"
"vfmadd231ps %ymm9,%ymm10,%ymm7\nvfmadd231ps %ymm12,%ymm9,%ymm5\nvfmadd231ps %ymm8,%ymm11,%ymm0\nvfmadd231ps %ymm10,%ymm11,%ymm3\n{vex3} vmovups 11840(%rsi),%ymm10\n{vex3} vmovups 15872(%rsi),%ymm15\n"
"vfmadd231ps %ymm10,%ymm11,%ymm2\nvfmadd231ps %ymm9,%ymm8,%ymm4\nvbroadcastss 120(%rdi),%ymm8\nvfmadd231ps %ymm10,%ymm9,%ymm6\nvbroadcastss 120(%r11),%ymm9\n{vex3} vmovups 15936(%rsi),%ymm10\n"
"vfmadd231ps %ymm12,%ymm11,%ymm1\nvbroadcastss -128(%r11),%ymm11\nvfmadd231ps %ymm9,%ymm15,%ymm4\nvfmadd231ps %ymm10,%ymm8,%ymm2\nvfmadd231ps %ymm10,%ymm9,%ymm6\n{vex3} vmovups 15904(%rsi),%ymm10\n"
"{vex3} vmovups 4096(%rsi),%ymm12\nvfmadd231ps %ymm8,%ymm15,%ymm0\nvaddps %ymm12,%ymm14,%ymm15\nvaddps %ymm12,%ymm11,%ymm12\nvfmadd231ps %ymm10,%ymm9,%ymm5\nvfmadd231ps %ymm10,%ymm8,%ymm1\n"
"vmovups 15968-256*\\wrap(%rsi),%ymm10\nvfmadd231ps %ymm10,%ymm9,%ymm7\nvfmadd231ps %ymm10,%ymm8,%ymm3\n{disp32} vbroadcastss -64(%r11),%ymm8\n{vex3} {disp32} vmovups 0(%rsi),%ymm9\nvaddps %ymm9,%ymm13,%ymm10\n"
"vfmadd231ps %ymm10,%ymm15,%ymm0\n{disp32} \\st %ymm0,0(%rdx)\nvaddps %ymm9,%ymm8,%ymm9\nvfmadd231ps %ymm9,%ymm12,%ymm4\n.if \\wrap\n\\st %ymm4,0(%rax)\n.else\n{vex3} \\st %ymm4,0(%rax)\n.endif\nvmovups 32(%rsi),%ymm10\n"
"vaddps %ymm10,%ymm13,%ymm9\n{disp32} vmovups 4128(%rsi),%ymm12\nvaddps %ymm12,%ymm14,%ymm15\nvfmadd231ps %ymm15,%ymm9,%ymm1\n.if \\wrap\n\\st %ymm1,32(%rdx)\n.else\n{vex3} \\st %ymm1,32(%rdx)\n.endif\n"
"vaddps %ymm12,%ymm11,%ymm9\nvaddps %ymm10,%ymm8,%ymm10\nvfmadd231ps %ymm10,%ymm9,%ymm5\n\\st %ymm5,32(%rax)\nvmovups 64(%rsi),%ymm9\nvaddps %ymm9,%ymm13,%ymm10\n.if \\wrap\nvmovups 4160(%rsi),%ymm12\n.else\n"
"{vex3} vmovups 4160(%rsi),%ymm12\n.endif\nvaddps %ymm12,%ymm14,%ymm15\nvfmadd231ps %ymm15,%ymm10,%ymm2\n\\edge %ymm2,64(%rdx)\nvaddps %ymm12,%ymm11,%ymm10\nvaddps %ymm9,%ymm8,%ymm9\nvfmadd231ps %ymm9,%ymm10,%ymm6\n"
"\\edge %ymm6,64(%rax)\nvmovups 96-256*\\wrap(%rsi),%ymm10\nvaddps %ymm10,%ymm8,%ymm8\nvmovaps 0(%r8),%ymm9\nvmovups 4192-256*\\wrap(%rsi),%ymm12\nvaddps %ymm12,%ymm14,%ymm14\nvaddps %ymm10,%ymm13,%ymm10\nsubq $8,%rcx\n"
"vfmadd231ps %ymm10,%ymm14,%ymm3\n\\edge %ymm3,96-256*\\wrap(%rdx)\nvaddps %ymm12,%ymm11,%ymm10\nvbroadcastss 4(%rcx),%ymm11\nvmovaps 32(%r8),%ymm12\nvfmadd231ps %ymm10,%ymm8,%ymm7\n"
"{disp32} \\edge %ymm7,96-256*\\wrap(%rax)\ndecl %r9d\njz 8f\nvbroadcastss 0(%rcx),%ymm8\nvsubps %ymm8,%ymm9,%ymm0\nvmovaps 96(%r8),%ymm10\nvsubps %ymm8,%ymm12,%ymm1\nvsubps %ymm11,%ymm12,%ymm5\nvmovaps 64(%r8),%ymm12\n"
"vsubps %ymm8,%ymm12,%ymm2\nsubq $512,%rdx\nsubq $512,%r11\nsubq $512,%rdi\nvsubps %ymm11,%ymm10,%ymm7\nleaq -512(%rax),%rax\nvsubps %ymm11,%ymm12,%ymm6\nvsubps %ymm11,%ymm9,%ymm4\nvsubps %ymm8,%ymm10,%ymm3\njmp 1b\n8:\n"
"decl %r10d\njz 9f\naddq $15744,%rdi\naddq $15744+256*(1-\\wrap),%rdx\naddq $256,%rcx\n.if \\wrap\nsubq $128,%rsi\nsubq $128,%r8\n.else\naddq $128,%rsi\naddq $128,%r8\n.endif\nvmovaps 0(%r8),%ymm0\nvmovaps 32(%r8),%ymm1\n"
"vmovaps 64(%r8),%ymm2\nvmovaps 96(%r8),%ymm3\n.if \\wrap\njmp .Lnormal64\n.else\njmp 5b\n.endif\n9:\n.if \\cached==0\nsfence\n.endif\nvstmxcsr -4(%rsp)\ntestb $9,-4(%rsp)\njnz .Lwarn\nvzeroupper\nret\n.endm\n.p2align 7\n"
".type wp_panel_qf, @function\nwp_panel_qf:\nPANEL_qf vmovntps, 0\n.size wp_panel_qf, .-wp_panel_qf\n.pushsection .bss.wsdraw,\"aw\",@nobits\n.p2align 12\nWS_qf: .zero 36864\n.popsection\n.pushsection .rodata\n.p2align 5\n"
".Ltwo_w: .fill 8,4,0x40000000\n.Ltol: .float 10.125\n.Laxis_mask: .long 0x60000000\n.popsection\n.text\n.p2align 7\n.globl challenge_gemm\n.type challenge_gemm,@function\nchallenge_gemm:\nendbr64\nleal -64(%rcx),%eax\n"
"leal -64(%r8),%r10d\nleal -64(%r9),%r11d\norl %r10d,%eax\norl %r11d,%eax\njnz wide64\nstmxcsr -4(%rsp)\nmovl -4(%rsp),%eax\nandl $0x7f80,%eax\ncmpl $0x1f80,%eax\njnz wide64\nleaq WS_qf(%rip),%r8\nmovq %r8,%rax\n"
"leal 24576(%rsi),%r10d\nxorq %rsi,%rax\nshrl $12,%r10d\nshrq $23,%rax\nmovl %r8d,%r11d\nandl $28,%eax\nshrl $12,%r11d\nmovl $0x73516240,%r9d\nshrxl %eax,%r9d,%eax\nleal -128(%rsi),%r9d\nxorl %r10d,%eax\nandl $4032,%r9d\n"
"subl %r11d,%eax\nandl $7,%eax\nshll $12,%eax\norl %r9d,%eax\naddq %rax,%r8\nmovq %rdi,%rcx\nleaq 288(%r8),%r9\nmovl $16,%eax\nvxorps %xmm14,%xmm14,%xmm14\nvxorps %xmm15,%xmm15,%xmm15\n.p2align 6\n.Lrows:\n"
"vmovups 0(%rcx),%ymm8\nvmovups 64(%rcx),%ymm9\nvmulps %ymm8,%ymm9,%ymm0\nvsubps %ymm9,%ymm8,%ymm8\nvpmaxud %ymm8,%ymm14,%ymm14\nvmulps %ymm8,%ymm8,%ymm4\nvmovups 256(%rcx),%ymm10\nvmovups 320(%rcx),%ymm11\n"
"vmulps %ymm10,%ymm11,%ymm1\nvsubps %ymm11,%ymm10,%ymm10\nvpmaxud %ymm10,%ymm14,%ymm14\nvmulps %ymm10,%ymm10,%ymm5\nvmovups 512(%rcx),%ymm12\nvmovups 576(%rcx),%ymm13\nvmulps %ymm12,%ymm13,%ymm2\n"
"vsubps %ymm13,%ymm12,%ymm12\nvpmaxud %ymm12,%ymm14,%ymm14\nvmulps %ymm12,%ymm12,%ymm6\nvmovups 768(%rcx),%ymm8\nvmovups 832(%rcx),%ymm9\nvmulps %ymm8,%ymm9,%ymm3\nvsubps %ymm9,%ymm8,%ymm8\nvpmaxud %ymm8,%ymm14,%ymm14\n"
"vmulps %ymm8,%ymm8,%ymm7\nvmovups 32(%rcx),%ymm8\nvmovups 96(%rcx),%ymm9\nvfmadd231ps %ymm8,%ymm9,%ymm0\nvsubps %ymm9,%ymm8,%ymm8\nvpmaxud %ymm8,%ymm14,%ymm14\nvfmadd231ps %ymm8,%ymm8,%ymm4\nvmovups 288(%rcx),%ymm10\n"
"vmovups 352(%rcx),%ymm11\nvfmadd231ps %ymm10,%ymm11,%ymm1\nvsubps %ymm11,%ymm10,%ymm10\nvpmaxud %ymm10,%ymm14,%ymm14\nvfmadd231ps %ymm10,%ymm10,%ymm5\nvmovups 544(%rcx),%ymm12\nvmovups 608(%rcx),%ymm13\n"
"vfmadd231ps %ymm12,%ymm13,%ymm2\nvsubps %ymm13,%ymm12,%ymm12\nvpmaxud %ymm12,%ymm14,%ymm14\nvfmadd231ps %ymm12,%ymm12,%ymm6\nvmovups 800(%rcx),%ymm8\nvmovups 864(%rcx),%ymm9\nvfmadd231ps %ymm8,%ymm9,%ymm3\n"
"vsubps %ymm9,%ymm8,%ymm8\nvpmaxud %ymm8,%ymm14,%ymm14\nvfmadd231ps %ymm8,%ymm8,%ymm7\nvunpcklps %ymm1,%ymm0,%ymm8\nvunpckhps %ymm1,%ymm0,%ymm0\nvaddps %ymm8,%ymm0,%ymm0\nvunpcklps %ymm3,%ymm2,%ymm8\n"
"vunpckhps %ymm3,%ymm2,%ymm2\nvaddps %ymm8,%ymm2,%ymm2\nvblendps $204,%ymm2,%ymm0,%ymm8\nvshufps $78,%ymm2,%ymm0,%ymm0\nvaddps %ymm8,%ymm0,%ymm0\nvextractf128 $1,%ymm0,%xmm8\nvaddps %xmm8,%xmm0,%xmm0\n"
"vmovaps %xmm0,(%r9)\nvunpcklps %ymm5,%ymm4,%ymm8\nvunpckhps %ymm5,%ymm4,%ymm4\nvaddps %ymm8,%ymm4,%ymm4\nvunpcklps %ymm7,%ymm6,%ymm8\nvunpckhps %ymm7,%ymm6,%ymm6\nvaddps %ymm8,%ymm6,%ymm6\n"
"vblendps $204,%ymm6,%ymm4,%ymm8\nvshufps $78,%ymm6,%ymm4,%ymm4\nvaddps %ymm8,%ymm4,%ymm4\nvextractf128 $1,%ymm4,%xmm8\nvaddps %xmm8,%xmm4,%xmm4\nvfmadd231ps .Ltwo_w(%rip),%xmm0,%xmm4\nvpmaxud %xmm4,%xmm15,%xmm15\n"
"addq $1024,%rcx\naddq $16,%r9\ndecl %eax\njnz .Lrows\nvpslld $1,%ymm14,%ymm14\nvpsrld $1,%ymm14,%ymm14\nvextracti128 $1,%ymm14,%xmm8\nvpmaxud %xmm8,%xmm14,%xmm14\nvpshufd $78,%xmm14,%xmm8\nvpmaxud %xmm8,%xmm14,%xmm14\n"
"vpshufd $177,%xmm14,%xmm8\nvpmaxud %xmm8,%xmm14,%xmm14\nvpshufd $78,%xmm15,%xmm8\nvpmaxud %xmm8,%xmm15,%xmm15\nvpshufd $177,%xmm15,%xmm8\nvpmaxud %xmm8,%xmm15,%xmm15\nvmovd %xmm14,%r10d\nvmovd %xmm15,%r11d\n"
"leaq 128(%rsi),%rcx\nleaq 128(%r8),%r9\nvxorps %xmm14,%xmm14,%xmm14\nvxorps %xmm15,%xmm15,%xmm15\n.Lcols:\nvxorps %xmm0,%xmm0,%xmm0\nvxorps %xmm1,%xmm1,%xmm1\nvxorps %xmm2,%xmm2,%xmm2\nvxorps %xmm3,%xmm3,%xmm3\n"
"vxorps %xmm4,%xmm4,%xmm4\nvxorps %xmm5,%xmm5,%xmm5\nvxorps %xmm6,%xmm6,%xmm6\nvxorps %xmm7,%xmm7,%xmm7\nvxorps %xmm8,%xmm8,%xmm8\nvxorps %xmm9,%xmm9,%xmm9\nvxorps %xmm10,%xmm10,%xmm10\nvxorps %xmm11,%xmm11,%xmm11\n"
"movl $8,%eax\n.p2align 6\n.Lpcols:\nvmovups 0(%rcx),%ymm12\nvmovups 4096(%rcx),%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm0\nvaddps %ymm13,%ymm12,%ymm12\nvpmaxud %ymm12,%ymm14,%ymm14\nvfmadd231ps %ymm12,%ymm12,%ymm4\n"
"vmovups 32(%rcx),%ymm12\nvmovups 4128(%rcx),%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm1\nvaddps %ymm13,%ymm12,%ymm12\nvpmaxud %ymm12,%ymm14,%ymm14\nvfmadd231ps %ymm12,%ymm12,%ymm5\nvmovups 64(%rcx),%ymm12\n"
"vmovups 4160(%rcx),%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm2\nvaddps %ymm13,%ymm12,%ymm12\nvpmaxud %ymm12,%ymm14,%ymm14\nvfmadd231ps %ymm12,%ymm12,%ymm6\nvmovups 96(%rcx),%ymm12\nvmovups 4192(%rcx),%ymm13\n"
"vfnmadd231ps %ymm12,%ymm13,%ymm3\nvaddps %ymm13,%ymm12,%ymm12\nvpmaxud %ymm12,%ymm14,%ymm14\nvfmadd231ps %ymm12,%ymm12,%ymm7\nvmovups 2048(%rcx),%ymm12\nvmovups 6144(%rcx),%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm8\n"
"vaddps %ymm13,%ymm12,%ymm12\nvpmaxud %ymm12,%ymm14,%ymm14\nvfmadd231ps %ymm12,%ymm12,%ymm4\nvmovups 2080(%rcx),%ymm12\nvmovups 6176(%rcx),%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm9\nvaddps %ymm13,%ymm12,%ymm12\n"
"vpmaxud %ymm12,%ymm14,%ymm14\nvfmadd231ps %ymm12,%ymm12,%ymm5\nvmovups 2112(%rcx),%ymm12\nvmovups 6208(%rcx),%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm10\nvaddps %ymm13,%ymm12,%ymm12\nvpmaxud %ymm12,%ymm14,%ymm14\n"
"vfmadd231ps %ymm12,%ymm12,%ymm6\nvmovups 2144(%rcx),%ymm12\nvmovups 6240(%rcx),%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm11\nvaddps %ymm13,%ymm12,%ymm12\nvpmaxud %ymm12,%ymm14,%ymm14\nvfmadd231ps %ymm12,%ymm12,%ymm7\n"
"addq $256,%rcx\ndecl %eax\njnz .Lpcols\naddq $2048,%rcx\nvaddps %ymm8,%ymm0,%ymm0\nvaddps %ymm9,%ymm1,%ymm1\nvaddps %ymm10,%ymm2,%ymm2\nvaddps %ymm11,%ymm3,%ymm3\nvfmadd231ps .Ltwo_w(%rip),%ymm0,%ymm4\n"
"vmovaps %ymm0,0(%r9)\nvpmaxud %ymm4,%ymm15,%ymm15\nvfmadd231ps .Ltwo_w(%rip),%ymm1,%ymm5\nvmovaps %ymm1,32(%r9)\nvpmaxud %ymm5,%ymm15,%ymm15\nvfmadd231ps .Ltwo_w(%rip),%ymm2,%ymm6\nvmovaps %ymm2,64(%r9)\n"
"vpmaxud %ymm6,%ymm15,%ymm15\nvfmadd231ps .Ltwo_w(%rip),%ymm3,%ymm7\nvmovaps %ymm3,96(%r9)\nvpmaxud %ymm7,%ymm15,%ymm15\ncmpq %r8,%r9\nje .Lfinish\nsubq $128,%r9\nmovq %rsi,%rcx\njmp .Lcols\n.Lfinish:\n"
"vpslld $1,%ymm14,%ymm14\nvpsrld $1,%ymm14,%ymm14\nvextracti128 $1,%ymm14,%xmm8\nvpmaxud %xmm8,%xmm14,%xmm14\nvpshufd $78,%xmm14,%xmm8\nvpmaxud %xmm8,%xmm14,%xmm14\nvpshufd $177,%xmm14,%xmm8\n"
"vpmaxud %xmm8,%xmm14,%xmm14\nvextracti128 $1,%ymm15,%xmm8\nvpmaxud %xmm8,%xmm15,%xmm15\nvpshufd $78,%xmm15,%xmm8\nvpmaxud %xmm8,%xmm15,%xmm15\nvpshufd $177,%xmm15,%xmm8\nvpmaxud %xmm8,%xmm15,%xmm15\nvmovd %xmm14,%r9d\n"
"vmovd %xmm15,%eax\ncmpl $0x6c800000,%eax\nja .Lretry\ncmpl $0x6c800000,%r11d\nja .Lretry\nvmovd %r11d,%xmm4\nvmovd %r10d,%xmm5\nsubl $0x2c000000,%r10d\ncmpl $0x28000000,%r10d\nja .Lretry\nsubl $0x2c000000,%r9d\n"
"cmpl $0x28000000,%r9d\nja .Lretry\nvaddss %xmm15,%xmm4,%xmm4\nvmulss %xmm14,%xmm5,%xmm5\nvmulss .Ltol(%rip),%xmm5,%xmm5\nvucomiss %xmm4,%xmm5\njbe .Lretry\nmovq %rdi,-16(%rsp)\nmovq %rsi,-24(%rsp)\nmovq %rdx,-32(%rsp)\n"
"vmovaps %ymm0,256(%r8)\nvpbroadcastd .Laxis_mask(%rip),%ymm15\nleaq 128(%rdi),%rcx\nleaq 8192(%rsi),%r9\nmovl $32,%eax\nvxorps %xmm0,%xmm0,%xmm0\nvxorps %xmm1,%xmm1,%xmm1\nvxorps %xmm2,%xmm2,%xmm2\n"
"vxorps %xmm3,%xmm3,%xmm3\nvxorps %xmm4,%xmm4,%xmm4\nvxorps %xmm5,%xmm5,%xmm5\nvxorps %xmm6,%xmm6,%xmm6\nvxorps %xmm7,%xmm7,%xmm7\n.p2align 6\n.Laxes:\nvpand 0(%rcx),%ymm15,%ymm8\nvpand 32(%rcx),%ymm15,%ymm9\n"
"vpand 64(%rcx),%ymm15,%ymm10\nvpand 96(%rcx),%ymm15,%ymm11\nvpmaxud %ymm8,%ymm0,%ymm0\nvpmaxud %ymm9,%ymm1,%ymm1\nvpmaxud %ymm10,%ymm2,%ymm2\nvpmaxud %ymm11,%ymm3,%ymm3\nvpand 256(%rcx),%ymm15,%ymm8\n"
"vpand 288(%rcx),%ymm15,%ymm9\nvpand 320(%rcx),%ymm15,%ymm10\nvpand 352(%rcx),%ymm15,%ymm11\nvpmaxud %ymm8,%ymm4,%ymm4\nvpmaxud %ymm9,%ymm5,%ymm5\nvpmaxud %ymm10,%ymm6,%ymm6\nvpmaxud %ymm11,%ymm7,%ymm7\n"
"vpand 0(%r9),%ymm15,%ymm8\nvpand 32(%r9),%ymm15,%ymm9\nvpand 64(%r9),%ymm15,%ymm10\nvpand 96(%r9),%ymm15,%ymm11\nvpmaxud %ymm8,%ymm0,%ymm0\nvpmaxud %ymm9,%ymm1,%ymm1\nvpmaxud %ymm10,%ymm2,%ymm2\n"
"vpmaxud %ymm11,%ymm3,%ymm3\nvpand 128(%r9),%ymm15,%ymm8\nvpand 160(%r9),%ymm15,%ymm9\nvpand 192(%r9),%ymm15,%ymm10\nvpand 224(%r9),%ymm15,%ymm11\nvpmaxud %ymm8,%ymm4,%ymm4\nvpmaxud %ymm9,%ymm5,%ymm5\n"
"vpmaxud %ymm10,%ymm6,%ymm6\nvpmaxud %ymm11,%ymm7,%ymm7\naddq $512,%rcx\naddq $256,%r9\ndecl %eax\njnz .Laxes\nvpmaxud %ymm4,%ymm0,%ymm0\nvpmaxud %ymm5,%ymm1,%ymm1\nvpmaxud %ymm6,%ymm2,%ymm2\nvpmaxud %ymm7,%ymm3,%ymm3\n"
"vpmaxud %ymm2,%ymm0,%ymm0\nvpmaxud %ymm3,%ymm1,%ymm1\nvpmaxud %ymm1,%ymm0,%ymm0\nvpcmpeqd %ymm15,%ymm0,%ymm0\nvptest %ymm0,%ymm0\njnz .Lretry\nvmovaps 0(%r8),%ymm0\nvmovaps 32(%r8),%ymm1\nvmovaps 64(%r8),%ymm2\n"
"vmovaps 96(%r8),%ymm3\nleaq 288(%r8),%rcx\ntestb $63,%dl\njz wp_panel_qf\ntestb $31,%dl\njz .Lwrap31\njmp .Lcached31\n.Lretry:\nmovl $64,%ecx\nmovl $64,%r8d\nmovl $64,%r9d\nvzeroupper\njmp wide64\n"
".size challenge_gemm,.-challenge_gemm\n.p2align 7\n.type cached_qf,@function\ncached_qf:\n.Lcached31:\nPANEL_qf vmovups,1,0,vmovups\n.p2align 7\n.Lwrap31:\naddq $160,%rsi\naddq $160,%rdx\naddq $160,%r8\n"
"vmovaps 0(%r8),%ymm0\nvmovaps 32(%r8),%ymm1\nvmovaps 64(%r8),%ymm2\nvmovaps 96(%r8),%ymm3\nPANEL_qf vmovntps,0,1,vmovntps\n.size cached_qf,.-cached_qf\n.p2align 5\n.Lwarn:\nmovq -32(%rsp),%rdx\nvxorps %xmm0,%xmm0,%xmm0\n"
"vxorps %xmm1,%xmm1,%xmm1\nvxorps %xmm2,%xmm2,%xmm2\nvxorps %xmm3,%xmm3,%xmm3\nxorl %ecx,%ecx\n.p2align 5\n.Lscan:\nvmovups 0(%rdx,%rcx),%ymm4\nvpslld $1,%ymm4,%ymm4\nvmovups 32(%rdx,%rcx),%ymm5\nvpslld $1,%ymm5,%ymm5\n"
"vmovups 64(%rdx,%rcx),%ymm6\nvpslld $1,%ymm6,%ymm6\nvmovups 96(%rdx,%rcx),%ymm7\nvpslld $1,%ymm7,%ymm7\nvpmaxud %ymm4,%ymm0,%ymm0\nvpmaxud %ymm5,%ymm1,%ymm1\nvpmaxud %ymm6,%ymm2,%ymm2\nvpmaxud %ymm7,%ymm3,%ymm3\n"
"addq $128,%rcx\ncmpq $16384,%rcx\njne .Lscan\nvpmaxud %ymm2,%ymm0,%ymm0\nvpmaxud %ymm3,%ymm1,%ymm1\nvpmaxud %ymm1,%ymm0,%ymm0\nvpcmpeqd %ymm4,%ymm4,%ymm4\nvpsrld $24,%ymm4,%ymm4\nvpsrld $24,%ymm0,%ymm0\n"
"vpcmpeqd %ymm4,%ymm0,%ymm0\nvptest %ymm0,%ymm0\njnz .Lnonfinite\nvzeroupper\nret\n.Lnonfinite:\nmovq -16(%rsp),%rdi\nmovq -24(%rsp),%rsi\njmp .Lretry\n"
);
#else
void challenge_gemm(const float *A,const float *B,float *C,int M,int N,int K){wide64(A,B,C,M,N,K);}
#endif
