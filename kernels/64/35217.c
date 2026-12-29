/* Terry-Ding, MIT. Unpacked rotating mixed 5x16 for N=64.
 * The two rows using both paired sites change with K. The optional
 * fifth row uses only one paired site each time. All other terms use
 * conventional dot products. No reliance on prior scratch or calls.
 * Paired multiply idea and six-temporary scheduling were also used in
 * our internal N=128 investigation. Balanced fallback and upstream MIT
 * notices from our #34957. The earlier schedule notes are historical.
 */
/* The two ordinary products in every fully direct row are
 * interleaved with the work of the other rows. 0 outer groups
 * have optional paired sites. */
#define WAVE_ACTIVE 0
/* Terry-Ding. Combined projections with simultaneous exact input maxima.
 * Joint A/B traversal was also used by Violet Turner #34540 and
 * SohaibAli9 #34848 (MIT). This pass uses an independent register schedule.
 * The paired input bound, flatness and projection checks remain in place. */
/* Terry-Ding, MIT. Derived from our #34321. Bound all computed row and
 * column corrections before starting a paired dot product. Keep every
 * earlier scale and flatness check and the direct 16-term fallback. */
/* @Terry-Ding. Select between streaming stores and unaligned regular
 * stores after forming the shared projection panels. The numerical
 * safety checks are independent of matrix alignment. */
/* MIT. Revised by @Terry-Ding. Integer distance screen and eight-row projection variants using the Lexovian #29330 (MIT) panel and xi arithmetic. Original notices below. */
/* MIT. @Terry-Ding. Adapted 2x32 FP32 panel from Lexovian #29330.
 * New paired projection pass, store selection, balanced reduction fallback.
 * Historical implementation notes and credits retained below. */
/* WERR Zen 3 Milan N=64 v41 (inline 4-instr 1-cycle Higham guard replacing C wrapper on #29318 kamenlevi / #26516 saatvik-viniak / #26426 tcb_dna / #25127/#29246 isultanov / #16920 Lexovian, MIT) by Lexovian. */
/* Changes by kamenlevi, December 2026: instruction order and registers from a timing search on Zen 3, same arithmetic. Direct source: autoprize #26516 by saatvik-viniak, MIT; its credits and license follow. */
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
 * Compute columns 32..63 first. Both panels start at rows 62 and 63
 * and walk backwards by two. The two direct terms in group j use
 * k = 32+j and 48+j. The Winograd pair uses q = (j+2) mod 16.
 * The aligned workspace is for single-threaded use. As in #3541, fence
 * the streaming stores before publishing C to another thread.
 */
/* The first panel receives its four column sums in ymm0 through ymm3.
   * The second panel reloads its sums before returning to label 5. */
/* Each pass reduces eight rows of A and processes two pairs of B rows.
   * B advances from q = 0 to 15 while A runs backwards. The high half of
   * the column sums stays in ymm0..3 for wp_panel. */
/* Preserve C, XI, A and B in rdx, r9, r10 and r11 during wp_xi.
 * Jump directly back to label 4 to set up the high panel. The 32-byte
 * alignment check protects the streaming stores. */
/* Column sums at r8: 128 bytes away from B modulo 256. */
/* The way tag XORs bits 12,13,14 with bits 27,26,25. Pick the reserved
   * page whose low three tag bits equal those of page 6 after the start of
   * B; B covers pages 0..4 only. 0x73516240 reverses three bits. */
/* K <= 0 gives the empty sum without accessing A or B. */
#include <stddef.h>
#include <stdint.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <sys/mman.h>
#endif

static __attribute__((noinline, section(".text.unlikely"))) void gemm_fallback(
    const float * restrict A, const float * restrict B, float * restrict C,
    int M, int N, int K) {
    if (M <= 0 || N <= 0) return;
    for (size_t i = 0; i < (size_t)M * (size_t)N; ++i) C[i] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 64)
        for (int i = 0; i < M; ++i) {
            float *c = C + (size_t)i * (size_t)N;
            for (int k = k0; k < K && k < k0 + 64; ++k) {
                float a = A[(size_t)i * (size_t)K + (size_t)k];
                const float *b = B + (size_t)k * (size_t)N;
                for (int j = 0; j < N; ++j) c[j] += a * b[j];
            }
        }
}

#if defined(__x86_64__) && defined(__AVX2__) && defined(__ELF__) && defined(__FMA__) && !defined(__ILP32__)

#define H 128
typedef __m256 V;
__asm__(
".text\n"
".macro wavebody st\n"
"movl $4,%r11d\n"
".p2align 5\n"
"1:\n"
"movl $12,%r10d\n"
".p2align 5\n"
"2:\n"
"vmovaps 0(%r8),%ymm0\n"
"vmovaps 32(%r8),%ymm1\n"
"vbroadcastss 0(%rcx),%ymm2\n"
"vsubps %ymm2,%ymm0,%ymm6\n"
"vsubps %ymm2,%ymm1,%ymm7\n"
"vbroadcastss 8(%rcx),%ymm2\n"
"vsubps %ymm2,%ymm0,%ymm8\n"
"vsubps %ymm2,%ymm1,%ymm9\n"
"vmovaps 256(%r8),%ymm0\n"
"vmovaps 288(%r8),%ymm1\n"
"vbroadcastss 16(%rcx),%ymm2\n"
"vsubps %ymm2,%ymm0,%ymm10\n"
"vsubps %ymm2,%ymm1,%ymm11\n"
"vbroadcastss 24(%rcx),%ymm2\n"
"vsubps %ymm2,%ymm0,%ymm12\n"
"vsubps %ymm2,%ymm1,%ymm13\n"
"vmovaps 512(%r8),%ymm0\n"
"vmovaps 544(%r8),%ymm1\n"
"vbroadcastss 32(%rcx),%ymm2\n"
"vbroadcastss 36(%rcx),%ymm3\n"
"vsubps %ymm2,%ymm0,%ymm14\n"
"vsubps %ymm3,%ymm1,%ymm15\n"
"movl $4,%r9d\n"
".p2align 5\n"
"3:\n"
"vmovups 0(%rsi),%ymm0\n"
"vbroadcastss 0(%rdi),%ymm4\n"
"vmovups 8192(%rsi),%ymm1\n"
"vbroadcastss 128(%rdi),%ymm5\n"
"vaddps %ymm1,%ymm4,%ymm2\n"
"vaddps %ymm0,%ymm5,%ymm3\n"
"vfmadd231ps %ymm2,%ymm3,%ymm6\n"
"vmovups 32(%rsi),%ymm2\n"
"vbroadcastss 512(%rdi),%ymm3\n"
"vfmadd231ps %ymm0,%ymm3,%ymm10\n"
"vfmadd231ps %ymm2,%ymm3,%ymm11\n"
"vbroadcastss 768(%rdi),%ymm3\n"
"vfmadd231ps %ymm0,%ymm3,%ymm12\n"
"vfmadd231ps %ymm2,%ymm3,%ymm13\n"
"vmovups 8224(%rsi),%ymm3\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vfmadd231ps %ymm4,%ymm5,%ymm7\n"
"vbroadcastss 1024(%rdi),%ymm4\n"
"vfmadd231ps %ymm2,%ymm4,%ymm15\n"
"vaddps %ymm1,%ymm4,%ymm4\n"
"vbroadcastss 640(%rdi),%ymm5\n"
"vfmadd231ps %ymm1,%ymm5,%ymm10\n"
"vfmadd231ps %ymm3,%ymm5,%ymm11\n"
"vbroadcastss 896(%rdi),%ymm5\n"
"vfmadd231ps %ymm1,%ymm5,%ymm12\n"
"vfmadd231ps %ymm3,%ymm5,%ymm13\n"
"vbroadcastss 1152(%rdi),%ymm5\n"
"vfmadd231ps %ymm3,%ymm5,%ymm15\n"
"vaddps %ymm0,%ymm5,%ymm5\n"
"vfmadd231ps %ymm4,%ymm5,%ymm14\n"
"vbroadcastss 256(%rdi),%ymm4\n"
"vbroadcastss 384(%rdi),%ymm5\n"
"vaddps %ymm1,%ymm4,%ymm1\n"
"vaddps %ymm0,%ymm5,%ymm0\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vfmadd231ps %ymm1,%ymm0,%ymm8\n"
"vfmadd231ps %ymm4,%ymm5,%ymm9\n"
"vmovups 1024(%rsi),%ymm0\n"
"vbroadcastss 16(%rdi),%ymm4\n"
"vmovups 9216(%rsi),%ymm1\n"
"vbroadcastss 144(%rdi),%ymm5\n"
"vaddps %ymm1,%ymm4,%ymm2\n"
"vaddps %ymm0,%ymm5,%ymm3\n"
"vfmadd231ps %ymm2,%ymm3,%ymm6\n"
"vmovups 1056(%rsi),%ymm2\n"
"vbroadcastss 528(%rdi),%ymm3\n"
"vfmadd231ps %ymm0,%ymm3,%ymm10\n"
"vfmadd231ps %ymm2,%ymm3,%ymm11\n"
"vbroadcastss 784(%rdi),%ymm3\n"
"vfmadd231ps %ymm0,%ymm3,%ymm12\n"
"vfmadd231ps %ymm2,%ymm3,%ymm13\n"
"vmovups 9248(%rsi),%ymm3\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vfmadd231ps %ymm4,%ymm5,%ymm7\n"
"vbroadcastss 1040(%rdi),%ymm4\n"
"vfmadd231ps %ymm0,%ymm4,%ymm14\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vbroadcastss 656(%rdi),%ymm5\n"
"vfmadd231ps %ymm1,%ymm5,%ymm10\n"
"vfmadd231ps %ymm3,%ymm5,%ymm11\n"
"vbroadcastss 912(%rdi),%ymm5\n"
"vfmadd231ps %ymm1,%ymm5,%ymm12\n"
"vfmadd231ps %ymm3,%ymm5,%ymm13\n"
"vbroadcastss 1168(%rdi),%ymm5\n"
"vfmadd231ps %ymm1,%ymm5,%ymm14\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vfmadd231ps %ymm4,%ymm5,%ymm15\n"
"vbroadcastss 272(%rdi),%ymm4\n"
"vbroadcastss 400(%rdi),%ymm5\n"
"vaddps %ymm1,%ymm4,%ymm1\n"
"vaddps %ymm0,%ymm5,%ymm0\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vfmadd231ps %ymm1,%ymm0,%ymm8\n"
"vfmadd231ps %ymm4,%ymm5,%ymm9\n"
"vmovups 4096(%rsi),%ymm0\n"
"vbroadcastss 576(%rdi),%ymm4\n"
"vmovups 12288(%rsi),%ymm1\n"
"vbroadcastss 704(%rdi),%ymm5\n"
"vaddps %ymm1,%ymm4,%ymm2\n"
"vaddps %ymm0,%ymm5,%ymm3\n"
"vfmadd231ps %ymm2,%ymm3,%ymm10\n"
"vmovups 4128(%rsi),%ymm2\n"
"vbroadcastss 64(%rdi),%ymm3\n"
"vfmadd231ps %ymm0,%ymm3,%ymm6\n"
"vfmadd231ps %ymm2,%ymm3,%ymm7\n"
"vbroadcastss 320(%rdi),%ymm3\n"
"vfmadd231ps %ymm0,%ymm3,%ymm8\n"
"vfmadd231ps %ymm2,%ymm3,%ymm9\n"
"vmovups 12320(%rsi),%ymm3\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vfmadd231ps %ymm4,%ymm5,%ymm11\n"
"vbroadcastss 1088(%rdi),%ymm4\n"
"vfmadd231ps %ymm2,%ymm4,%ymm15\n"
"vaddps %ymm1,%ymm4,%ymm4\n"
"vbroadcastss 192(%rdi),%ymm5\n"
"vfmadd231ps %ymm1,%ymm5,%ymm6\n"
"vfmadd231ps %ymm3,%ymm5,%ymm7\n"
"vbroadcastss 448(%rdi),%ymm5\n"
"vfmadd231ps %ymm1,%ymm5,%ymm8\n"
"vfmadd231ps %ymm3,%ymm5,%ymm9\n"
"vbroadcastss 1216(%rdi),%ymm5\n"
"vfmadd231ps %ymm3,%ymm5,%ymm15\n"
"vaddps %ymm0,%ymm5,%ymm5\n"
"vfmadd231ps %ymm4,%ymm5,%ymm14\n"
"vbroadcastss 832(%rdi),%ymm4\n"
"vbroadcastss 960(%rdi),%ymm5\n"
"vaddps %ymm1,%ymm4,%ymm1\n"
"vaddps %ymm0,%ymm5,%ymm0\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vfmadd231ps %ymm1,%ymm0,%ymm12\n"
"vfmadd231ps %ymm4,%ymm5,%ymm13\n"
"vmovups 5120(%rsi),%ymm0\n"
"vbroadcastss 592(%rdi),%ymm4\n"
"vmovups 13312(%rsi),%ymm1\n"
"vbroadcastss 720(%rdi),%ymm5\n"
"vaddps %ymm1,%ymm4,%ymm2\n"
"vaddps %ymm0,%ymm5,%ymm3\n"
"vfmadd231ps %ymm2,%ymm3,%ymm10\n"
"vmovups 5152(%rsi),%ymm2\n"
"vbroadcastss 80(%rdi),%ymm3\n"
"vfmadd231ps %ymm0,%ymm3,%ymm6\n"
"vfmadd231ps %ymm2,%ymm3,%ymm7\n"
"vbroadcastss 336(%rdi),%ymm3\n"
"vfmadd231ps %ymm0,%ymm3,%ymm8\n"
"vfmadd231ps %ymm2,%ymm3,%ymm9\n"
"vmovups 13344(%rsi),%ymm3\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vfmadd231ps %ymm4,%ymm5,%ymm11\n"
"vbroadcastss 1104(%rdi),%ymm4\n"
"vfmadd231ps %ymm0,%ymm4,%ymm14\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vbroadcastss 208(%rdi),%ymm5\n"
"vfmadd231ps %ymm1,%ymm5,%ymm6\n"
"vfmadd231ps %ymm3,%ymm5,%ymm7\n"
"vbroadcastss 464(%rdi),%ymm5\n"
"vfmadd231ps %ymm1,%ymm5,%ymm8\n"
"vfmadd231ps %ymm3,%ymm5,%ymm9\n"
"vbroadcastss 1232(%rdi),%ymm5\n"
"vfmadd231ps %ymm1,%ymm5,%ymm14\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vfmadd231ps %ymm4,%ymm5,%ymm15\n"
"vbroadcastss 848(%rdi),%ymm4\n"
"vbroadcastss 976(%rdi),%ymm5\n"
"vaddps %ymm1,%ymm4,%ymm1\n"
"vaddps %ymm0,%ymm5,%ymm0\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vfmadd231ps %ymm1,%ymm0,%ymm12\n"
"vfmadd231ps %ymm4,%ymm5,%ymm13\n"
"vmovups 2048(%rsi),%ymm0\n"
"vbroadcastss 32(%rdi),%ymm4\n"
"vmovups 10240(%rsi),%ymm1\n"
"vbroadcastss 160(%rdi),%ymm5\n"
"vaddps %ymm1,%ymm4,%ymm2\n"
"vaddps %ymm0,%ymm5,%ymm3\n"
"vfmadd231ps %ymm2,%ymm3,%ymm6\n"
"vmovups 2080(%rsi),%ymm2\n"
"vbroadcastss 544(%rdi),%ymm3\n"
"vfmadd231ps %ymm0,%ymm3,%ymm10\n"
"vfmadd231ps %ymm2,%ymm3,%ymm11\n"
"vbroadcastss 800(%rdi),%ymm3\n"
"vfmadd231ps %ymm0,%ymm3,%ymm12\n"
"vfmadd231ps %ymm2,%ymm3,%ymm13\n"
"vmovups 10272(%rsi),%ymm3\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vfmadd231ps %ymm4,%ymm5,%ymm7\n"
"vbroadcastss 1056(%rdi),%ymm4\n"
"vfmadd231ps %ymm2,%ymm4,%ymm15\n"
"vaddps %ymm1,%ymm4,%ymm4\n"
"vbroadcastss 672(%rdi),%ymm5\n"
"vfmadd231ps %ymm1,%ymm5,%ymm10\n"
"vfmadd231ps %ymm3,%ymm5,%ymm11\n"
"vbroadcastss 928(%rdi),%ymm5\n"
"vfmadd231ps %ymm1,%ymm5,%ymm12\n"
"vfmadd231ps %ymm3,%ymm5,%ymm13\n"
"vbroadcastss 1184(%rdi),%ymm5\n"
"vfmadd231ps %ymm3,%ymm5,%ymm15\n"
"vaddps %ymm0,%ymm5,%ymm5\n"
"vfmadd231ps %ymm4,%ymm5,%ymm14\n"
"vbroadcastss 288(%rdi),%ymm4\n"
"vbroadcastss 416(%rdi),%ymm5\n"
"vaddps %ymm1,%ymm4,%ymm1\n"
"vaddps %ymm0,%ymm5,%ymm0\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vfmadd231ps %ymm1,%ymm0,%ymm8\n"
"vfmadd231ps %ymm4,%ymm5,%ymm9\n"
"vmovups 3072(%rsi),%ymm0\n"
"vbroadcastss 48(%rdi),%ymm4\n"
"vmovups 11264(%rsi),%ymm1\n"
"vbroadcastss 176(%rdi),%ymm5\n"
"vaddps %ymm1,%ymm4,%ymm2\n"
"vaddps %ymm0,%ymm5,%ymm3\n"
"vfmadd231ps %ymm2,%ymm3,%ymm6\n"
"vmovups 3104(%rsi),%ymm2\n"
"vbroadcastss 560(%rdi),%ymm3\n"
"vfmadd231ps %ymm0,%ymm3,%ymm10\n"
"vfmadd231ps %ymm2,%ymm3,%ymm11\n"
"vbroadcastss 816(%rdi),%ymm3\n"
"vfmadd231ps %ymm0,%ymm3,%ymm12\n"
"vfmadd231ps %ymm2,%ymm3,%ymm13\n"
"vmovups 11296(%rsi),%ymm3\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vfmadd231ps %ymm4,%ymm5,%ymm7\n"
"vbroadcastss 1072(%rdi),%ymm4\n"
"vfmadd231ps %ymm0,%ymm4,%ymm14\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vbroadcastss 688(%rdi),%ymm5\n"
"vfmadd231ps %ymm1,%ymm5,%ymm10\n"
"vfmadd231ps %ymm3,%ymm5,%ymm11\n"
"vbroadcastss 944(%rdi),%ymm5\n"
"vfmadd231ps %ymm1,%ymm5,%ymm12\n"
"vfmadd231ps %ymm3,%ymm5,%ymm13\n"
"vbroadcastss 1200(%rdi),%ymm5\n"
"vfmadd231ps %ymm1,%ymm5,%ymm14\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vfmadd231ps %ymm4,%ymm5,%ymm15\n"
"vbroadcastss 304(%rdi),%ymm4\n"
"vbroadcastss 432(%rdi),%ymm5\n"
"vaddps %ymm1,%ymm4,%ymm1\n"
"vaddps %ymm0,%ymm5,%ymm0\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vfmadd231ps %ymm1,%ymm0,%ymm8\n"
"vfmadd231ps %ymm4,%ymm5,%ymm9\n"
"vmovups 6144(%rsi),%ymm0\n"
"vbroadcastss 608(%rdi),%ymm4\n"
"vmovups 14336(%rsi),%ymm1\n"
"vbroadcastss 736(%rdi),%ymm5\n"
"vaddps %ymm1,%ymm4,%ymm2\n"
"vaddps %ymm0,%ymm5,%ymm3\n"
"vfmadd231ps %ymm2,%ymm3,%ymm10\n"
"vmovups 6176(%rsi),%ymm2\n"
"vbroadcastss 96(%rdi),%ymm3\n"
"vfmadd231ps %ymm0,%ymm3,%ymm6\n"
"vfmadd231ps %ymm2,%ymm3,%ymm7\n"
"vbroadcastss 352(%rdi),%ymm3\n"
"vfmadd231ps %ymm0,%ymm3,%ymm8\n"
"vfmadd231ps %ymm2,%ymm3,%ymm9\n"
"vmovups 14368(%rsi),%ymm3\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vfmadd231ps %ymm4,%ymm5,%ymm11\n"
"vbroadcastss 1120(%rdi),%ymm4\n"
"vfmadd231ps %ymm2,%ymm4,%ymm15\n"
"vaddps %ymm1,%ymm4,%ymm4\n"
"vbroadcastss 224(%rdi),%ymm5\n"
"vfmadd231ps %ymm1,%ymm5,%ymm6\n"
"vfmadd231ps %ymm3,%ymm5,%ymm7\n"
"vbroadcastss 480(%rdi),%ymm5\n"
"vfmadd231ps %ymm1,%ymm5,%ymm8\n"
"vfmadd231ps %ymm3,%ymm5,%ymm9\n"
"vbroadcastss 1248(%rdi),%ymm5\n"
"vfmadd231ps %ymm3,%ymm5,%ymm15\n"
"vaddps %ymm0,%ymm5,%ymm5\n"
"vfmadd231ps %ymm4,%ymm5,%ymm14\n"
"vbroadcastss 864(%rdi),%ymm4\n"
"vbroadcastss 992(%rdi),%ymm5\n"
"vaddps %ymm1,%ymm4,%ymm1\n"
"vaddps %ymm0,%ymm5,%ymm0\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vfmadd231ps %ymm1,%ymm0,%ymm12\n"
"vfmadd231ps %ymm4,%ymm5,%ymm13\n"
"vmovups 7168(%rsi),%ymm0\n"
"vbroadcastss 624(%rdi),%ymm4\n"
"vmovups 15360(%rsi),%ymm1\n"
"vbroadcastss 752(%rdi),%ymm5\n"
"vaddps %ymm1,%ymm4,%ymm2\n"
"vaddps %ymm0,%ymm5,%ymm3\n"
"vfmadd231ps %ymm2,%ymm3,%ymm10\n"
"vmovups 7200(%rsi),%ymm2\n"
"vbroadcastss 112(%rdi),%ymm3\n"
"vfmadd231ps %ymm0,%ymm3,%ymm6\n"
"vfmadd231ps %ymm2,%ymm3,%ymm7\n"
"vbroadcastss 368(%rdi),%ymm3\n"
"vfmadd231ps %ymm0,%ymm3,%ymm8\n"
"vfmadd231ps %ymm2,%ymm3,%ymm9\n"
"vmovups 15392(%rsi),%ymm3\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vfmadd231ps %ymm4,%ymm5,%ymm11\n"
"vbroadcastss 1136(%rdi),%ymm4\n"
"vfmadd231ps %ymm0,%ymm4,%ymm14\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vbroadcastss 240(%rdi),%ymm5\n"
"vfmadd231ps %ymm1,%ymm5,%ymm6\n"
"vfmadd231ps %ymm3,%ymm5,%ymm7\n"
"vbroadcastss 496(%rdi),%ymm5\n"
"vfmadd231ps %ymm1,%ymm5,%ymm8\n"
"vfmadd231ps %ymm3,%ymm5,%ymm9\n"
"vbroadcastss 1264(%rdi),%ymm5\n"
"vfmadd231ps %ymm1,%ymm5,%ymm14\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vfmadd231ps %ymm4,%ymm5,%ymm15\n"
"vbroadcastss 880(%rdi),%ymm4\n"
"vbroadcastss 1008(%rdi),%ymm5\n"
"vaddps %ymm1,%ymm4,%ymm1\n"
"vaddps %ymm0,%ymm5,%ymm0\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vfmadd231ps %ymm1,%ymm0,%ymm12\n"
"vfmadd231ps %ymm4,%ymm5,%ymm13\n"
"addq $4,%rdi\n"
"addq $256,%rsi\n"
"decl %r9d\n"
"jne 3b\n"
"\\st %ymm6,0(%rdx)\n"
"\\st %ymm7,32(%rdx)\n"
"\\st %ymm8,256(%rdx)\n"
"\\st %ymm9,288(%rdx)\n"
"\\st %ymm10,512(%rdx)\n"
"\\st %ymm11,544(%rdx)\n"
"\\st %ymm12,768(%rdx)\n"
"\\st %ymm13,800(%rdx)\n"
"\\st %ymm14,1024(%rdx)\n"
"\\st %ymm15,1056(%rdx)\n"
"addq $1264,%rdi\n"
"subq $1024,%rsi\n"
"addq $1280,%rdx\n"
"addq $40,%rcx\n"
"decl %r10d\n"
"jne 2b\n"
"vmovaps 0(%r8),%ymm0\n"
"vmovaps 32(%r8),%ymm1\n"
"vbroadcastss 0(%rcx),%ymm2\n"
"vsubps %ymm2,%ymm0,%ymm6\n"
"vsubps %ymm2,%ymm1,%ymm7\n"
"vbroadcastss 8(%rcx),%ymm2\n"
"vsubps %ymm2,%ymm0,%ymm8\n"
"vsubps %ymm2,%ymm1,%ymm9\n"
"vmovaps 256(%r8),%ymm0\n"
"vmovaps 288(%r8),%ymm1\n"
"vbroadcastss 16(%rcx),%ymm2\n"
"vsubps %ymm2,%ymm0,%ymm10\n"
"vsubps %ymm2,%ymm1,%ymm11\n"
"vbroadcastss 24(%rcx),%ymm2\n"
"vsubps %ymm2,%ymm0,%ymm12\n"
"vsubps %ymm2,%ymm1,%ymm13\n"
"movl $4,%r9d\n"
".p2align 5\n"
"3:\n"
"vmovups 0(%rsi),%ymm0\n"
"vbroadcastss 0(%rdi),%ymm4\n"
"vmovups 8192(%rsi),%ymm1\n"
"vbroadcastss 128(%rdi),%ymm5\n"
"vaddps %ymm1,%ymm4,%ymm2\n"
"vaddps %ymm0,%ymm5,%ymm3\n"
"vfmadd231ps %ymm2,%ymm3,%ymm6\n"
"vmovups 32(%rsi),%ymm2\n"
"vbroadcastss 512(%rdi),%ymm3\n"
"vfmadd231ps %ymm0,%ymm3,%ymm10\n"
"vfmadd231ps %ymm2,%ymm3,%ymm11\n"
"vbroadcastss 768(%rdi),%ymm3\n"
"vfmadd231ps %ymm0,%ymm3,%ymm12\n"
"vfmadd231ps %ymm2,%ymm3,%ymm13\n"
"vmovups 8224(%rsi),%ymm3\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vfmadd231ps %ymm4,%ymm5,%ymm7\n"
"vbroadcastss 640(%rdi),%ymm5\n"
"vfmadd231ps %ymm1,%ymm5,%ymm10\n"
"vfmadd231ps %ymm3,%ymm5,%ymm11\n"
"vbroadcastss 896(%rdi),%ymm5\n"
"vfmadd231ps %ymm1,%ymm5,%ymm12\n"
"vfmadd231ps %ymm3,%ymm5,%ymm13\n"
"vbroadcastss 256(%rdi),%ymm4\n"
"vbroadcastss 384(%rdi),%ymm5\n"
"vaddps %ymm1,%ymm4,%ymm1\n"
"vaddps %ymm0,%ymm5,%ymm0\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vfmadd231ps %ymm1,%ymm0,%ymm8\n"
"vfmadd231ps %ymm4,%ymm5,%ymm9\n"
"vmovups 1024(%rsi),%ymm0\n"
"vbroadcastss 16(%rdi),%ymm4\n"
"vmovups 9216(%rsi),%ymm1\n"
"vbroadcastss 144(%rdi),%ymm5\n"
"vaddps %ymm1,%ymm4,%ymm2\n"
"vaddps %ymm0,%ymm5,%ymm3\n"
"vfmadd231ps %ymm2,%ymm3,%ymm6\n"
"vmovups 1056(%rsi),%ymm2\n"
"vbroadcastss 528(%rdi),%ymm3\n"
"vfmadd231ps %ymm0,%ymm3,%ymm10\n"
"vfmadd231ps %ymm2,%ymm3,%ymm11\n"
"vbroadcastss 784(%rdi),%ymm3\n"
"vfmadd231ps %ymm0,%ymm3,%ymm12\n"
"vfmadd231ps %ymm2,%ymm3,%ymm13\n"
"vmovups 9248(%rsi),%ymm3\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vfmadd231ps %ymm4,%ymm5,%ymm7\n"
"vbroadcastss 656(%rdi),%ymm5\n"
"vfmadd231ps %ymm1,%ymm5,%ymm10\n"
"vfmadd231ps %ymm3,%ymm5,%ymm11\n"
"vbroadcastss 912(%rdi),%ymm5\n"
"vfmadd231ps %ymm1,%ymm5,%ymm12\n"
"vfmadd231ps %ymm3,%ymm5,%ymm13\n"
"vbroadcastss 272(%rdi),%ymm4\n"
"vbroadcastss 400(%rdi),%ymm5\n"
"vaddps %ymm1,%ymm4,%ymm1\n"
"vaddps %ymm0,%ymm5,%ymm0\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vfmadd231ps %ymm1,%ymm0,%ymm8\n"
"vfmadd231ps %ymm4,%ymm5,%ymm9\n"
"vmovups 4096(%rsi),%ymm0\n"
"vbroadcastss 576(%rdi),%ymm4\n"
"vmovups 12288(%rsi),%ymm1\n"
"vbroadcastss 704(%rdi),%ymm5\n"
"vaddps %ymm1,%ymm4,%ymm2\n"
"vaddps %ymm0,%ymm5,%ymm3\n"
"vfmadd231ps %ymm2,%ymm3,%ymm10\n"
"vmovups 4128(%rsi),%ymm2\n"
"vbroadcastss 64(%rdi),%ymm3\n"
"vfmadd231ps %ymm0,%ymm3,%ymm6\n"
"vfmadd231ps %ymm2,%ymm3,%ymm7\n"
"vbroadcastss 320(%rdi),%ymm3\n"
"vfmadd231ps %ymm0,%ymm3,%ymm8\n"
"vfmadd231ps %ymm2,%ymm3,%ymm9\n"
"vmovups 12320(%rsi),%ymm3\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vfmadd231ps %ymm4,%ymm5,%ymm11\n"
"vbroadcastss 192(%rdi),%ymm5\n"
"vfmadd231ps %ymm1,%ymm5,%ymm6\n"
"vfmadd231ps %ymm3,%ymm5,%ymm7\n"
"vbroadcastss 448(%rdi),%ymm5\n"
"vfmadd231ps %ymm1,%ymm5,%ymm8\n"
"vfmadd231ps %ymm3,%ymm5,%ymm9\n"
"vbroadcastss 832(%rdi),%ymm4\n"
"vbroadcastss 960(%rdi),%ymm5\n"
"vaddps %ymm1,%ymm4,%ymm1\n"
"vaddps %ymm0,%ymm5,%ymm0\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vfmadd231ps %ymm1,%ymm0,%ymm12\n"
"vfmadd231ps %ymm4,%ymm5,%ymm13\n"
"vmovups 5120(%rsi),%ymm0\n"
"vbroadcastss 592(%rdi),%ymm4\n"
"vmovups 13312(%rsi),%ymm1\n"
"vbroadcastss 720(%rdi),%ymm5\n"
"vaddps %ymm1,%ymm4,%ymm2\n"
"vaddps %ymm0,%ymm5,%ymm3\n"
"vfmadd231ps %ymm2,%ymm3,%ymm10\n"
"vmovups 5152(%rsi),%ymm2\n"
"vbroadcastss 80(%rdi),%ymm3\n"
"vfmadd231ps %ymm0,%ymm3,%ymm6\n"
"vfmadd231ps %ymm2,%ymm3,%ymm7\n"
"vbroadcastss 336(%rdi),%ymm3\n"
"vfmadd231ps %ymm0,%ymm3,%ymm8\n"
"vfmadd231ps %ymm2,%ymm3,%ymm9\n"
"vmovups 13344(%rsi),%ymm3\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vfmadd231ps %ymm4,%ymm5,%ymm11\n"
"vbroadcastss 208(%rdi),%ymm5\n"
"vfmadd231ps %ymm1,%ymm5,%ymm6\n"
"vfmadd231ps %ymm3,%ymm5,%ymm7\n"
"vbroadcastss 464(%rdi),%ymm5\n"
"vfmadd231ps %ymm1,%ymm5,%ymm8\n"
"vfmadd231ps %ymm3,%ymm5,%ymm9\n"
"vbroadcastss 848(%rdi),%ymm4\n"
"vbroadcastss 976(%rdi),%ymm5\n"
"vaddps %ymm1,%ymm4,%ymm1\n"
"vaddps %ymm0,%ymm5,%ymm0\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vfmadd231ps %ymm1,%ymm0,%ymm12\n"
"vfmadd231ps %ymm4,%ymm5,%ymm13\n"
"vmovups 2048(%rsi),%ymm0\n"
"vbroadcastss 32(%rdi),%ymm4\n"
"vmovups 10240(%rsi),%ymm1\n"
"vbroadcastss 160(%rdi),%ymm5\n"
"vaddps %ymm1,%ymm4,%ymm2\n"
"vaddps %ymm0,%ymm5,%ymm3\n"
"vfmadd231ps %ymm2,%ymm3,%ymm6\n"
"vmovups 2080(%rsi),%ymm2\n"
"vbroadcastss 544(%rdi),%ymm3\n"
"vfmadd231ps %ymm0,%ymm3,%ymm10\n"
"vfmadd231ps %ymm2,%ymm3,%ymm11\n"
"vbroadcastss 800(%rdi),%ymm3\n"
"vfmadd231ps %ymm0,%ymm3,%ymm12\n"
"vfmadd231ps %ymm2,%ymm3,%ymm13\n"
"vmovups 10272(%rsi),%ymm3\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vfmadd231ps %ymm4,%ymm5,%ymm7\n"
"vbroadcastss 672(%rdi),%ymm5\n"
"vfmadd231ps %ymm1,%ymm5,%ymm10\n"
"vfmadd231ps %ymm3,%ymm5,%ymm11\n"
"vbroadcastss 928(%rdi),%ymm5\n"
"vfmadd231ps %ymm1,%ymm5,%ymm12\n"
"vfmadd231ps %ymm3,%ymm5,%ymm13\n"
"vbroadcastss 288(%rdi),%ymm4\n"
"vbroadcastss 416(%rdi),%ymm5\n"
"vaddps %ymm1,%ymm4,%ymm1\n"
"vaddps %ymm0,%ymm5,%ymm0\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vfmadd231ps %ymm1,%ymm0,%ymm8\n"
"vfmadd231ps %ymm4,%ymm5,%ymm9\n"
"vmovups 3072(%rsi),%ymm0\n"
"vbroadcastss 48(%rdi),%ymm4\n"
"vmovups 11264(%rsi),%ymm1\n"
"vbroadcastss 176(%rdi),%ymm5\n"
"vaddps %ymm1,%ymm4,%ymm2\n"
"vaddps %ymm0,%ymm5,%ymm3\n"
"vfmadd231ps %ymm2,%ymm3,%ymm6\n"
"vmovups 3104(%rsi),%ymm2\n"
"vbroadcastss 560(%rdi),%ymm3\n"
"vfmadd231ps %ymm0,%ymm3,%ymm10\n"
"vfmadd231ps %ymm2,%ymm3,%ymm11\n"
"vbroadcastss 816(%rdi),%ymm3\n"
"vfmadd231ps %ymm0,%ymm3,%ymm12\n"
"vfmadd231ps %ymm2,%ymm3,%ymm13\n"
"vmovups 11296(%rsi),%ymm3\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vfmadd231ps %ymm4,%ymm5,%ymm7\n"
"vbroadcastss 688(%rdi),%ymm5\n"
"vfmadd231ps %ymm1,%ymm5,%ymm10\n"
"vfmadd231ps %ymm3,%ymm5,%ymm11\n"
"vbroadcastss 944(%rdi),%ymm5\n"
"vfmadd231ps %ymm1,%ymm5,%ymm12\n"
"vfmadd231ps %ymm3,%ymm5,%ymm13\n"
"vbroadcastss 304(%rdi),%ymm4\n"
"vbroadcastss 432(%rdi),%ymm5\n"
"vaddps %ymm1,%ymm4,%ymm1\n"
"vaddps %ymm0,%ymm5,%ymm0\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vfmadd231ps %ymm1,%ymm0,%ymm8\n"
"vfmadd231ps %ymm4,%ymm5,%ymm9\n"
"vmovups 6144(%rsi),%ymm0\n"
"vbroadcastss 608(%rdi),%ymm4\n"
"vmovups 14336(%rsi),%ymm1\n"
"vbroadcastss 736(%rdi),%ymm5\n"
"vaddps %ymm1,%ymm4,%ymm2\n"
"vaddps %ymm0,%ymm5,%ymm3\n"
"vfmadd231ps %ymm2,%ymm3,%ymm10\n"
"vmovups 6176(%rsi),%ymm2\n"
"vbroadcastss 96(%rdi),%ymm3\n"
"vfmadd231ps %ymm0,%ymm3,%ymm6\n"
"vfmadd231ps %ymm2,%ymm3,%ymm7\n"
"vbroadcastss 352(%rdi),%ymm3\n"
"vfmadd231ps %ymm0,%ymm3,%ymm8\n"
"vfmadd231ps %ymm2,%ymm3,%ymm9\n"
"vmovups 14368(%rsi),%ymm3\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vfmadd231ps %ymm4,%ymm5,%ymm11\n"
"vbroadcastss 224(%rdi),%ymm5\n"
"vfmadd231ps %ymm1,%ymm5,%ymm6\n"
"vfmadd231ps %ymm3,%ymm5,%ymm7\n"
"vbroadcastss 480(%rdi),%ymm5\n"
"vfmadd231ps %ymm1,%ymm5,%ymm8\n"
"vfmadd231ps %ymm3,%ymm5,%ymm9\n"
"vbroadcastss 864(%rdi),%ymm4\n"
"vbroadcastss 992(%rdi),%ymm5\n"
"vaddps %ymm1,%ymm4,%ymm1\n"
"vaddps %ymm0,%ymm5,%ymm0\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vfmadd231ps %ymm1,%ymm0,%ymm12\n"
"vfmadd231ps %ymm4,%ymm5,%ymm13\n"
"vmovups 7168(%rsi),%ymm0\n"
"vbroadcastss 624(%rdi),%ymm4\n"
"vmovups 15360(%rsi),%ymm1\n"
"vbroadcastss 752(%rdi),%ymm5\n"
"vaddps %ymm1,%ymm4,%ymm2\n"
"vaddps %ymm0,%ymm5,%ymm3\n"
"vfmadd231ps %ymm2,%ymm3,%ymm10\n"
"vmovups 7200(%rsi),%ymm2\n"
"vbroadcastss 112(%rdi),%ymm3\n"
"vfmadd231ps %ymm0,%ymm3,%ymm6\n"
"vfmadd231ps %ymm2,%ymm3,%ymm7\n"
"vbroadcastss 368(%rdi),%ymm3\n"
"vfmadd231ps %ymm0,%ymm3,%ymm8\n"
"vfmadd231ps %ymm2,%ymm3,%ymm9\n"
"vmovups 15392(%rsi),%ymm3\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vfmadd231ps %ymm4,%ymm5,%ymm11\n"
"vbroadcastss 240(%rdi),%ymm5\n"
"vfmadd231ps %ymm1,%ymm5,%ymm6\n"
"vfmadd231ps %ymm3,%ymm5,%ymm7\n"
"vbroadcastss 496(%rdi),%ymm5\n"
"vfmadd231ps %ymm1,%ymm5,%ymm8\n"
"vfmadd231ps %ymm3,%ymm5,%ymm9\n"
"vbroadcastss 880(%rdi),%ymm4\n"
"vbroadcastss 1008(%rdi),%ymm5\n"
"vaddps %ymm1,%ymm4,%ymm1\n"
"vaddps %ymm0,%ymm5,%ymm0\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vfmadd231ps %ymm1,%ymm0,%ymm12\n"
"vfmadd231ps %ymm4,%ymm5,%ymm13\n"
"addq $4,%rdi\n"
"addq $256,%rsi\n"
"decl %r9d\n"
"jne 3b\n"
"\\st %ymm6,0(%rdx)\n"
"\\st %ymm7,32(%rdx)\n"
"\\st %ymm8,256(%rdx)\n"
"\\st %ymm9,288(%rdx)\n"
"\\st %ymm10,512(%rdx)\n"
"\\st %ymm11,544(%rdx)\n"
"\\st %ymm12,768(%rdx)\n"
"\\st %ymm13,800(%rdx)\n"
"subq $15376,%rdi\n"
"subq $960,%rsi\n"
"subq $15296,%rdx\n"
"subq $480,%rcx\n"
"addq $64,%r8\n"
"decl %r11d\n"
"jne 1b\n"
".ifc \\st,vmovntps\n"
"sfence\n"
".endif\n"
"vzeroupper\n"
"ret\n"
".endm\n"
".p2align 6\n"
".type wave64_run,@function\n"
"wave64_run:\n"
"testb $31,%dl\n"
"jne 4f\n"
"wavebody vmovntps\n"
".p2align 6\n"
"4:\n"
"wavebody vmovups\n"
".purgem wavebody\n"
".size wave64_run,.-wave64_run\n"
);
#define ORDER 64
#define ADD _mm256_add_ps
#define SUB _mm256_sub_ps
#define LOAD _mm256_loadu_ps
#define STORE _mm256_storeu_ps
#define ZERO _mm256_setzero_ps()
#define NEGMA _mm256_fnmadd_ps
#define HOT static __attribute__((noinline,aligned(64),hot))
#define INLINE static inline __attribute__((always_inline))
#define ALIGN __attribute__((aligned(64)))
/* Short register-resident AVX2 FMA products, with contributions
 * merged across K strips in a private region of each output tile. */
HOT void direct(const float *restrict a,const float *restrict b,float *restrict c){
 for(int j=0;j<64;j+=16){
  int i=0;
  for(;i<=58;i+=6){
 for(int p=0;p<64;p+=16){
 __asm__ volatile(
" .set t64a, 0\n"
" .rept 16\n"
" vmovups 0+256*t64a(%[bp]),%%ymm12\n"
" vmovups 32+256*t64a(%[bp]),%%ymm13\n"
" vbroadcastss 0+4*t64a(%[ap]),%%ymm15\n"
" .if t64a==0; vmulps %%ymm12,%%ymm15,%%ymm0;.else;vfmadd231ps %%ymm12,%%ymm15,%%ymm0;.endif\n"
" .if t64a==0; vmulps %%ymm13,%%ymm15,%%ymm1;.else;vfmadd231ps %%ymm13,%%ymm15,%%ymm1;.endif\n"
" vbroadcastss 256+4*t64a(%[ap]),%%ymm14\n"
" .if t64a==0; vmulps %%ymm12,%%ymm14,%%ymm2;.else;vfmadd231ps %%ymm12,%%ymm14,%%ymm2;.endif\n"
" .if t64a==0; vmulps %%ymm13,%%ymm14,%%ymm3;.else;vfmadd231ps %%ymm13,%%ymm14,%%ymm3;.endif\n"
" vbroadcastss 512+4*t64a(%[ap]),%%ymm15\n"
" .if t64a==0; vmulps %%ymm12,%%ymm15,%%ymm4;.else;vfmadd231ps %%ymm12,%%ymm15,%%ymm4;.endif\n"
" .if t64a==0; vmulps %%ymm13,%%ymm15,%%ymm5;.else;vfmadd231ps %%ymm13,%%ymm15,%%ymm5;.endif\n"
" vbroadcastss 768+4*t64a(%[ap]),%%ymm14\n"
" .if t64a==0; vmulps %%ymm12,%%ymm14,%%ymm6;.else;vfmadd231ps %%ymm12,%%ymm14,%%ymm6;.endif\n"
" .if t64a==0; vmulps %%ymm13,%%ymm14,%%ymm7;.else;vfmadd231ps %%ymm13,%%ymm14,%%ymm7;.endif\n"
" vbroadcastss 1024+4*t64a(%[ap]),%%ymm15\n"
" .if t64a==0; vmulps %%ymm12,%%ymm15,%%ymm8;.else;vfmadd231ps %%ymm12,%%ymm15,%%ymm8;.endif\n"
" .if t64a==0; vmulps %%ymm13,%%ymm15,%%ymm9;.else;vfmadd231ps %%ymm13,%%ymm15,%%ymm9;.endif\n"
" vbroadcastss 1280+4*t64a(%[ap]),%%ymm14\n"
" .if t64a==0; vmulps %%ymm12,%%ymm14,%%ymm10;.else;vfmadd231ps %%ymm12,%%ymm14,%%ymm10;.endif\n"
" .if t64a==0; vmulps %%ymm13,%%ymm14,%%ymm11;.else;vfmadd231ps %%ymm13,%%ymm14,%%ymm11;.endif\n"
" .set t64a, t64a+1\n"
" .endr\n"
" test %[m],%[m]\n"
" jz 7f\n"
" vaddps 0(%[cp]),%%ymm0,%%ymm0\n"
" vaddps 32(%[cp]),%%ymm1,%%ymm1\n"
" vaddps 256(%[cp]),%%ymm2,%%ymm2\n"
" vaddps 288(%[cp]),%%ymm3,%%ymm3\n"
" vaddps 512(%[cp]),%%ymm4,%%ymm4\n"
" vaddps 544(%[cp]),%%ymm5,%%ymm5\n"
" vaddps 768(%[cp]),%%ymm6,%%ymm6\n"
" vaddps 800(%[cp]),%%ymm7,%%ymm7\n"
" vaddps 1024(%[cp]),%%ymm8,%%ymm8\n"
" vaddps 1056(%[cp]),%%ymm9,%%ymm9\n"
" vaddps 1280(%[cp]),%%ymm10,%%ymm10\n"
" vaddps 1312(%[cp]),%%ymm11,%%ymm11\n"
"7:\n"
" vmovups %%ymm0,0(%[cp])\n"
" vmovups %%ymm1,32(%[cp])\n"
" vmovups %%ymm2,256(%[cp])\n"
" vmovups %%ymm3,288(%[cp])\n"
" vmovups %%ymm4,512(%[cp])\n"
" vmovups %%ymm5,544(%[cp])\n"
" vmovups %%ymm6,768(%[cp])\n"
" vmovups %%ymm7,800(%[cp])\n"
" vmovups %%ymm8,1024(%[cp])\n"
" vmovups %%ymm9,1056(%[cp])\n"
" vmovups %%ymm10,1280(%[cp])\n"
" vmovups %%ymm11,1312(%[cp])\n"
 :: [ap]"r"(a+64*i+p),[bp]"r"(b+64*p+j),[cp]"r"(c+64*i+j),[m]"r"(p)
 :"memory","cc","ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15");
 }}

  {
 for(int p=0;p<64;p+=16){
 __asm__ volatile(
" .set t64a, 0\n"
" .rept 16\n"
" vmovups 0+256*t64a(%[bp]),%%ymm12\n"
" vmovups 32+256*t64a(%[bp]),%%ymm13\n"
" vbroadcastss 0+4*t64a(%[ap]),%%ymm15\n"
" .if t64a==0; vmulps %%ymm12,%%ymm15,%%ymm0;.else;vfmadd231ps %%ymm12,%%ymm15,%%ymm0;.endif\n"
" .if t64a==0; vmulps %%ymm13,%%ymm15,%%ymm1;.else;vfmadd231ps %%ymm13,%%ymm15,%%ymm1;.endif\n"
" vbroadcastss 256+4*t64a(%[ap]),%%ymm14\n"
" .if t64a==0; vmulps %%ymm12,%%ymm14,%%ymm2;.else;vfmadd231ps %%ymm12,%%ymm14,%%ymm2;.endif\n"
" .if t64a==0; vmulps %%ymm13,%%ymm14,%%ymm3;.else;vfmadd231ps %%ymm13,%%ymm14,%%ymm3;.endif\n"
" vbroadcastss 512+4*t64a(%[ap]),%%ymm15\n"
" .if t64a==0; vmulps %%ymm12,%%ymm15,%%ymm4;.else;vfmadd231ps %%ymm12,%%ymm15,%%ymm4;.endif\n"
" .if t64a==0; vmulps %%ymm13,%%ymm15,%%ymm5;.else;vfmadd231ps %%ymm13,%%ymm15,%%ymm5;.endif\n"
" vbroadcastss 768+4*t64a(%[ap]),%%ymm14\n"
" .if t64a==0; vmulps %%ymm12,%%ymm14,%%ymm6;.else;vfmadd231ps %%ymm12,%%ymm14,%%ymm6;.endif\n"
" .if t64a==0; vmulps %%ymm13,%%ymm14,%%ymm7;.else;vfmadd231ps %%ymm13,%%ymm14,%%ymm7;.endif\n"
" .set t64a, t64a+1\n"
" .endr\n"
" test %[m],%[m]\n"
" jz 7f\n"
" vaddps 0(%[cp]),%%ymm0,%%ymm0\n"
" vaddps 32(%[cp]),%%ymm1,%%ymm1\n"
" vaddps 256(%[cp]),%%ymm2,%%ymm2\n"
" vaddps 288(%[cp]),%%ymm3,%%ymm3\n"
" vaddps 512(%[cp]),%%ymm4,%%ymm4\n"
" vaddps 544(%[cp]),%%ymm5,%%ymm5\n"
" vaddps 768(%[cp]),%%ymm6,%%ymm6\n"
" vaddps 800(%[cp]),%%ymm7,%%ymm7\n"
"7:\n"
" vmovups %%ymm0,0(%[cp])\n"
" vmovups %%ymm1,32(%[cp])\n"
" vmovups %%ymm2,256(%[cp])\n"
" vmovups %%ymm3,288(%[cp])\n"
" vmovups %%ymm4,512(%[cp])\n"
" vmovups %%ymm5,544(%[cp])\n"
" vmovups %%ymm6,768(%[cp])\n"
" vmovups %%ymm7,800(%[cp])\n"
 :: [ap]"r"(a+64*i+p),[bp]"r"(b+64*p+j),[cp]"r"(c+64*i+j),[m]"r"(p)
 :"memory","cc","ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15");
 }}

 }
}
INLINE V magn(V x){return _mm256_and_ps(x,_mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff)));}

/* A nearly constant absolute row can turn one signed low-rank
 * product into a large aligned sum. Compare the energy of adjacent
 * magnitude differences at widely spaced samples to the operand
 * scale, in addition to bounding the correction terms. */
INLINE int flat(const float *x,float peak){
 V t=ZERO;
 _Pragma("GCC unroll 4")
 for(int j=0;j<4;j++){
  V a=magn(LOAD(x+ORDER*(1+(ORDER/4)*j)+8*j));
  V d=SUB(a,_mm256_permute_ps(a,177));
  t=_mm256_fmadd_ps(d,d,t);
 }
 return !_mm256_movemask_ps(_mm256_cmp_ps(t,_mm256_set1_ps(.088f*peak*peak),_CMP_GT_OQ));
}

/* If a paired peak lies above one, require an actual product of
 * comparable magnitudes at a common K. Missing evidence or exceeding
 * the certified binade invokes the ordinary independent dot products.
 * The stricter bound prevents unrelated peaks hiding reciprocal scales. */
static __attribute__((noinline)) int common64(const float *A,const float *B,unsigned hi){
 if(hi>0x447fc000u)return 0;
 unsigned level=hi-(1u<<23);
 if(level<0x3f800000u)level=0x3f800000u;
 for (unsigned k=0;k<32;k++){
  unsigned u,v;
  __builtin_memcpy(&u,A+k,4);
  __builtin_memcpy(&v,B+64*k,4);
  if((u&0x7fffffffu)>level && (v&0x7fffffffu)>level)return 1;
 }
 return 0;
}
/* Keep each accumulation tree explicit for the forward-error envelope.
 * All peaks are absolute maxima on the original 64x64 operands. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("no-associative-math","fp-contract=off")
#endif
typedef __m256i I8;
INLINE I8 wave_abs(V t){
 return _mm256_and_si256(_mm256_castps_si256(t),_mm256_set1_epi32(0x7fffffff));
}
INLINE I8 wave_max(I8 x,I8 y){return _mm256_max_epu32(x,y);}
INLINE I8 wave_pair(V x,V y){return wave_max(wave_abs(x),wave_abs(y));}
INLINE unsigned wave_peak(I8 z){
 __m128i m=_mm_max_epu32(_mm256_castsi256_si128(z),_mm256_extracti128_si256(z,1));
 m=_mm_max_epu32(m,_mm_shuffle_epi32(m,78));
 m=_mm_max_epu32(m,_mm_shuffle_epi32(m,177));
 return (unsigned)_mm_cvtsi128_si32(m);
}
INLINE I8 wave_row(const float *p,float *o,I8 peak,int role){
 V l0=LOAD(p),l1=LOAD(p+8),l2=LOAD(p+16),l3=LOAD(p+24);
 V h0=LOAD(p+32),h1=LOAD(p+40),h2=LOAD(p+48),h3=LOAD(p+56);
 I8 m0=wave_max(wave_pair(l0,h0),wave_pair(l1,h1));
 I8 m1=wave_max(wave_pair(l2,h2),wave_pair(l3,h3));
 V z;
 if(role==2){
  V a=_mm256_fmadd_ps(l1,h1,_mm256_mul_ps(l0,h0));
  V b=_mm256_fmadd_ps(l3,h3,_mm256_mul_ps(l2,h2));
  z=ADD(a,b);
 }else{
  V full=role?_mm256_fmadd_ps(l3,h3,_mm256_mul_ps(l2,h2)):_mm256_fmadd_ps(l1,h1,_mm256_mul_ps(l0,h0));
  V r=ADD(full,_mm256_permute2f128_ps(full,full,1));
  z=r;
 }
 V pair=ADD(z,_mm256_permute_ps(z,78));
 V sum=ADD(pair,_mm256_permute_ps(pair,177));
 o[0]=_mm_cvtss_f32(_mm256_castps256_ps128(sum));
 o[1]=_mm_cvtss_f32(_mm256_extractf128_ps(sum,1));
 return wave_max(peak,wave_max(m0,m1));
}
HOT unsigned wave_left(const float *a,float *x){
 I8 m=_mm256_setzero_si256();
 for(int i=0;i<60;i+=5){
  m=wave_row(a+64*i,x+2*i,m,0);
  m=wave_row(a+64*(i+1),x+2*i+2,m,0);
  m=wave_row(a+64*(i+2),x+2*i+4,m,1);
  m=wave_row(a+64*(i+3),x+2*i+6,m,1);
  m=wave_row(a+64*(i+4),x+2*i+8,m,2);
 }
 for(int i=60;i<64;i++)m=wave_row(a+64*i,x+2*i,m,(i-60)/2);
 return wave_peak(m);
}
INLINE I8 wave_column(const float *b,float *y,int j,int d,I8 peak){
  V s[8];
  _Pragma("GCC unroll 8")
  for(int g=0;g<8;g++){
   V t=ZERO;
   _Pragma("GCC unroll 4")
   for(int h=0;h<4;h++){
    const float *p=b+64*(4*g+h)+8*j;
    V l=LOAD(p),r=LOAD(p+2048);
    t=NEGMA(l,r,t);
    peak=wave_max(peak,wave_pair(l,r));
   }
   s[g]=t;
  }

  V first=ADD(ADD(s[0],s[1]),ADD(s[2],s[3]));
  V last=ADD(ADD(s[4],s[5]),ADD(s[6],s[7]));
  STORE(y+8*j,first);
  STORE(y+64+8*j,last);
  STORE(y+128+8*j,ADD(ADD(s[d],s[2+d]),ADD(s[4+d],s[6+d])));
 return peak;
}
HOT unsigned wave_right(const float *b,float *y){
 I8 m=_mm256_setzero_si256();
 _Pragma("GCC unroll 1")
 for(int j=0;j<8;j+=2){
  m=wave_column(b,y,j,0,m);
  m=wave_column(b,y,j+1,1,m);
 }
 return wave_peak(m);
}
INLINE int wave_high(const float *x,const float *y,float a){
 I8 m=_mm256_setzero_si256();
 for(int j=0;j<128;j+=8)m=wave_max(m,wave_abs(LOAD(x+j)));
 for(int j=0;j<192;j+=8)m=wave_max(m,wave_abs(LOAD(y+j)));
 return _mm256_movemask_ps(_mm256_cmp_ps(_mm256_castsi256_ps(m),_mm256_set1_ps(6.5f*a*a),_CMP_NLE_UQ));
}
extern void wave64_run(const float *,const float *,float *,const float *,const float *);
HOT void reduce_panel(const float *A,const float *B,float *C){
 ALIGN float x[128],y[192];
 unsigned u=wave_left(A,x),v=wave_right(B,y);
 float a;__builtin_memcpy(&a,&u,4);
 unsigned hi=u>v?u:v;
 if((u-0x29000001u>=0x57000000u-0x29000001u)|(v-0x29000001u>=0x57000000u-0x29000001u)|(u-v+4026530u>8053060u)||
    flat(A,a)||wave_high(x,y,a)||(hi>0x3f800000u&&!common64(A,B,hi))){
  direct(A,B,C);
  return;
 }
 wave64_run(A,B,C,x,y);
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
#endif
void challenge_gemm(const float*A,const float*B,float*C,int M,int N,int K){
#if defined(__x86_64__) && defined(__ELF__) && defined(__AVX2__) && defined(__FMA__) && !defined(__ILP32__)
 if(M==64 && N==64 && K==64){reduce_panel(A,B,C);return;}
#endif
 gemm_fallback(A,B,C,M,N,K);
}
