/* Terry-Ding, MIT. Rework our #41420 with 18 paid pairs and 28 direct
 * updates. Process high before low in each two-term projection group.
 * Keep two separate extra self products at 32/34 and 33/35. Bound
 * them individually before including them in the signed projection.
 * A small final FMA saves 32 units. A large one saturates the exact
 * dot and cuts the factor perturbation budget instead.
 * 12 direct pairs use one doubleword broadcast, matching the
 * alternating column parity in B. No input buffer is modified.
 * Earlier source history and upstream MIT credits follow. */
/* Terry-Ding, MIT. Carry the gradual-mode one-axis test from
 * #41405 to mixed depths. Direct depths need no input sums.
 * If DAZ or FTZ is set, test both axes in every depth. */
/* Terry-Ding, MIT. New R/Q test from our #41368. Both rounded self
 * products and two-term sums must be strictly below 2 in magnitude.
 * Keep signed row/column limits 55/8. For this D,D,P order, reaching
 * a pre-round magnitude of 64 at step 32, 47 or 48 forces the exact
 * dot contributions near saturation. Joint bound <1676.01 units
 * of 2^-24 for unit products. Retain earlier credits and notes.
 */
/* Terry-Ding, MIT. After #41280, with an opposite-axis nonzero
 * bound like our #41349. Test A[0,k] and B[k,0..7] for all 64 depths.
 * Every selected factor has magnitude at least 2^-31 on admission.
 * Under a true term bound w, all opposite factors are then <= w*2^31.
 * Retain all R/Q and signed checks, direct and widened recovery.
 * Earlier notes describe their individual revisions. */
/* Terry-Ding MIT. From #40677. Check the original R and Q plus all mixed inputs.
 * Survey the ordinary direct depths for outlying magnitudes when the caller
 * flushes input subnormals. Never change the floating point environment.
 * Keep both sweeps and widened recovery. Earlier change notes follow. */
/* Terry-Ding MIT. Before the paired sweep, OR raw factors into the R and Q check.
 * Scan for large plain factors as well. Widen extreme inputs. Older tests described below. */
/* Terry-Ding MIT. Explicitly balanced column reduction under fast-math. */
/* Terry-Ding MIT. Preserve both sweeps and the direct 16-depth fallback
 * of our #35894. Replace its energy meters with two-term checks.
 * For every k<8, R=x[k]*x[k+16], Q=fma(x[k+8],x[k+24],R).
 * Require |2R| and |Q| below two, and each balanced sum at most 6.875
 * in magnitude. Earlier guard descriptions below belong to the parent. */
/* Terry-Ding MIT. Separate A and B power and projection passes.
 * Full input-energy certificate of our #35815. All early checks and
 * large-magnitude fallbacks are independent of the output alignment.
 * Older kernel descriptions below refer to the corresponding revisions. */
/* Tile after Violet_Turner #34540 on saatvik-viniak #34352.
 * Only the 2x32 body and entry spacing use that revision. Extend the
 * body to regular unaligned stores. Notices from #34540 follow. */
/* Violet Turner, MIT. Add a distributed scale check and order streamed writes before returning. */
/* Violet Turner (MIT, 2026). Based on #34352 by saatvik-viniak.
 * Reassigned the live ranges of the 2x32 tile across YMM8..YMM15.
 * Across the tile, writes within three instructions of another
 * write to the same temporary: 78 before, 55 now. Every operand
 * use was checked against the original reaching definition.
 * Older FMA inputs first. Original credit and license below. */
/* Derived from autoprize entry #29330 by Lexovian; changes by saatvik-viniak: renamed internal symbols and labels, retuned code alignment padding (.skip 384) */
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
/* Terry-Ding MIT. Pair-energy bound (individual 20.). Squared sums reuse the signed AB corrections.
 * For every intermediate result with d ordinary terms, partition the
 * 16 pairs into processed cross-products and pending self-products.
 * Either part costs at most half its local input energy. Bound each
 * rounding using d and that total. The short direct path handles larger
 * norms. This supersedes previous sample tests. Original credits follow. */
/* MIT. Terry-Ding. For rows and columns, bound the sum of squares of
 * every paired input vector while forming its correction. Large norms,
 * unrelated scales or large corrections select the balanced direct path.
 * Same 2x32 terms, store policy and fallback as our splitguard revision.
 * Prior notices and descriptions follow. */
/* Terry-Ding, MIT. Restore the two split correction passes from our
 * #34321, with projected bounds from protect and the same-K magnitude
 * witness from shared. Retain direct fallback and guarded streaming stores. */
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

static inline unsigned bits64(const float *p){
 unsigned x;
 __builtin_memcpy(&x,p,4);return x;
}
static inline double widen64(const float *p){
 unsigned t=bits64(p),m=t&0x7fffffff;
 if(m>=0x800000)return (double)*p;
 return ((t>>31)?-(double)m:(double)m)*0x1p-149;
}
static __attribute__((noinline,cold,optimize("no-associative-math"))) void wide64(
 const float *A,const float *B,float *C,int M,int N,int K){
 for(int i=0;i<M;i++)for(int j=0;j<N;j++){
  double q=0;
  for(int k=0;k<K;k++)q+=widen64(A+(size_t)i*K+k)*widen64(B+(size_t)k*N+j);
  C[(size_t)i*N+j]=(float)q;
 }
}
#if defined(__x86_64__) && defined(__AVX2__) && defined(__ELF__) && defined(__FMA__)

#define H 128
typedef __m256 V;
__asm__(".text\n.p2align 12\n.skip 384,0x90\n"
".macro FM64 u,v,w\n"
"vfmadd231ps %ymm\\u,%ymm\\v,%ymm\\w\n"
".endm\n"
".macro VA64 u,v,w\n"
"vaddps %ymm\\u,%ymm\\v,%ymm\\w\n"
".endm\n"
".macro GEMM64 suffix,store\n"
"L1200\\suffix:\n"
"push %rbx\n"
"add $0x3e00,%rdi\n"
"add $0x3e00,%rdx\n"
"add $0xf8,%rcx\n"
"mov $0x2,%r10d\n"
"L121c\\suffix:\n"
"mov $0x20,%r9d\n"
"add $0x80,%rdi\n"
"lea 256(%rdi),%r11\n"
"lea 256(%rdx),%rbx\n"
"vbroadcastss (%rcx),%ymm10\n"
"vbroadcastss 4(%rcx),%ymm11\n"
"vsubps %ymm11,%ymm0,%ymm4\n"
"vsubps %ymm10,%ymm0,%ymm0\n"
"vsubps %ymm11,%ymm1,%ymm5\n"
"vsubps %ymm10,%ymm1,%ymm1\n"
"vsubps %ymm11,%ymm2,%ymm6\n"
"vsubps %ymm10,%ymm2,%ymm2\n"
"vsubps %ymm11,%ymm3,%ymm7\n"
"vsubps %ymm10,%ymm3,%ymm3\n"
".nops 11\n"
".nops 11\n"
"jmp L12cb\\suffix\n"
".nops 11\n"
".nops 11\n"
".nops 11\n"
".nops 11\n"
".nops 11\n"
".nops 11\n"
".nops 7\n"
"L12cb\\suffix:\n"
"vmovups 96(%rax),%ymm8\n"
"vbroadcastsd 16(%rdi),%ymm9\n"
"FM64 8,9,3\n"
"vmovups 256(%rax),%ymm10\n"
"vmovups 0(%rax),%ymm11\n"
"vbroadcastsd 16(%r11),%ymm12\n"
"vbroadcastss -20(%r11),%ymm13\n"
"FM64 11,12,4\n"
"vmovups 32(%rax),%ymm14\n"
"vbroadcastss -20(%rdi),%ymm15\n"
"FM64 9,14,1\n"
"FM64 12,14,5\n"
"FM64 9,11,0\n"
"vmovups 64(%rax),%ymm11\n"
"vbroadcastss -84(%rdi),%ymm14\n"
"FM64 9,11,2\n"
"FM64 8,12,7\n"
"FM64 12,11,6\n"
"vpermilps $177,%ymm9,%ymm8\n"
"vmovups 288(%rax),%ymm9\n"
"vpermilps $177,%ymm12,%ymm12\n"
"vmovups 320(%rax),%ymm11\n"
"FM64 10,8,0\n"
"FM64 10,12,4\n"
"FM64 8,11,2\n"
"FM64 12,11,6\n"
"vmovups 352(%rax),%ymm10\n"
"vbroadcastss -84(%r11),%ymm11\n"
"FM64 8,9,1\n"
"FM64 9,12,5\n"
"FM64 12,10,7\n"
"FM64 8,10,3\n"
"vmovups 2816(%rsi),%ymm8\n"
"vmovups 6912(%rsi),%ymm9\n"
"VA64 9,14,12\n"
"VA64 8,15,10\n"
"FM64 12,10,0\n"
"VA64 9,11,9\n"
"VA64 8,13,8\n"
"FM64 9,8,4\n"
"vmovups 2848(%rsi),%ymm12\n"
"vmovups 6944(%rsi),%ymm10\n"
"VA64 10,14,9\n"
"VA64 12,13,8\n"
"VA64 12,15,12\n"
"FM64 9,12,1\n"
"vmovups 6976(%rsi),%ymm9\n"
"VA64 10,11,10\n"
"FM64 8,10,5\n"
"vmovups 2880(%rsi),%ymm8\n"
"VA64 8,15,12\n"
"VA64 8,13,8\n"
"VA64 9,11,10\n"
"VA64 9,14,9\n"
"FM64 12,9,2\n"
"vmovups 2912(%rsi),%ymm12\n"
"vmovups 7008(%rsi),%ymm9\n"
"FM64 8,10,6\n"
"VA64 12,15,15\n"
"VA64 9,14,14\n"
"vbroadcastsd 24(%r11),%ymm8\n"
"FM64 15,14,3\n"
"vbroadcastss -52(%rdi),%ymm10\n"
"VA64 9,11,11\n"
"VA64 12,13,13\n"
"vbroadcastsd 24(%rdi),%ymm12\n"
"FM64 11,13,7\n"
"vbroadcastss -116(%r11),%ymm9\n"
"vmovups 544(%rax),%ymm15\n"
"vmovups 512(%rax),%ymm14\n"
"FM64 8,14,4\n"
"FM64 12,14,0\n"
"vmovups 576(%rax),%ymm11\n"
"FM64 12,15,1\n"
"FM64 8,15,5\n"
"FM64 12,11,2\n"
"vmovups 608(%rax),%ymm13\n"
"vmovups 768(%rax),%ymm15\n"
"FM64 8,11,6\n"
"vpermilps $177,%ymm8,%ymm14\n"
"vpermilps $177,%ymm12,%ymm11\n"
"FM64 8,13,7\n"
"FM64 12,13,3\n"
"FM64 15,14,4\n"
"FM64 15,11,0\n"
"vmovups 832(%rax),%ymm8\n"
"vmovups 800(%rax),%ymm12\n"
"vbroadcastss -52(%r11),%ymm13\n"
"FM64 14,12,5\n"
"FM64 11,12,1\n"
"FM64 11,8,2\n"
"vbroadcastss -116(%rdi),%ymm15\n"
"vmovups 864(%rax),%ymm12\n"
"FM64 14,8,6\n"
"FM64 11,12,3\n"
"FM64 14,12,7\n"
"vmovups 768(%rsi),%ymm14\n"
"vmovups 4864(%rsi),%ymm11\n"
"VA64 14,10,8\n"
"VA64 14,13,14\n"
"VA64 11,9,12\n"
"VA64 11,15,11\n"
"FM64 8,11,0\n"
"FM64 14,12,4\n"
"vmovups 800(%rsi),%ymm8\n"
"vmovups 4896(%rsi),%ymm14\n"
"VA64 14,9,12\n"
"VA64 14,15,14\n"
"VA64 8,10,11\n"
"FM64 14,11,1\n"
"vmovups 4928(%rsi),%ymm14\n"
"VA64 8,13,8\n"
"FM64 12,8,5\n"
"vmovups 832(%rsi),%ymm12\n"
"VA64 12,10,11\n"
"VA64 14,9,8\n"
"VA64 14,15,14\n"
"VA64 12,13,12\n"
"FM64 8,12,6\n"
"vmovups 4960(%rsi),%ymm8\n"
"vmovups 864(%rsi),%ymm12\n"
"FM64 11,14,2\n"
"VA64 8,15,15\n"
"VA64 12,10,10\n"
"FM64 15,10,3\n"
"VA64 12,13,13\n"
"vbroadcastss -28(%rdi),%ymm11\n"
"vbroadcastsd 32(%r11),%ymm14\n"
"VA64 8,9,9\n"
"FM64 13,9,7\n"
"vbroadcastsd 32(%rdi),%ymm8\n"
"vbroadcastss -92(%r11),%ymm12\n"
"vmovups 1056(%rax),%ymm15\n"
"vmovups 1024(%rax),%ymm10\n"
"FM64 8,10,0\n"
"FM64 14,10,4\n"
"vmovups 1088(%rax),%ymm13\n"
"FM64 8,15,1\n"
"FM64 14,15,5\n"
"FM64 8,13,2\n"
"vmovups 1120(%rax),%ymm9\n"
"vmovups 1280(%rax),%ymm15\n"
"FM64 14,13,6\n"
"vpermilps $177,%ymm14,%ymm10\n"
"vpermilps $177,%ymm8,%ymm13\n"
"FM64 14,9,7\n"
"FM64 8,9,3\n"
"FM64 15,10,4\n"
"FM64 15,13,0\n"
"vmovups 1344(%rax),%ymm14\n"
"vmovups 1312(%rax),%ymm8\n"
"vbroadcastss -28(%r11),%ymm9\n"
"FM64 10,8,5\n"
"FM64 13,8,1\n"
"FM64 13,14,2\n"
"vbroadcastss -92(%rdi),%ymm15\n"
"vmovups 1376(%rax),%ymm8\n"
"FM64 10,14,6\n"
"FM64 13,8,3\n"
"FM64 10,8,7\n"
"vmovups 2304(%rsi),%ymm10\n"
"vmovups 6400(%rsi),%ymm13\n"
"VA64 10,11,14\n"
"VA64 10,9,10\n"
"VA64 13,12,8\n"
"VA64 13,15,13\n"
"FM64 14,13,0\n"
"FM64 10,8,4\n"
"vmovups 2336(%rsi),%ymm14\n"
"vmovups 6432(%rsi),%ymm10\n"
"VA64 10,12,8\n"
"VA64 10,15,10\n"
"VA64 14,11,13\n"
"FM64 10,13,1\n"
"vmovups 6464(%rsi),%ymm10\n"
"VA64 14,9,14\n"
"FM64 8,14,5\n"
"vmovups 2368(%rsi),%ymm8\n"
"VA64 10,15,13\n"
"VA64 10,12,10\n"
"VA64 8,11,14\n"
"VA64 8,9,8\n"
"FM64 10,8,6\n"
"vmovups 6496(%rsi),%ymm10\n"
"vmovups 2400(%rsi),%ymm8\n"
"FM64 13,14,2\n"
"VA64 8,11,11\n"
"VA64 10,15,15\n"
"FM64 11,15,3\n"
"vbroadcastsd 40(%r11),%ymm13\n"
"vbroadcastss -60(%rdi),%ymm14\n"
"VA64 10,12,12\n"
"VA64 8,9,9\n"
"vbroadcastsd 40(%rdi),%ymm10\n"
"vbroadcastss -124(%r11),%ymm8\n"
"vmovups 1568(%rax),%ymm11\n"
"vmovups 1536(%rax),%ymm15\n"
"FM64 10,15,0\n"
"FM64 13,15,4\n"
"FM64 12,9,7\n"
"vmovups 1600(%rax),%ymm12\n"
"FM64 10,11,1\n"
"FM64 13,11,5\n"
"FM64 10,12,2\n"
"vmovups 1632(%rax),%ymm9\n"
"vmovups 1792(%rax),%ymm11\n"
"FM64 13,12,6\n"
"vpermilps $177,%ymm13,%ymm15\n"
"vpermilps $177,%ymm10,%ymm12\n"
"FM64 13,9,7\n"
"FM64 10,9,3\n"
"FM64 11,15,4\n"
"FM64 11,12,0\n"
"vmovups 1856(%rax),%ymm13\n"
"vmovups 1824(%rax),%ymm10\n"
"vbroadcastss -60(%r11),%ymm9\n"
"FM64 15,10,5\n"
"FM64 12,10,1\n"
"FM64 12,13,2\n"
"vbroadcastss -124(%rdi),%ymm11\n"
"vmovups 1888(%rax),%ymm10\n"
"FM64 15,13,6\n"
"FM64 12,10,3\n"
"FM64 15,10,7\n"
"vmovups 256(%rsi),%ymm15\n"
"vmovups 4352(%rsi),%ymm12\n"
"VA64 15,9,13\n"
"VA64 15,14,15\n"
"VA64 12,8,10\n"
"VA64 12,11,12\n"
"FM64 15,12,0\n"
"FM64 13,10,4\n"
"vmovups 288(%rsi),%ymm13\n"
"vmovups 4384(%rsi),%ymm15\n"
"VA64 15,8,10\n"
"VA64 15,11,15\n"
"VA64 13,14,12\n"
"FM64 15,12,1\n"
"vmovups 4416(%rsi),%ymm15\n"
"VA64 13,9,13\n"
"FM64 10,13,5\n"
"vmovups 320(%rsi),%ymm10\n"
"VA64 15,11,12\n"
"VA64 15,8,15\n"
"VA64 10,9,13\n"
"VA64 10,14,10\n"
"FM64 12,10,2\n"
"vmovups 4448(%rsi),%ymm12\n"
"vmovups 352(%rsi),%ymm10\n"
"FM64 15,13,6\n"
"VA64 12,11,11\n"
"VA64 10,14,14\n"
"FM64 11,14,3\n"
"vbroadcastsd 48(%r11),%ymm15\n"
"vbroadcastss -12(%rdi),%ymm13\n"
"VA64 12,8,8\n"
"VA64 10,9,9\n"
"FM64 8,9,7\n"
"vbroadcastsd 48(%rdi),%ymm12\n"
"vbroadcastss -76(%r11),%ymm10\n"
"vmovups 2080(%rax),%ymm11\n"
"vmovups 2048(%rax),%ymm14\n"
"FM64 12,14,0\n"
"FM64 15,14,4\n"
"vmovups 2112(%rax),%ymm8\n"
"FM64 12,11,1\n"
"FM64 15,11,5\n"
"FM64 12,8,2\n"
"vmovups 2144(%rax),%ymm9\n"
"vmovups 2304(%rax),%ymm11\n"
"FM64 15,8,6\n"
"vpermilps $177,%ymm15,%ymm14\n"
"vpermilps $177,%ymm12,%ymm8\n"
"FM64 15,9,7\n"
"FM64 12,9,3\n"
"FM64 11,14,4\n"
"FM64 11,8,0\n"
"vmovups 2368(%rax),%ymm15\n"
"vmovups 2336(%rax),%ymm12\n"
"vbroadcastss -12(%r11),%ymm9\n"
"FM64 14,12,5\n"
"FM64 8,12,1\n"
"FM64 8,15,2\n"
"vbroadcastss -76(%rdi),%ymm11\n"
"vmovups 2400(%rax),%ymm12\n"
"FM64 14,15,6\n"
"FM64 8,12,3\n"
"FM64 14,12,7\n"
"vmovups 3328(%rsi),%ymm14\n"
"vmovups 7424(%rsi),%ymm8\n"
"VA64 14,9,15\n"
"VA64 14,13,14\n"
"VA64 8,10,12\n"
"VA64 8,11,8\n"
"FM64 15,12,4\n"
"FM64 14,8,0\n"
"vmovups 3360(%rsi),%ymm15\n"
"vmovups 7456(%rsi),%ymm14\n"
"VA64 14,10,12\n"
"VA64 14,11,14\n"
"VA64 15,13,8\n"
"FM64 14,8,1\n"
"vmovups 7488(%rsi),%ymm14\n"
"VA64 15,9,15\n"
"FM64 12,15,5\n"
"vmovups 3392(%rsi),%ymm12\n"
"VA64 12,13,8\n"
"VA64 14,11,15\n"
"VA64 14,10,14\n"
"VA64 12,9,12\n"
"FM64 14,12,6\n"
"vmovups 7520(%rsi),%ymm14\n"
"vmovups 3424(%rsi),%ymm12\n"
"FM64 8,15,2\n"
"VA64 14,11,11\n"
"VA64 12,13,13\n"
"FM64 11,13,3\n"
"vbroadcastsd 56(%r11),%ymm8\n"
"vbroadcastss -44(%rdi),%ymm15\n"
"VA64 14,10,10\n"
"VA64 12,9,9\n"
"FM64 10,9,7\n"
"vbroadcastsd 56(%rdi),%ymm14\n"
"vbroadcastss -108(%r11),%ymm12\n"
"vmovups 2592(%rax),%ymm11\n"
"vmovups 2560(%rax),%ymm13\n"
"FM64 14,13,0\n"
"FM64 8,13,4\n"
"vmovups 2624(%rax),%ymm10\n"
"FM64 14,11,1\n"
"FM64 8,11,5\n"
"FM64 14,10,2\n"
"vmovups 2656(%rax),%ymm9\n"
"vmovups 2816(%rax),%ymm11\n"
"FM64 8,10,6\n"
"vpermilps $177,%ymm8,%ymm13\n"
"vpermilps $177,%ymm14,%ymm10\n"
"FM64 8,9,7\n"
"FM64 14,9,3\n"
"FM64 11,13,4\n"
"FM64 11,10,0\n"
"vmovups 2880(%rax),%ymm8\n"
"vmovups 2848(%rax),%ymm14\n"
"vbroadcastss -44(%r11),%ymm9\n"
"FM64 13,14,5\n"
"FM64 10,14,1\n"
"FM64 10,8,2\n"
"vbroadcastss -108(%rdi),%ymm11\n"
"vmovups 2912(%rax),%ymm14\n"
"FM64 13,8,6\n"
"FM64 10,14,3\n"
"FM64 13,14,7\n"
"vmovups 1280(%rsi),%ymm13\n"
"vmovups 5376(%rsi),%ymm10\n"
"VA64 13,15,8\n"
"VA64 13,9,13\n"
"VA64 10,12,14\n"
"VA64 10,11,10\n"
"FM64 8,10,0\n"
"FM64 13,14,4\n"
"vmovups 1312(%rsi),%ymm8\n"
"vmovups 5408(%rsi),%ymm13\n"
"VA64 13,12,14\n"
"VA64 13,11,13\n"
"VA64 8,15,10\n"
"FM64 13,10,1\n"
"vmovups 5440(%rsi),%ymm13\n"
"VA64 8,9,8\n"
"FM64 14,8,5\n"
"vmovups 1344(%rsi),%ymm14\n"
"VA64 13,11,10\n"
"VA64 14,15,8\n"
"VA64 13,12,13\n"
"VA64 14,9,14\n"
"FM64 13,14,6\n"
"vmovups 5472(%rsi),%ymm13\n"
"vmovups 1376(%rsi),%ymm14\n"
"FM64 10,8,2\n"
"VA64 14,15,15\n"
"VA64 13,11,11\n"
"FM64 15,11,3\n"
"VA64 13,12,12\n"
"VA64 14,9,9\n"
"FM64 12,9,7\n"
"vbroadcastss 8(%rdi),%ymm14\n"
"vbroadcastss 0(%r11),%ymm8\n"
"vbroadcastss 8(%r11),%ymm9\n"
"vbroadcastss 0(%rdi),%ymm11\n"
"vmovups 8192(%rsi),%ymm15\n"
"vmovups 8704(%rsi),%ymm12\n"
"VA64 15,9,13\n"
"VA64 15,14,15\n"
"VA64 12,8,10\n"
"VA64 12,11,12\n"
"FM64 15,12,0\n"
"FM64 13,10,4\n"
"vmovups 8224(%rsi),%ymm13\n"
"vmovups 8736(%rsi),%ymm15\n"
"VA64 15,8,10\n"
"VA64 15,11,15\n"
"VA64 13,14,12\n"
"FM64 15,12,1\n"
"vmovups 8768(%rsi),%ymm15\n"
"VA64 13,9,13\n"
"FM64 10,13,5\n"
"vmovups 8256(%rsi),%ymm10\n"
"VA64 15,11,12\n"
"VA64 15,8,15\n"
"VA64 10,9,13\n"
"VA64 10,14,10\n"
"FM64 12,10,2\n"
"vmovups 8800(%rsi),%ymm12\n"
"vmovups 8288(%rsi),%ymm10\n"
"FM64 15,13,6\n"
"VA64 12,11,11\n"
"VA64 10,14,14\n"
"FM64 11,14,3\n"
"VA64 12,8,8\n"
"VA64 10,9,9\n"
"FM64 8,9,7\n"
"vbroadcastss -16(%rdi),%ymm8\n"
"vbroadcastss -80(%r11),%ymm14\n"
"vbroadcastss -16(%r11),%ymm9\n"
"vbroadcastss -80(%rdi),%ymm15\n"
"vmovups 3072(%rsi),%ymm11\n"
"vmovups 7168(%rsi),%ymm12\n"
"VA64 11,8,10\n"
"VA64 11,9,11\n"
"VA64 12,14,13\n"
"VA64 12,15,12\n"
"FM64 10,12,0\n"
"FM64 11,13,4\n"
"vmovups 3104(%rsi),%ymm10\n"
"vmovups 7200(%rsi),%ymm11\n"
"VA64 11,14,13\n"
"VA64 11,15,11\n"
"VA64 10,8,12\n"
"FM64 11,12,1\n"
"vmovups 7232(%rsi),%ymm11\n"
"VA64 10,9,10\n"
"FM64 13,10,5\n"
"vmovups 3136(%rsi),%ymm13\n"
"VA64 11,15,12\n"
"VA64 11,14,11\n"
"VA64 13,8,10\n"
"VA64 13,9,13\n"
"FM64 11,13,6\n"
"vmovups 7264(%rsi),%ymm11\n"
"vmovups 3168(%rsi),%ymm13\n"
"FM64 12,10,2\n"
"VA64 13,8,8\n"
"VA64 11,15,15\n"
"FM64 8,15,3\n"
"vbroadcastsd 64(%r11),%ymm12\n"
"vbroadcastss -48(%rdi),%ymm10\n"
"VA64 13,9,9\n"
"VA64 11,14,14\n"
"FM64 9,14,7\n"
"vbroadcastsd 64(%rdi),%ymm11\n"
"vbroadcastss -112(%r11),%ymm13\n"
"vmovups 3104(%rax),%ymm8\n"
"vmovups 3072(%rax),%ymm15\n"
"FM64 11,15,0\n"
"FM64 12,15,4\n"
"vmovups 3136(%rax),%ymm9\n"
"FM64 11,8,1\n"
"FM64 12,8,5\n"
"FM64 11,9,2\n"
"vmovups 3168(%rax),%ymm14\n"
"vmovups 3328(%rax),%ymm8\n"
"FM64 12,9,6\n"
"vpermilps $177,%ymm12,%ymm15\n"
"vpermilps $177,%ymm11,%ymm9\n"
"FM64 12,14,7\n"
"FM64 11,14,3\n"
"FM64 8,15,4\n"
"FM64 8,9,0\n"
"vmovups 3392(%rax),%ymm12\n"
"vmovups 3360(%rax),%ymm11\n"
"vbroadcastss -48(%r11),%ymm14\n"
"FM64 15,11,5\n"
"FM64 9,11,1\n"
"FM64 9,12,2\n"
"vbroadcastss -112(%rdi),%ymm8\n"
"vmovups 3424(%rax),%ymm11\n"
"FM64 15,12,6\n"
"FM64 15,11,7\n"
"vmovups 1024(%rsi),%ymm15\n"
"vmovups 5120(%rsi),%ymm12\n"
"FM64 9,11,3\n"
"VA64 15,14,9\n"
"VA64 15,10,15\n"
"VA64 12,13,11\n"
"VA64 12,8,12\n"
"FM64 15,12,0\n"
"FM64 9,11,4\n"
"vmovups 1056(%rsi),%ymm9\n"
"vmovups 5152(%rsi),%ymm15\n"
"VA64 15,13,11\n"
"VA64 15,8,15\n"
"VA64 9,10,12\n"
"FM64 15,12,1\n"
"vmovups 5184(%rsi),%ymm15\n"
"VA64 9,14,9\n"
"FM64 11,9,5\n"
"vmovups 1088(%rsi),%ymm11\n"
"VA64 15,8,12\n"
"VA64 15,13,15\n"
"VA64 11,10,9\n"
"VA64 11,14,11\n"
"FM64 15,11,6\n"
"vmovups 5216(%rsi),%ymm15\n"
"vmovups 1120(%rsi),%ymm11\n"
"FM64 12,9,2\n"
"VA64 15,8,8\n"
"VA64 11,10,10\n"
"FM64 8,10,3\n"
"vbroadcastsd 72(%r11),%ymm12\n"
"vbroadcastss -4(%rdi),%ymm9\n"
"VA64 15,13,13\n"
"VA64 11,14,14\n"
"FM64 13,14,7\n"
"vbroadcastsd 72(%rdi),%ymm15\n"
"vbroadcastss -68(%r11),%ymm11\n"
"vmovups 3616(%rax),%ymm8\n"
"vmovups 3584(%rax),%ymm10\n"
"FM64 15,10,0\n"
"FM64 12,10,4\n"
"vmovups 3648(%rax),%ymm13\n"
"FM64 15,8,1\n"
"FM64 12,8,5\n"
"FM64 15,13,2\n"
"vmovups 3680(%rax),%ymm14\n"
"vmovups 3840(%rax),%ymm8\n"
"FM64 12,13,6\n"
"vpermilps $177,%ymm12,%ymm10\n"
"vpermilps $177,%ymm15,%ymm13\n"
"FM64 12,14,7\n"
"FM64 15,14,3\n"
"vmovups 3904(%rax),%ymm12\n"
"FM64 8,10,4\n"
"FM64 8,13,0\n"
"vmovups 3872(%rax),%ymm15\n"
"vbroadcastss -4(%r11),%ymm14\n"
"FM64 13,15,1\n"
"FM64 10,15,5\n"
"FM64 13,12,2\n"
"vbroadcastss -68(%rdi),%ymm8\n"
"vmovups 3936(%rax),%ymm15\n"
"FM64 10,12,6\n"
"FM64 10,15,7\n"
"FM64 13,15,3\n"
"vmovups 3840(%rsi),%ymm10\n"
"vmovups 7936(%rsi),%ymm13\n"
"VA64 10,9,12\n"
"VA64 10,14,10\n"
"VA64 13,11,15\n"
"VA64 13,8,13\n"
"FM64 12,13,0\n"
"FM64 10,15,4\n"
"vmovups 3872(%rsi),%ymm12\n"
"vmovups 7968(%rsi),%ymm10\n"
"VA64 10,11,15\n"
"VA64 10,8,10\n"
"VA64 12,9,13\n"
"FM64 10,13,1\n"
"vmovups 8000(%rsi),%ymm10\n"
"VA64 12,14,12\n"
"FM64 15,12,5\n"
"vmovups 3904(%rsi),%ymm15\n"
"VA64 10,8,13\n"
"VA64 10,11,10\n"
"VA64 15,9,12\n"
"VA64 15,14,15\n"
"FM64 10,15,6\n"
"vmovups 8032(%rsi),%ymm10\n"
"vmovups 3936(%rsi),%ymm15\n"
"FM64 13,12,2\n"
"VA64 10,8,8\n"
"VA64 15,9,9\n"
"FM64 8,9,3\n"
"vbroadcastsd 80(%r11),%ymm13\n"
"vbroadcastss -36(%rdi),%ymm12\n"
"VA64 10,11,11\n"
"VA64 15,14,14\n"
"FM64 11,14,7\n"
"vbroadcastsd 80(%rdi),%ymm10\n"
"vbroadcastss -100(%r11),%ymm15\n"
"vmovups 4128(%rax),%ymm8\n"
"vmovups 4096(%rax),%ymm9\n"
"FM64 10,9,0\n"
"FM64 13,9,4\n"
"vmovups 4160(%rax),%ymm11\n"
"FM64 10,8,1\n"
"FM64 13,8,5\n"
"FM64 10,11,2\n"
"vmovups 4192(%rax),%ymm14\n"
"vmovups 4352(%rax),%ymm8\n"
"FM64 13,11,6\n"
"vpermilps $177,%ymm13,%ymm9\n"
"vpermilps $177,%ymm10,%ymm11\n"
"FM64 13,14,7\n"
"FM64 10,14,3\n"
"FM64 8,9,4\n"
"FM64 8,11,0\n"
"vmovups 4416(%rax),%ymm13\n"
"vmovups 4384(%rax),%ymm10\n"
"vbroadcastss -36(%r11),%ymm14\n"
"FM64 9,10,5\n"
"FM64 9,13,6\n"
"FM64 11,13,2\n"
"vbroadcastss -100(%rdi),%ymm8\n"
"vmovups 4448(%rax),%ymm13\n"
"FM64 11,10,1\n"
"FM64 11,13,3\n"
"FM64 9,13,7\n"
"vmovups 1792(%rsi),%ymm9\n"
"vmovups 5888(%rsi),%ymm11\n"
"VA64 11,8,10\n"
"VA64 9,14,13\n"
"VA64 9,12,9\n"
"VA64 11,15,11\n"
"FM64 13,11,4\n"
"FM64 10,9,0\n"
"vmovups 1824(%rsi),%ymm10\n"
"vmovups 5920(%rsi),%ymm13\n"
"VA64 13,15,9\n"
"VA64 13,8,13\n"
"VA64 10,12,11\n"
"FM64 13,11,1\n"
"vmovups 5952(%rsi),%ymm13\n"
"VA64 10,14,10\n"
"FM64 9,10,5\n"
"vmovups 1856(%rsi),%ymm9\n"
"VA64 13,8,11\n"
"VA64 9,14,10\n"
"VA64 13,15,13\n"
"VA64 9,12,9\n"
"FM64 10,13,6\n"
"vmovups 5984(%rsi),%ymm10\n"
"vmovups 1888(%rsi),%ymm13\n"
"FM64 11,9,2\n"
"VA64 10,8,8\n"
"VA64 13,12,12\n"
"FM64 8,12,3\n"
"vbroadcastsd 88(%r11),%ymm11\n"
"vbroadcastss -8(%rdi),%ymm9\n"
"VA64 10,15,15\n"
"VA64 13,14,14\n"
"FM64 15,14,7\n"
"vbroadcastsd 88(%rdi),%ymm10\n"
"vbroadcastss -72(%r11),%ymm13\n"
"vmovups 4640(%rax),%ymm8\n"
"vmovups 4608(%rax),%ymm12\n"
"FM64 11,12,4\n"
"FM64 10,12,0\n"
"vmovups 4672(%rax),%ymm15\n"
"FM64 10,8,1\n"
"FM64 11,8,5\n"
"FM64 10,15,2\n"
"vmovups 4704(%rax),%ymm14\n"
"vmovups 4864(%rax),%ymm8\n"
"FM64 11,15,6\n"
"vpermilps $177,%ymm11,%ymm12\n"
"vpermilps $177,%ymm10,%ymm15\n"
"FM64 11,14,7\n"
"FM64 10,14,3\n"
"FM64 8,12,4\n"
"FM64 8,15,0\n"
"vmovups 4928(%rax),%ymm11\n"
"vmovups 4896(%rax),%ymm10\n"
"vbroadcastss -8(%r11),%ymm14\n"
"FM64 15,11,2\n"
"FM64 15,10,1\n"
"FM64 12,10,5\n"
"vbroadcastss -72(%rdi),%ymm8\n"
"vmovups 4960(%rax),%ymm10\n"
"FM64 12,11,6\n"
"FM64 15,10,3\n"
"FM64 12,10,7\n"
"vmovups 3584(%rsi),%ymm12\n"
"vmovups 7680(%rsi),%ymm15\n"
"VA64 12,9,11\n"
"VA64 12,14,12\n"
"VA64 15,13,10\n"
"VA64 15,8,15\n"
"FM64 11,15,0\n"
"FM64 12,10,4\n"
"vmovups 3616(%rsi),%ymm11\n"
"vmovups 7712(%rsi),%ymm12\n"
"VA64 12,13,10\n"
"VA64 12,8,12\n"
"VA64 11,9,15\n"
"FM64 12,15,1\n"
"vmovups 7744(%rsi),%ymm12\n"
"VA64 11,14,11\n"
"FM64 10,11,5\n"
"vmovups 3648(%rsi),%ymm10\n"
"VA64 12,13,15\n"
"VA64 10,9,11\n"
"VA64 12,8,12\n"
"VA64 10,14,10\n"
"FM64 15,10,6\n"
"vmovups 7776(%rsi),%ymm15\n"
"vmovups 3680(%rsi),%ymm10\n"
"FM64 11,12,2\n"
"VA64 15,8,8\n"
"VA64 10,9,9\n"
"FM64 8,9,3\n"
"VA64 15,13,13\n"
"VA64 10,14,14\n"
"FM64 13,14,7\n"
"vbroadcastss 12(%rdi),%ymm14\n"
"vbroadcastss 4(%r11),%ymm8\n"
"vbroadcastss 12(%r11),%ymm9\n"
"vbroadcastss 4(%rdi),%ymm11\n"
"vmovups 8448(%rsi),%ymm15\n"
"vmovups 8960(%rsi),%ymm12\n"
"VA64 15,9,13\n"
"VA64 15,14,15\n"
"VA64 12,8,10\n"
"VA64 12,11,12\n"
"FM64 15,12,0\n"
"FM64 13,10,4\n"
"vmovups 8480(%rsi),%ymm13\n"
"vmovups 8992(%rsi),%ymm15\n"
"VA64 15,8,10\n"
"VA64 15,11,15\n"
"VA64 13,14,12\n"
"FM64 15,12,1\n"
"vmovups 9024(%rsi),%ymm15\n"
"VA64 13,9,13\n"
"FM64 10,13,5\n"
"vmovups 8512(%rsi),%ymm10\n"
"VA64 15,11,12\n"
"VA64 15,8,15\n"
"VA64 10,9,13\n"
"VA64 10,14,10\n"
"FM64 12,10,2\n"
"vmovups 9056(%rsi),%ymm12\n"
"vmovups 8544(%rsi),%ymm10\n"
"FM64 15,13,6\n"
"VA64 12,11,11\n"
"VA64 10,14,14\n"
"FM64 11,14,3\n"
"VA64 12,8,8\n"
"VA64 10,9,9\n"
"FM64 8,9,7\n"
"vbroadcastss -40(%rdi),%ymm12\n"
"vbroadcastss -104(%r11),%ymm15\n"
"vbroadcastss -40(%r11),%ymm14\n"
"vbroadcastss -104(%rdi),%ymm8\n"
"vmovups 1536(%rsi),%ymm9\n"
"vmovups 5632(%rsi),%ymm13\n"
"VA64 9,12,11\n"
"VA64 9,14,9\n"
"VA64 13,15,10\n"
"VA64 13,8,13\n"
"FM64 11,13,0\n"
"FM64 9,10,4\n"
"vmovups 5664(%rsi),%ymm11\n"
"VA64 11,15,9\n"
"VA64 11,8,11\n"
"vmovups 1568(%rsi),%ymm10\n"
"VA64 10,12,13\n"
"FM64 11,13,1\n"
"vmovups 5696(%rsi),%ymm11\n"
"VA64 10,14,10\n"
"FM64 9,10,5\n"
"vmovups 1600(%rsi),%ymm9\n"
"VA64 9,12,13\n"
"VA64 11,8,10\n"
"VA64 11,15,11\n"
"VA64 9,14,9\n"
"FM64 11,9,6\n"
"vmovups 5728(%rsi),%ymm11\n"
"vmovups 1632(%rsi),%ymm9\n"
"FM64 13,10,2\n"
"VA64 11,8,8\n"
"VA64 9,12,12\n"
"FM64 8,12,3\n"
"vbroadcastsd 96(%r11),%ymm13\n"
"vbroadcastss -24(%rdi),%ymm10\n"
"VA64 11,15,15\n"
"VA64 9,14,14\n"
"FM64 15,14,7\n"
"vbroadcastsd 96(%rdi),%ymm11\n"
"vbroadcastss -88(%r11),%ymm9\n"
"vmovups 5152(%rax),%ymm8\n"
"vmovups 5120(%rax),%ymm12\n"
"FM64 11,12,0\n"
"FM64 13,12,4\n"
"vmovups 5184(%rax),%ymm15\n"
"FM64 11,8,1\n"
"FM64 13,8,5\n"
"FM64 11,15,2\n"
"vmovups 5216(%rax),%ymm14\n"
"vmovups 5376(%rax),%ymm8\n"
"FM64 13,15,6\n"
"vpermilps $177,%ymm13,%ymm12\n"
"vpermilps $177,%ymm11,%ymm15\n"
"FM64 13,14,7\n"
"FM64 11,14,3\n"
"FM64 8,12,4\n"
"FM64 8,15,0\n"
"vmovups 5440(%rax),%ymm13\n"
"vmovups 5408(%rax),%ymm11\n"
"vbroadcastss -24(%r11),%ymm14\n"
"FM64 12,11,5\n"
"FM64 15,11,1\n"
"FM64 15,13,2\n"
"vbroadcastss -88(%rdi),%ymm8\n"
"vmovups 5472(%rax),%ymm11\n"
"FM64 12,13,6\n"
"FM64 15,11,3\n"
"vmovups 2560(%rsi),%ymm15\n"
"vmovups 6656(%rsi),%ymm13\n"
"FM64 12,11,7\n"
"VA64 15,10,12\n"
"VA64 15,14,15\n"
"VA64 13,9,11\n"
"VA64 13,8,13\n"
"FM64 12,13,0\n"
"FM64 15,11,4\n"
"vmovups 2592(%rsi),%ymm12\n"
"vmovups 6688(%rsi),%ymm15\n"
"VA64 15,9,11\n"
"VA64 15,8,15\n"
"VA64 12,10,13\n"
"FM64 15,13,1\n"
"vmovups 6720(%rsi),%ymm15\n"
"VA64 12,14,12\n"
"FM64 11,12,5\n"
"vmovups 2624(%rsi),%ymm11\n"
"VA64 15,8,13\n"
"VA64 15,9,15\n"
"VA64 11,10,12\n"
"VA64 11,14,11\n"
"FM64 15,11,6\n"
"vmovups 6752(%rsi),%ymm15\n"
"vmovups 2656(%rsi),%ymm11\n"
"FM64 13,12,2\n"
"VA64 15,8,8\n"
"VA64 11,10,10\n"
"FM64 8,10,3\n"
"vbroadcastsd 104(%r11),%ymm13\n"
"vbroadcastss -56(%rdi),%ymm12\n"
"VA64 15,9,9\n"
"VA64 11,14,14\n"
"FM64 9,14,7\n"
"vbroadcastsd 104(%rdi),%ymm15\n"
"vbroadcastss -120(%r11),%ymm11\n"
"vmovups 5664(%rax),%ymm8\n"
"vmovups 5632(%rax),%ymm10\n"
"FM64 15,10,0\n"
"FM64 13,10,4\n"
"vmovups 5696(%rax),%ymm9\n"
"FM64 15,8,1\n"
"FM64 13,8,5\n"
"FM64 15,9,2\n"
"vmovups 5728(%rax),%ymm14\n"
"vpermilps $177,%ymm13,%ymm8\n"
"FM64 13,9,6\n"
"vpermilps $177,%ymm15,%ymm10\n"
"vmovups 5888(%rax),%ymm9\n"
"FM64 13,14,7\n"
"FM64 15,14,3\n"
"FM64 8,9,4\n"
"FM64 10,9,0\n"
"vmovups 5952(%rax),%ymm13\n"
"vmovups 5920(%rax),%ymm15\n"
"vbroadcastss -56(%r11),%ymm14\n"
"FM64 8,15,5\n"
"FM64 10,15,1\n"
"FM64 10,13,2\n"
"vbroadcastss -120(%rdi),%ymm9\n"
"vmovups 5984(%rax),%ymm15\n"
"FM64 8,13,6\n"
"FM64 8,15,7\n"
"vmovups 512(%rsi),%ymm8\n"
"vmovups 4608(%rsi),%ymm13\n"
"FM64 10,15,3\n"
"VA64 8,12,10\n"
"VA64 8,14,8\n"
"VA64 13,11,15\n"
"VA64 13,9,13\n"
"FM64 10,13,0\n"
"FM64 8,15,4\n"
"vmovups 544(%rsi),%ymm10\n"
"vmovups 4640(%rsi),%ymm8\n"
"VA64 8,11,15\n"
"VA64 8,9,8\n"
"VA64 10,12,13\n"
"FM64 8,13,1\n"
"vmovups 4672(%rsi),%ymm8\n"
"VA64 10,14,10\n"
"FM64 15,10,5\n"
"VA64 8,9,15\n"
"VA64 8,11,8\n"
"vmovups 576(%rsi),%ymm13\n"
"VA64 13,12,10\n"
"VA64 13,14,13\n"
"FM64 8,13,6\n"
"vmovups 4704(%rsi),%ymm8\n"
"vmovups 608(%rsi),%ymm13\n"
"FM64 15,10,2\n"
"VA64 8,9,9\n"
"VA64 13,12,12\n"
"FM64 9,12,3\n"
"vbroadcastss 112(%r11),%ymm15\n"
"vbroadcastss -32(%rdi),%ymm10\n"
"VA64 8,11,11\n"
"VA64 13,14,14\n"
"FM64 11,14,7\n"
"vbroadcastss 112(%rdi),%ymm8\n"
"vbroadcastss -96(%r11),%ymm13\n"
"vmovups 15392(%rsi),%ymm9\n"
"vmovups 15360(%rsi),%ymm12\n"
"FM64 8,12,0\n"
"FM64 15,12,4\n"
"vmovups 15424(%rsi),%ymm11\n"
"FM64 8,9,1\n"
"FM64 15,9,5\n"
"FM64 8,11,2\n"
"vmovups 15456(%rsi),%ymm14\n"
"vmovups 15616(%rsi),%ymm9\n"
"FM64 15,11,6\n"
"vbroadcastss 116(%r11),%ymm12\n"
"vbroadcastss 116(%rdi),%ymm11\n"
"FM64 15,14,7\n"
"FM64 8,14,3\n"
"FM64 9,12,4\n"
"FM64 9,11,0\n"
"vmovups 15680(%rsi),%ymm15\n"
"vmovups 15648(%rsi),%ymm8\n"
"vbroadcastss -32(%r11),%ymm14\n"
"FM64 12,8,5\n"
"FM64 11,8,1\n"
"FM64 11,15,2\n"
"vbroadcastss -96(%rdi),%ymm9\n"
"vmovups 15712(%rsi),%ymm8\n"
"FM64 12,15,6\n"
"FM64 11,8,3\n"
"FM64 12,8,7\n"
"vmovups 2048(%rsi),%ymm12\n"
"vmovups 6144(%rsi),%ymm11\n"
"VA64 12,10,15\n"
"VA64 12,14,12\n"
"VA64 11,13,8\n"
"VA64 11,9,11\n"
"FM64 12,8,4\n"
"FM64 15,11,0\n"
"vmovups 2080(%rsi),%ymm15\n"
"vmovups 6176(%rsi),%ymm12\n"
"VA64 15,10,8\n"
"VA64 12,13,11\n"
"VA64 12,9,12\n"
"FM64 8,12,1\n"
"vmovups 6208(%rsi),%ymm8\n"
"VA64 15,14,15\n"
"FM64 11,15,5\n"
"vmovups 2112(%rsi),%ymm11\n"
"VA64 8,9,12\n"
"VA64 8,13,8\n"
"VA64 11,10,15\n"
"VA64 11,14,11\n"
"FM64 8,11,6\n"
"vmovups 6240(%rsi),%ymm8\n"
"vmovups 2144(%rsi),%ymm11\n"
"FM64 12,15,2\n"
"VA64 11,10,10\n"
"VA64 8,9,9\n"
"FM64 10,9,3\n"
"vbroadcastss 120(%r11),%ymm12\n"
"vbroadcastss -64(%r11),%ymm15\n"
"VA64 8,13,13\n"
"VA64 11,14,14\n"
"FM64 13,14,7\n"
"vmovups 15968(%rsi),%ymm8\n"
"vmovups 15872(%rsi),%ymm11\n"
"vbroadcastss 120(%rdi),%ymm10\n"
"vmovups 15904(%rsi),%ymm9\n"
"FM64 12,11,4\n"
"FM64 11,10,0\n"
"vbroadcastss -64(%rdi),%ymm13\n"
"FM64 10,9,1\n"
"FM64 12,9,5\n"
"vmovups 15936(%rsi),%ymm14\n"
"vmovups 16128(%rsi),%ymm11\n"
"FM64 8,10,3\n"
"FM64 10,14,2\n"
"vbroadcastss -128(%r11),%ymm10\n"
"FM64 12,8,7\n"
"FM64 12,14,6\n"
"vbroadcastss 124(%rdi),%ymm12\n"
"vmovups 16192(%rsi),%ymm8\n"
"vbroadcastss 124(%r11),%ymm9\n"
"FM64 8,9,6\n"
"FM64 11,12,0\n"
"FM64 11,9,4\n"
"vmovups 16160(%rsi),%ymm14\n"
"FM64 9,14,5\n"
"vmovups 0(%rsi),%ymm11\n"
"FM64 12,8,2\n"
"FM64 12,14,1\n"
"vmovups 16224(%rsi),%ymm8\n"
"FM64 12,8,3\n"
"FM64 9,8,7\n"
"vbroadcastss -128(%rdi),%ymm12\n"
"vmovups 4096(%rsi),%ymm9\n"
"VA64 11,13,14\n"
"VA64 9,12,8\n"
"FM64 14,8,0\n"
"\\store %ymm0,(%rdx)\n"
"VA64 9,10,9\n"
"VA64 11,15,11\n"
"FM64 9,11,4\n"
"\\store %ymm4,(%rbx)\n"
"vmovups 4128(%rsi),%ymm14\n"
"vmovups 32(%rsi),%ymm8\n"
"VA64 14,12,9\n"
"VA64 8,13,11\n"
"FM64 9,11,1\n"
"\\store %ymm1,32(%rdx)\n"
"VA64 8,15,8\n"
"VA64 14,10,14\n"
"FM64 8,14,5\n"
"\\store %ymm5,32(%rbx)\n"
"vmovups 4160(%rsi),%ymm9\n"
"vmovups 64(%rsi),%ymm11\n"
"VA64 9,12,8\n"
"VA64 11,13,14\n"
"FM64 8,14,2\n"
"\\store %ymm2,64(%rdx)\n"
"VA64 11,15,11\n"
"VA64 9,10,9\n"
"FM64 11,9,6\n"
"vmovaps (%r8),%ymm8\n"
"\\store %ymm6,64(%rbx)\n"
"vmovups 4192(%rsi),%ymm14\n"
"vmovups 96(%rsi),%ymm11\n"
"VA64 14,12,12\n"
"VA64 11,13,13\n"
"sub $0x8,%rcx\n"
"FM64 12,13,3\n"
"\\store %ymm3,96(%rdx)\n"
"VA64 11,15,15\n"
"VA64 14,10,10\n"
"FM64 15,10,7\n"
"vmovaps 32(%r8),%ymm9\n"
"\\store %ymm7,96(%rbx)\n"
"vbroadcastss (%rcx),%ymm14\n"
"dec %r9d\n"
"je L2ad6\\suffix\n"
"vbroadcastss 4(%rcx),%ymm11\n"
"vsubps %ymm14,%ymm8,%ymm0\n"
"vmovaps 96(%r8),%ymm12\n"
"vsubps %ymm14,%ymm9,%ymm1\n"
"vsubps %ymm11,%ymm8,%ymm4\n"
"vmovaps 64(%r8),%ymm8\n"
"sub $0x200,%r11\n"
"sub $0x200,%rdi\n"
"vsubps %ymm11,%ymm9,%ymm5\n"
"vsubps %ymm14,%ymm12,%ymm3\n"
"sub $0x200,%rdx\n"
"vsubps %ymm11,%ymm12,%ymm7\n"
"vsubps %ymm11,%ymm8,%ymm6\n"
"sub $0x200,%rbx\n"
"vsubps %ymm14,%ymm8,%ymm2\n"
"jmp L12cb\\suffix\n"
"L2ad6\\suffix:\n"
"dec %r10d\n"
"je L2b1a\\suffix\n"
"add $0x3d80,%rdi\n"
"add $0x3d80,%rdx\n"
"add $0x100,%rcx\n"
"sub $0x80,%rsi\n"
"sub $0x80,%rax\n"
"sub $0x80,%r8\n"
"vmovaps (%r8),%ymm0\n"
"vmovaps 32(%r8),%ymm1\n"
"vmovaps 64(%r8),%ymm2\n"
"vmovaps 96(%r8),%ymm3\n"
"jmp L121c\\suffix\n"
"L2b1a\\suffix:\n"
"pop %rbx\n"
"vzeroupper\n"
"ret\n"
".endm\n"
"GEMM64 n,vmovntps\n"
".p2align 12\n.skip 384,0x90\n"
"GEMM64 u,vmovups\n"
".purgem GEMM64\n"
".purgem FM64\n"
".purgem VA64\n"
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
__asm__(
".text\n"
".p2align 6\n"
"drive64:\n"
"mov %r9,%rax\n"
".set w64,0\n"
".rept 12\n"
".set j64,0\n"
".rept 8\n"
"vmovups 9216+512*w64+32*j64(%rsi),%ymm0\n"
"vmovups 9472+512*w64+32*j64(%rsi),%ymm1\n"
"vblendps $170,%ymm1,%ymm0,%ymm2\n"
"vblendps $85,%ymm1,%ymm0,%ymm3\n"
"vmovaps %ymm2,512*w64+32*j64(%rax)\n"
"vmovaps %ymm3,256+512*w64+32*j64(%rax)\n"
".set j64,j64+1\n"
".endr\n"
".set w64,w64+1\n"
".endr\n"
"add $128,%rax\n"
"vmovaps 128(%r8),%ymm0\n"
"vmovaps 160(%r8),%ymm1\n"
"vmovaps 192(%r8),%ymm2\n"
"vmovaps 224(%r8),%ymm3\n"
"add $128,%rsi\n"
"add $128,%rdx\n"
"add $128,%r8\n"
"test $31,%dl\njnz L1200u\njmp L1200n\n"
);

extern void sweep(const float*,const float*,float*,float*,float*,float*) __asm__("drive64");
static float windows[10*1024] __attribute__((aligned(65536)));

INLINE V rawmx(V x,V y){
 return _mm256_castsi256_ps(_mm256_max_epu32(_mm256_castps_si256(x),_mm256_castps_si256(y)));
}
INLINE __m128 quad_power(V a,V b,V c,V d){
 V l=ADD(_mm256_unpacklo_ps(a,b),_mm256_unpackhi_ps(a,b));
 V h=ADD(_mm256_unpacklo_ps(c,d),_mm256_unpackhi_ps(c,d));
 V f=ADD(_mm256_shuffle_ps(l,h,0xee),_mm256_shuffle_ps(l,h,0x44));
 return _mm_add_ps(_mm256_castps256_ps128(f),_mm256_extractf128_ps(f,1));
}
INLINE __m256i twice(V v) {
 __m256i a=_mm256_castps_si256(v);
 return _mm256_add_epi32(a,a);
}
INLINE V node64(V a,V b) {
 V r;
 __asm__("vaddps %2,%1,%0":"=x"(r):"x"(a),"x"(b));
 return r;
}
INLINE __m128 node4(__m128 a,__m128 b){
 __m128 r;
 __asm__("vaddps %2,%1,%0":"=x"(r):"x"(a),"x"(b));
 return r;
}
INLINE __m128 two64(const float *p){
 __m128 u=_mm_loadu_ps(p+32),v=_mm_loadu_ps(p+96);
 return _mm_mul_ps(_mm_movelh_ps(u,v),_mm_movehl_ps(v,u));
}
INLINE __m128i left(const float *p,float *restrict x,V *mark){
 __m128i top=_mm_setzero_si128();
 V l=ZERO,h=ZERO;
 _Pragma("GCC unroll 1")
 for(int i=0;i<64;i+=4){
  V z[4];
  _Pragma("GCC unroll 4")
  for(int r=0;r<4;r++){
   const float *a=p+64*(i+r);
   V m=_mm256_mul_ps(LOAD(a),LOAD(a+16));
   l=_mm256_or_ps(l,m);
   z[r]=_mm256_fmadd_ps(LOAD(a+8),LOAD(a+24),m);
   h=_mm256_or_ps(h,z[r]);
  }
  __m128 a=quad_power(z[0],z[1],z[2],z[3]);
  __m128 d0=two64(p+64*i), d1=two64(p+64*(i+2));
  V e=_mm256_insertf128_ps(_mm256_castps128_ps256(d0),d1,1);
  l=_mm256_or_ps(l,e);
  a=node4(a,node4(_mm_shuffle_ps(d0,d1,136),_mm_shuffle_ps(d0,d1,221)));
  _mm_store_ps(x+i,a);
  __m128i d=_mm_castps_si128(a);
  top=_mm_max_epu32(top,_mm_add_epi32(d,d));
 }
 *mark=_mm256_or_ps(l,h);
 return top;
}
INLINE __m256i right(const float *p,float *restrict y,V *mark){
 __m256i top=_mm256_setzero_si256();
 V l=ZERO,h=ZERO;
 _Pragma("GCC unroll 1")
 for(int j=0;j<8;j++){
  V z[4];
  _Pragma("GCC unroll 4")
  for(int k=0;k<4;k++){
   V v[2];
   _Pragma("GCC unroll 2")
   for(int b=0;b<2;b++){
    const float *q=p+64*(k+4*b)+8*j;
    V m=_mm256_mul_ps(LOAD(q),LOAD(q+1024));
    l=_mm256_or_ps(l,m);
    v[b]=_mm256_fmadd_ps(LOAD(q+512),LOAD(q+1536),m);
    h=_mm256_or_ps(h,v[b]);
   }
   z[k]=node64(v[0],v[1]);
  }
  V s=node64(node64(z[0],z[1]),node64(z[2],z[3]));
  const float *b=p+2048+8*j;
  V d0=_mm256_mul_ps(LOAD(b),LOAD(b+128));
  V d1=_mm256_mul_ps(LOAD(b+64),LOAD(b+192));
  h=_mm256_or_ps(h,_mm256_or_ps(d0,d1));
  s=node64(s,node64(d0,d1));
  STORE(y+8*j,SUB(ZERO,s));
  top=_mm256_max_epu32(top,twice(s));
 }
 *mark=_mm256_or_ps(*mark,_mm256_or_ps(l,h));
 return top;
}
INLINE __m256i opposite64(const float *a,const float *b){
 V p[8];
 _Pragma("GCC unroll 8")
 for(int j=0;j<8;j++)p[j]=LOAD(a+8*j);
 _Pragma("GCC unroll 8")
 for(int g=0;g<8;g++){
  _Pragma("GCC unroll 8")
  for(int j=0;j<8;j++)p[j]=_mm256_and_ps(p[j],LOAD(b+64*(8*g+j)));
 }
 p[0]=_mm256_and_ps(p[0],p[4]);
 p[1]=_mm256_and_ps(p[1],p[5]);
 p[2]=_mm256_and_ps(p[2],p[6]);
 p[3]=_mm256_and_ps(p[3],p[7]);
 p[0]=_mm256_and_ps(p[0],p[2]);
 p[1]=_mm256_and_ps(p[1],p[3]);
 p[0]=_mm256_and_ps(p[0],p[1]);
 return _mm256_andnot_si256(_mm256_castps_si256(p[0]),_mm256_set1_epi32(0x30000000));
}
static __attribute__((noinline,cold)) int huge64(const float *a,const float *b){
 for(int i=0;i<4096;i++){
  if((bits64(a+i)&0x7fffffff)>=0x5b800000u||(bits64(b+i)&0x7fffffff)>=0x5b800000u)return 1;
 }
 return 0;
}
HOT void reduce_panel(const float *A,const float *B,float *C){
 uintptr_t off=(uintptr_t)B;
 unsigned flip=0x73516240u>>(((off^(uintptr_t)windows)>>23)&28);
 unsigned loc=(((off>>12)+6)^flip)&7;
 float *y=windows+1024*loc+(((off>>2)+992)&1008);
 V seen;
 __m128i a=left(A,y+64,&seen);
 __m256i b=right(B,y,&seen);
 __m256i peak=_mm256_max_epu32(_mm256_broadcastsi128_si256(a),b);
 __m256i limit=twice(_mm256_set1_ps(6.875f));
 __m256i hazard=_mm256_xor_si256(_mm256_max_epu32(peak,limit),limit);
 hazard=_mm256_or_si256(hazard,_mm256_and_si256(_mm256_castps_si256(seen),_mm256_set1_epi32(0x40000000)));
 if(_mm_getcsr()&0x8040u){
  hazard=_mm256_or_si256(hazard,opposite64(A,B));
 }else{
  V lo=_mm256_and_ps(LOAD(A),LOAD(A+8));
  V hi=_mm256_and_ps(LOAD(A+16),LOAD(A+24));
  hi=_mm256_and_ps(hi,LOAD(A+32));
  __m256i p=_mm256_castps_si256(_mm256_and_ps(lo,hi));
  hazard=_mm256_or_si256(hazard,_mm256_andnot_si256(p,_mm256_set1_epi32(0x30000000)));
 }
 __m256i any=hazard;
 if(!_mm256_testz_si256(any,any)){
  if(huge64(A,B)){wide64(A,B,C,64,64,64);return;}
  direct(A,B,C);return;
 }
 float folded[1536] ALIGN;
 sweep(A,B,C,y+64,y,folded);
 if(!((uintptr_t)C&31))_mm_sfence();
}
#endif
void challenge_gemm(const float*A,const float*B,float*C,int M,int N,int K){
#if defined(__x86_64__) && defined(__ELF__) && defined(__AVX2__) && defined(__FMA__)
 if(M==64 && N==64 && K==64 && !(_mm_getcsr()&0x6000u)){reduce_panel(A,B,C);return;}
#endif
 wide64(A,B,C,M,N,K);
}
