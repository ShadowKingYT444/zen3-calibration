/* Terry-Ding, MIT. N64 with a 2x40 rotating six-pair calendar,
 * a 3x24 edge, and a last-row four-chain direct tail. Full norm and
 * signed projections from one pass. Non-nearest and extreme inputs
 * go to widened products. Derived from our #40706 and local scalar
 * 3x24 fold experiment. Upstream descriptions and notices follow.
 */
/* Terry-Ding 2026, MIT. A 3x24 AVX2 core with six paired sites,
 * three direct sites per two K terms. Rotate the direct row. Fold one
 * B term into an add before it is reloaded for two later uses.
 * New assembly and three-role packing. Balanced direct and interface
 * from our #34788 and #33927. Historical MIT credits follow.
 */
/* MIT. @Terry-Ding. Adapted panel functions from Lexovian #29562.
 * Bounded cache forecasts, adapted #29915 with an all-output peak guard, new projections and scratch placement.
 * Original notices follow. */
/* WERR Zen 3 Milan N=128 v16 (4-instr 1-cycle Higham guard + xi-WAW break on #29495 kamenlevi / #26741 tcb_dna / #16887 Lexovian, MIT) by Lexovian. */
/* Changes by kamenlevi, December 2026: instruction order and registers from a timing search on Zen 3, same arithmetic. Direct source: autoprize #26741 by tcb_dna, MIT. */
/* MIT License

Copyright (c) 2026 AutoPrize & Contributors (sgemm-claude, muatfan-Najm, CubeJerry, rpinho, zianyan)
Copyright (c) 2026 the authors of the upstream entries credited below (tugay, zmtrx, Lexovian, tcb_dna, saatvik-viniak,
apullin, CubeJerry, antoine-olivier) and SohaibAli9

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
/* Derived from autoprize entry #13816 by apullin (apullin-n128-c6a-s4-6882), the n=128 #2 on 2026-12-15,
 * MIT-licensed public entry. Kernels derived from it must keep
 * a header naming entry #13816 by apullin. */
/* tcb_dna: changed from the entry above: instruction order of the main tile,
 * place of each vector in the packed B,
 * the start of the next tile mixed into the last group, one load for both row sums. Found by a timing search on Zen 3, arithmetic unchanged.
 * B is now packed by two passes of four rows by 16 columns each, instead of one pass of two rows by 32,
 * and the packed panel starts at a fixed distance from the B columns of its panel (tcb_dna).
 * This version: new instruction order, searched by timing whole calls; the scratch block is chosen from the addresses of A, B and C, no clock and no state between calls; fixed registers for the pointers (tcb_dna).
 * Register reuse in this tile was also studied in entry #16887 by Lexovian.
 * The tile change started from the leaf of entry #24930 by SohaibAli9. */
/* SPDX-License-Identifier: MIT
 * Adapt the early B loads of champ_n32_v7 to packed Winograd sums.
 * After the top FMA for columns 16..23, load both vectors for
 * columns 24..31 into ymm0/1. Finish the bottom row in ymm4/5,
 * then reuse those registers for the last vector's top row.
 * Keep the eight accumulators in ymm8..15 for shorter VEX encodings
 * on the additions that form the two factors.
 * Copyright (c) 2026 AutoPrize contributors
 * Adapted from apullin champ_n128_v5. Prefetch the two outside lines
 * of each row of the reduction slice, eight rows ahead. Its 12 scratch
 * windows are gone here. The B panel starts at float 1952.
 * Based on tcb_dna #12463, tugay #12348 and apullin champ_n128_v4
 * and #10268. Pack four eta vectors while computing the first tile.
 * Keep the two high-half loads ahead of the low-half streaming stores.
 *
 * Zen 3 SGEMM for 128 x 128, derived from MIT-licensed AutoPrize work by
 * CubeJerry (#2176), tcb_dna (#2278, #2743, #2917, #4091, #4599),
 * saatvik-viniak (#2328, #2835, #2944, #4671) and tugay (#4561).
 * The packed loop follows the paired stores and the vector load order
 * developed with Lexovian (#7768). The packed loop alignment and the
 * offset of the B panel are tuned together. Workspace selection uses
 * the input addresses to stagger the scratch and matrix streams.
 *
 * Four 32-column panels share a row correction pass. In each panel the
 * first four rows pack B while accumulating their results. The remaining
 * tiles reuse that 16 KiB copy. Each group combines two direct products
 * and a Winograd pair with k indices eight apart. The corrections remove
 * the extra row and column products introduced by the pair.
 */
/* Terry-Ding MIT. All 64 coordinates contribute to a squared-norm
 * certificate for every row and every column. Reuse the two self-products
 * and guard the corrected sweep below the 32 binade. Derived from our
 * #40583 and #35894. Their descriptions and upstream notices follow. */
/* Terry-Ding MIT. Before the paired sweep, require pair energies below two.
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

typedef __m256 V;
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
INLINE int above64(__m256i a,int n){
 __m256i b=_mm256_set1_epi32(n);
 __m256i h=_mm256_xor_si256(_mm256_max_epu32(a,b),b);
 return !_mm256_testz_si256(h,h);
}
__asm__(
".text\n"
".p2align 6\n"
".type td_meter40,@function\n"
"td_meter40:\n"
"vpxor %xmm15,%xmm15,%xmm15\n"
"mov $16,%r8d\n"
".p2align 5\n"
"1:\n"
"vmovups 0(%rdi),%ymm8\n"
"vmovups 128(%rdi),%ymm9\n"
"vmulps %ymm8,%ymm9,%ymm0\n"
"vmulps %ymm8,%ymm8,%ymm4\n"
"vfmadd231ps %ymm9,%ymm9,%ymm4\n"
"vmovups 256(%rdi),%ymm10\n"
"vmovups 384(%rdi),%ymm11\n"
"vmulps %ymm10,%ymm11,%ymm1\n"
"vmulps %ymm10,%ymm10,%ymm5\n"
"vfmadd231ps %ymm11,%ymm11,%ymm5\n"
"vmovups 512(%rdi),%ymm12\n"
"vmovups 640(%rdi),%ymm13\n"
"vmulps %ymm12,%ymm13,%ymm2\n"
"vmulps %ymm12,%ymm12,%ymm6\n"
"vfmadd231ps %ymm13,%ymm13,%ymm6\n"
"vmovups 768(%rdi),%ymm8\n"
"vmovups 896(%rdi),%ymm9\n"
"vmulps %ymm8,%ymm9,%ymm3\n"
"vmulps %ymm8,%ymm8,%ymm7\n"
"vfmadd231ps %ymm9,%ymm9,%ymm7\n"
"vmovups 32(%rdi),%ymm8\n"
"vmovups 160(%rdi),%ymm9\n"
"vfmadd231ps %ymm8,%ymm9,%ymm0\n"
"vfmadd231ps %ymm8,%ymm8,%ymm4\n"
"vfmadd231ps %ymm9,%ymm9,%ymm4\n"
"vmovups 288(%rdi),%ymm10\n"
"vmovups 416(%rdi),%ymm11\n"
"vfmadd231ps %ymm10,%ymm11,%ymm1\n"
"vfmadd231ps %ymm10,%ymm10,%ymm5\n"
"vfmadd231ps %ymm11,%ymm11,%ymm5\n"
"vmovups 544(%rdi),%ymm12\n"
"vmovups 672(%rdi),%ymm13\n"
"vfmadd231ps %ymm12,%ymm13,%ymm2\n"
"vfmadd231ps %ymm12,%ymm12,%ymm6\n"
"vfmadd231ps %ymm13,%ymm13,%ymm6\n"
"vmovups 800(%rdi),%ymm8\n"
"vmovups 928(%rdi),%ymm9\n"
"vfmadd231ps %ymm8,%ymm9,%ymm3\n"
"vfmadd231ps %ymm8,%ymm8,%ymm7\n"
"vfmadd231ps %ymm9,%ymm9,%ymm7\n"
"vmovups 64(%rdi),%ymm8\n"
"vmovups 192(%rdi),%ymm9\n"
"vfmadd231ps %ymm8,%ymm9,%ymm0\n"
"vfmadd231ps %ymm8,%ymm8,%ymm4\n"
"vfmadd231ps %ymm9,%ymm9,%ymm4\n"
"vmovups 320(%rdi),%ymm10\n"
"vmovups 448(%rdi),%ymm11\n"
"vfmadd231ps %ymm10,%ymm11,%ymm1\n"
"vfmadd231ps %ymm10,%ymm10,%ymm5\n"
"vfmadd231ps %ymm11,%ymm11,%ymm5\n"
"vmovups 576(%rdi),%ymm12\n"
"vmovups 704(%rdi),%ymm13\n"
"vfmadd231ps %ymm12,%ymm13,%ymm2\n"
"vfmadd231ps %ymm12,%ymm12,%ymm6\n"
"vfmadd231ps %ymm13,%ymm13,%ymm6\n"
"vmovups 832(%rdi),%ymm8\n"
"vmovups 960(%rdi),%ymm9\n"
"vfmadd231ps %ymm8,%ymm9,%ymm3\n"
"vfmadd231ps %ymm8,%ymm8,%ymm7\n"
"vfmadd231ps %ymm9,%ymm9,%ymm7\n"
"vmovups 96(%rdi),%ymm8\n"
"vmovups 224(%rdi),%ymm9\n"
"vfmadd231ps %ymm8,%ymm9,%ymm0\n"
"vfmadd231ps %ymm8,%ymm8,%ymm4\n"
"vfmadd231ps %ymm9,%ymm9,%ymm4\n"
"vmovups 352(%rdi),%ymm10\n"
"vmovups 480(%rdi),%ymm11\n"
"vfmadd231ps %ymm10,%ymm11,%ymm1\n"
"vfmadd231ps %ymm10,%ymm10,%ymm5\n"
"vfmadd231ps %ymm11,%ymm11,%ymm5\n"
"vmovups 608(%rdi),%ymm12\n"
"vmovups 736(%rdi),%ymm13\n"
"vfmadd231ps %ymm12,%ymm13,%ymm2\n"
"vfmadd231ps %ymm12,%ymm12,%ymm6\n"
"vfmadd231ps %ymm13,%ymm13,%ymm6\n"
"vmovups 864(%rdi),%ymm8\n"
"vmovups 992(%rdi),%ymm9\n"
"vfmadd231ps %ymm8,%ymm9,%ymm3\n"
"vfmadd231ps %ymm8,%ymm8,%ymm7\n"
"vfmadd231ps %ymm9,%ymm9,%ymm7\n"
"vextractf128 $1,%ymm0,%xmm8\n"
"vaddps %xmm8,%xmm0,%xmm0\n"
"vextractf128 $1,%ymm1,%xmm9\n"
"vaddps %xmm9,%xmm1,%xmm1\n"
"vextractf128 $1,%ymm2,%xmm10\n"
"vaddps %xmm10,%xmm2,%xmm2\n"
"vextractf128 $1,%ymm3,%xmm11\n"
"vaddps %xmm11,%xmm3,%xmm3\n"
"vunpcklps %xmm1,%xmm0,%xmm8\n"
"vunpckhps %xmm1,%xmm0,%xmm9\n"
"vunpcklps %xmm3,%xmm2,%xmm10\n"
"vunpckhps %xmm3,%xmm2,%xmm11\n"
"vshufps $0x44,%xmm10,%xmm8,%xmm0\n"
"vshufps $0xee,%xmm10,%xmm8,%xmm1\n"
"vshufps $0x44,%xmm11,%xmm9,%xmm2\n"
"vshufps $0xee,%xmm11,%xmm9,%xmm3\n"
"vaddps %xmm0,%xmm3,%xmm8\n"
"vaddps %xmm1,%xmm2,%xmm9\n"
"vaddps %xmm0,%xmm1,%xmm10\n"
"vaddps %xmm2,%xmm3,%xmm11\n"
"vaddps %xmm8,%xmm9,%xmm12\n"
"vblendps $10,%xmm9,%xmm8,%xmm13\n"
"vblendps $10,%xmm10,%xmm11,%xmm14\n"
"vmovaps %xmm12,0(%rdx)\n"
"vmovaps %xmm13,256(%rdx)\n"
"vmovaps %xmm14,512(%rdx)\n"
"vmovaps %xmm9,768(%rdx)\n"
"vaddps %xmm2,%xmm8,%xmm10\n"
"vaddps %xmm1,%xmm8,%xmm11\n"
"vmovaps %xmm10,1024(%rdx)\n"
"vmovaps %xmm11,1280(%rdx)\n"
"vunpcklps %ymm5,%ymm4,%ymm8\n"
"vunpckhps %ymm5,%ymm4,%ymm9\n"
"vunpcklps %ymm7,%ymm6,%ymm10\n"
"vunpckhps %ymm7,%ymm6,%ymm11\n"
"vaddps %ymm9,%ymm8,%ymm8\n"
"vaddps %ymm11,%ymm10,%ymm10\n"
"vshufps $0x44,%ymm10,%ymm8,%ymm9\n"
"vshufps $0xee,%ymm10,%ymm8,%ymm11\n"
"vaddps %ymm9,%ymm11,%ymm4\n"
"vextractf128 $1,%ymm4,%xmm8\n"
"vaddps %xmm8,%xmm4,%xmm4\n"
"vpmaxud %xmm4,%xmm15,%xmm15\n"
"add $1024,%rdi\n"
"add $16,%rdx\n"
"dec %r8d\n"
"jnz 1b\n"
"xor %eax,%eax\n"
".p2align 6\n"
"2:\n"
"vxorps %xmm0,%xmm0,%xmm0\n"
"vxorps %xmm1,%xmm1,%xmm1\n"
"vxorps %xmm2,%xmm2,%xmm2\n"
"vxorps %xmm3,%xmm3,%xmm3\n"
"vxorps %xmm4,%xmm4,%xmm4\n"
"vxorps %xmm5,%xmm5,%xmm5\n"
"vxorps %xmm6,%xmm6,%xmm6\n"
"vxorps %xmm7,%xmm7,%xmm7\n"
".irp i,0,4,8,12,16,20,24,28\n"
"vmovups 0+256*\\i(%rsi),%ymm8\n"
"vmovups 8192+256*\\i(%rsi),%ymm9\n"
"vfnmadd231ps %ymm8,%ymm9,%ymm0\n"
"vfmadd231ps %ymm8,%ymm8,%ymm4\n"
"vfmadd231ps %ymm9,%ymm9,%ymm4\n"
"vmovups 256+256*\\i(%rsi),%ymm10\n"
"vmovups 8448+256*\\i(%rsi),%ymm11\n"
"vfnmadd231ps %ymm10,%ymm11,%ymm1\n"
"vfmadd231ps %ymm10,%ymm10,%ymm5\n"
"vfmadd231ps %ymm11,%ymm11,%ymm5\n"
"vmovups 512+256*\\i(%rsi),%ymm12\n"
"vmovups 8704+256*\\i(%rsi),%ymm13\n"
"vfnmadd231ps %ymm12,%ymm13,%ymm2\n"
"vfmadd231ps %ymm12,%ymm12,%ymm6\n"
"vfmadd231ps %ymm13,%ymm13,%ymm6\n"
"vmovups 768+256*\\i(%rsi),%ymm8\n"
"vmovups 8960+256*\\i(%rsi),%ymm9\n"
"vfnmadd231ps %ymm8,%ymm9,%ymm3\n"
"vfmadd231ps %ymm8,%ymm8,%ymm7\n"
"vfmadd231ps %ymm9,%ymm9,%ymm7\n"
".endr\n"
"vaddps %ymm4,%ymm5,%ymm4\n"
"vaddps %ymm6,%ymm7,%ymm6\n"
"vaddps %ymm4,%ymm6,%ymm6\n"
"vpmaxud %ymm6,%ymm15,%ymm15\n"
"vaddps %ymm0,%ymm3,%ymm8\n"
"vaddps %ymm1,%ymm2,%ymm9\n"
"test %eax,%eax\n"
"jz 4f\n"
"cmp $3,%eax\n"
"jb 5f\n"
"cmp $5,%eax\n"
"jb 6f\n"
"vaddps %ymm2,%ymm8,%ymm10\n"
"vaddps %ymm1,%ymm8,%ymm11\n"
"vmovaps %ymm9,0(%rcx)\n"
"vmovaps %ymm10,32(%rcx)\n"
"vmovaps %ymm11,64(%rcx)\n"
"add $96,%rcx\n"
"jmp 3f\n"
"4:\n"
"vaddps %ymm9,%ymm8,%ymm10\n"
"vmovaps %ymm10,(%rcx)\n"
"add $32,%rcx\n"
"jmp 3f\n"
"6:\n"
"vaddps %ymm2,%ymm3,%ymm8\n"
"vaddps %ymm0,%ymm1,%ymm9\n"
"5:\n"
"vmovaps %ymm8,0(%rcx)\n"
"vmovaps %ymm9,32(%rcx)\n"
"add $64,%rcx\n"
"3:\n"
"add $32,%rsi\n"
"inc %eax\n"
"cmp $8,%eax\n"
"jne 2b\n"
"vmovdqa %ymm15,%ymm0\n"
"ret\n"
".size td_meter40,.-td_meter40\n"
".text\n"
".p2align 6\n"
".type td_tile40,@function\n"
"td_tile40:\n"
"mov $32,%r9d\n"
".p2align 6\n"
"1:\n"
"vbroadcastss 0(%rcx),%ymm0\n"
"vbroadcastss 4(%rcx),%ymm1\n"
"vmovaps 0(%r8),%ymm4\n"
"vsubps %ymm0,%ymm4,%ymm6\n"
"vsubps %ymm1,%ymm4,%ymm11\n"
"vbroadcastss 256(%rcx),%ymm0\n"
"vbroadcastss 260(%rcx),%ymm1\n"
"vmovaps 32(%r8),%ymm4\n"
"vsubps %ymm0,%ymm4,%ymm7\n"
"vmovaps 64(%r8),%ymm4\n"
"vsubps %ymm1,%ymm4,%ymm12\n"
"vmovaps 96(%r8),%ymm4\n"
"vsubps %ymm0,%ymm4,%ymm8\n"
"vmovaps 128(%r8),%ymm4\n"
"vsubps %ymm1,%ymm4,%ymm13\n"
"vbroadcastss 512(%rcx),%ymm0\n"
"vbroadcastss 516(%rcx),%ymm1\n"
"vmovaps 160(%r8),%ymm4\n"
"vsubps %ymm0,%ymm4,%ymm9\n"
"vmovaps 192(%r8),%ymm4\n"
"vsubps %ymm1,%ymm4,%ymm14\n"
"vmovaps 224(%r8),%ymm4\n"
"vsubps %ymm0,%ymm4,%ymm10\n"
"vmovaps 256(%r8),%ymm4\n"
"vsubps %ymm1,%ymm4,%ymm15\n"
".irp i,0,4,8,12,16,20,24,28\n"
"vbroadcastss 0+4*\\i(%rdi),%ymm0\n"
"vmovups 0+256*\\i(%rsi),%ymm4\n"
"vbroadcastss 128+4*\\i(%rdi),%ymm1\n"
"vmovups 8192+256*\\i(%rsi),%ymm5\n"
"vaddps %ymm5,%ymm0,%ymm2\n"
"vaddps %ymm4,%ymm1,%ymm3\n"
"vfmadd231ps %ymm3,%ymm2,%ymm6\n"
"vbroadcastss 256+4*\\i(%rdi),%ymm2\n"
"vbroadcastss 384+4*\\i(%rdi),%ymm3\n"
"vaddps %ymm5,%ymm2,%ymm5\n"
"vaddps %ymm4,%ymm3,%ymm4\n"
"vfmadd231ps %ymm4,%ymm5,%ymm11\n"
"vmovups 96+256*\\i(%rsi),%ymm4\n"
"vmovups 8288+256*\\i(%rsi),%ymm5\n"
"vfmadd231ps %ymm4,%ymm0,%ymm9\n"
"vaddps %ymm4,%ymm3,%ymm4\n"
"vfmadd231ps %ymm5,%ymm1,%ymm9\n"
"vaddps %ymm5,%ymm2,%ymm5\n"
"vfmadd231ps %ymm5,%ymm4,%ymm14\n"
"vmovups 128+256*\\i(%rsi),%ymm4\n"
"vmovups 8320+256*\\i(%rsi),%ymm5\n"
"vfmadd231ps %ymm4,%ymm0,%ymm10\n"
"vaddps %ymm4,%ymm3,%ymm4\n"
"vfmadd231ps %ymm5,%ymm1,%ymm10\n"
"vaddps %ymm5,%ymm2,%ymm5\n"
"vfmadd231ps %ymm5,%ymm4,%ymm15\n"
"vmovups 32+256*\\i(%rsi),%ymm4\n"
"vmovups 8224+256*\\i(%rsi),%ymm5\n"
"vfmadd231ps %ymm4,%ymm2,%ymm12\n"
"vaddps %ymm4,%ymm1,%ymm4\n"
"vfmadd231ps %ymm5,%ymm3,%ymm12\n"
"vaddps %ymm5,%ymm0,%ymm5\n"
"vfmadd231ps %ymm5,%ymm4,%ymm7\n"
"vmovups 64+256*\\i(%rsi),%ymm4\n"
"vmovups 8256+256*\\i(%rsi),%ymm5\n"
"vfmadd231ps %ymm4,%ymm2,%ymm13\n"
"vaddps %ymm4,%ymm1,%ymm4\n"
"vfmadd231ps %ymm5,%ymm3,%ymm13\n"
"vaddps %ymm5,%ymm0,%ymm5\n"
"vfmadd231ps %ymm5,%ymm4,%ymm8\n"
"vbroadcastss 4+4*\\i(%rdi),%ymm0\n"
"vmovups 256+256*\\i(%rsi),%ymm4\n"
"vbroadcastss 132+4*\\i(%rdi),%ymm1\n"
"vmovups 8448+256*\\i(%rsi),%ymm5\n"
"vaddps %ymm5,%ymm0,%ymm2\n"
"vaddps %ymm4,%ymm1,%ymm3\n"
"vfmadd231ps %ymm3,%ymm2,%ymm6\n"
"vbroadcastss 260+4*\\i(%rdi),%ymm2\n"
"vbroadcastss 388+4*\\i(%rdi),%ymm3\n"
"vaddps %ymm5,%ymm2,%ymm5\n"
"vaddps %ymm4,%ymm3,%ymm4\n"
"vfmadd231ps %ymm4,%ymm5,%ymm11\n"
"vmovups 288+256*\\i(%rsi),%ymm4\n"
"vmovups 8480+256*\\i(%rsi),%ymm5\n"
"vfmadd231ps %ymm4,%ymm0,%ymm7\n"
"vaddps %ymm4,%ymm3,%ymm4\n"
"vfmadd231ps %ymm5,%ymm1,%ymm7\n"
"vaddps %ymm5,%ymm2,%ymm5\n"
"vfmadd231ps %ymm5,%ymm4,%ymm12\n"
"vmovups 320+256*\\i(%rsi),%ymm4\n"
"vmovups 8512+256*\\i(%rsi),%ymm5\n"
"vfmadd231ps %ymm4,%ymm0,%ymm8\n"
"vaddps %ymm4,%ymm3,%ymm4\n"
"vfmadd231ps %ymm5,%ymm1,%ymm8\n"
"vaddps %ymm5,%ymm2,%ymm5\n"
"vfmadd231ps %ymm5,%ymm4,%ymm13\n"
"vmovups 352+256*\\i(%rsi),%ymm4\n"
"vmovups 8544+256*\\i(%rsi),%ymm5\n"
"vfmadd231ps %ymm4,%ymm0,%ymm9\n"
"vaddps %ymm4,%ymm3,%ymm4\n"
"vfmadd231ps %ymm5,%ymm1,%ymm9\n"
"vaddps %ymm5,%ymm2,%ymm5\n"
"vfmadd231ps %ymm5,%ymm4,%ymm14\n"
"vmovups 384+256*\\i(%rsi),%ymm4\n"
"vmovups 8576+256*\\i(%rsi),%ymm5\n"
"vfmadd231ps %ymm4,%ymm0,%ymm10\n"
"vaddps %ymm4,%ymm3,%ymm4\n"
"vfmadd231ps %ymm5,%ymm1,%ymm10\n"
"vaddps %ymm5,%ymm2,%ymm5\n"
"vfmadd231ps %ymm5,%ymm4,%ymm15\n"
"vbroadcastss 8+4*\\i(%rdi),%ymm0\n"
"vmovups 512+256*\\i(%rsi),%ymm4\n"
"vbroadcastss 136+4*\\i(%rdi),%ymm1\n"
"vmovups 8704+256*\\i(%rsi),%ymm5\n"
"vaddps %ymm5,%ymm0,%ymm2\n"
"vaddps %ymm4,%ymm1,%ymm3\n"
"vfmadd231ps %ymm3,%ymm2,%ymm6\n"
"vbroadcastss 264+4*\\i(%rdi),%ymm2\n"
"vbroadcastss 392+4*\\i(%rdi),%ymm3\n"
"vaddps %ymm5,%ymm2,%ymm5\n"
"vaddps %ymm4,%ymm3,%ymm4\n"
"vfmadd231ps %ymm4,%ymm5,%ymm11\n"
"vmovups 608+256*\\i(%rsi),%ymm4\n"
"vmovups 8800+256*\\i(%rsi),%ymm5\n"
"vfmadd231ps %ymm4,%ymm2,%ymm14\n"
"vaddps %ymm4,%ymm1,%ymm4\n"
"vfmadd231ps %ymm5,%ymm3,%ymm14\n"
"vaddps %ymm5,%ymm0,%ymm5\n"
"vfmadd231ps %ymm5,%ymm4,%ymm9\n"
"vmovups 640+256*\\i(%rsi),%ymm4\n"
"vmovups 8832+256*\\i(%rsi),%ymm5\n"
"vfmadd231ps %ymm4,%ymm2,%ymm15\n"
"vaddps %ymm4,%ymm1,%ymm4\n"
"vfmadd231ps %ymm5,%ymm3,%ymm15\n"
"vaddps %ymm5,%ymm0,%ymm5\n"
"vfmadd231ps %ymm5,%ymm4,%ymm10\n"
"vmovups 544+256*\\i(%rsi),%ymm4\n"
"vmovups 8736+256*\\i(%rsi),%ymm5\n"
"vfmadd231ps %ymm4,%ymm0,%ymm7\n"
"vaddps %ymm4,%ymm3,%ymm4\n"
"vfmadd231ps %ymm5,%ymm1,%ymm7\n"
"vaddps %ymm5,%ymm2,%ymm5\n"
"vfmadd231ps %ymm5,%ymm4,%ymm12\n"
"vmovups 576+256*\\i(%rsi),%ymm4\n"
"vmovups 8768+256*\\i(%rsi),%ymm5\n"
"vfmadd231ps %ymm4,%ymm0,%ymm8\n"
"vaddps %ymm4,%ymm3,%ymm4\n"
"vfmadd231ps %ymm5,%ymm1,%ymm8\n"
"vaddps %ymm5,%ymm2,%ymm5\n"
"vfmadd231ps %ymm5,%ymm4,%ymm13\n"
"vbroadcastss 12+4*\\i(%rdi),%ymm0\n"
"vmovups 768+256*\\i(%rsi),%ymm4\n"
"vbroadcastss 140+4*\\i(%rdi),%ymm1\n"
"vmovups 8960+256*\\i(%rsi),%ymm5\n"
"vaddps %ymm5,%ymm0,%ymm2\n"
"vaddps %ymm4,%ymm1,%ymm3\n"
"vfmadd231ps %ymm3,%ymm2,%ymm6\n"
"vbroadcastss 268+4*\\i(%rdi),%ymm2\n"
"vbroadcastss 396+4*\\i(%rdi),%ymm3\n"
"vaddps %ymm5,%ymm2,%ymm5\n"
"vaddps %ymm4,%ymm3,%ymm4\n"
"vfmadd231ps %ymm4,%ymm5,%ymm11\n"
"vmovups 800+256*\\i(%rsi),%ymm4\n"
"vmovups 8992+256*\\i(%rsi),%ymm5\n"
"vfmadd231ps %ymm4,%ymm2,%ymm12\n"
"vaddps %ymm4,%ymm1,%ymm4\n"
"vfmadd231ps %ymm5,%ymm3,%ymm12\n"
"vaddps %ymm5,%ymm0,%ymm5\n"
"vfmadd231ps %ymm5,%ymm4,%ymm7\n"
"vmovups 832+256*\\i(%rsi),%ymm4\n"
"vmovups 9024+256*\\i(%rsi),%ymm5\n"
"vfmadd231ps %ymm4,%ymm2,%ymm13\n"
"vaddps %ymm4,%ymm1,%ymm4\n"
"vfmadd231ps %ymm5,%ymm3,%ymm13\n"
"vaddps %ymm5,%ymm0,%ymm5\n"
"vfmadd231ps %ymm5,%ymm4,%ymm8\n"
"vmovups 864+256*\\i(%rsi),%ymm4\n"
"vmovups 9056+256*\\i(%rsi),%ymm5\n"
"vfmadd231ps %ymm4,%ymm2,%ymm14\n"
"vaddps %ymm4,%ymm1,%ymm4\n"
"vfmadd231ps %ymm5,%ymm3,%ymm14\n"
"vaddps %ymm5,%ymm0,%ymm5\n"
"vfmadd231ps %ymm5,%ymm4,%ymm9\n"
"vmovups 896+256*\\i(%rsi),%ymm4\n"
"vmovups 9088+256*\\i(%rsi),%ymm5\n"
"vfmadd231ps %ymm4,%ymm2,%ymm15\n"
"vaddps %ymm4,%ymm1,%ymm4\n"
"vfmadd231ps %ymm5,%ymm3,%ymm15\n"
"vaddps %ymm5,%ymm0,%ymm5\n"
"vfmadd231ps %ymm5,%ymm4,%ymm10\n"
".endr\n"
"vmovups %ymm6,0(%rdx)\n"
"vmovups %ymm7,32(%rdx)\n"
"vmovups %ymm8,64(%rdx)\n"
"vmovups %ymm9,96(%rdx)\n"
"vmovups %ymm10,128(%rdx)\n"
"vmovups %ymm11,256(%rdx)\n"
"vmovups %ymm12,288(%rdx)\n"
"vmovups %ymm13,320(%rdx)\n"
"vmovups %ymm14,352(%rdx)\n"
"vmovups %ymm15,384(%rdx)\n"
"add $512,%rdi\n"
"add $512,%rdx\n"
"add $8,%rcx\n"
"dec %r9d\n"
"jnz 1b\n"
"sub $16384,%rdi\n"
"sub $16384,%rdx\n"
"sub $256,%rcx\n"
"mov $21,%r9d\n"
".p2align 6\n"
"2:\n"
"vbroadcastss 768(%rcx),%ymm0\n"
"vmovaps 288(%r8),%ymm7\n"
"vsubps %ymm0,%ymm7,%ymm7\n"
"vmovaps 384(%r8),%ymm8\n"
"vsubps %ymm0,%ymm8,%ymm8\n"
"vmovaps 480(%r8),%ymm9\n"
"vsubps %ymm0,%ymm9,%ymm9\n"
"vbroadcastss 1028(%rcx),%ymm1\n"
"vmovaps 320(%r8),%ymm10\n"
"vsubps %ymm1,%ymm10,%ymm10\n"
"vmovaps 416(%r8),%ymm11\n"
"vsubps %ymm1,%ymm11,%ymm11\n"
"vmovaps 512(%r8),%ymm12\n"
"vsubps %ymm1,%ymm12,%ymm12\n"
"vbroadcastss 1288(%rcx),%ymm2\n"
"vmovaps 352(%r8),%ymm13\n"
"vsubps %ymm2,%ymm13,%ymm13\n"
"vmovaps 448(%r8),%ymm14\n"
"vsubps %ymm2,%ymm14,%ymm14\n"
"vmovaps 544(%r8),%ymm15\n"
"vsubps %ymm2,%ymm15,%ymm15\n"
".irp i,0,4,8,12,16,20,24,28\n"
"vbroadcastss 256+4*\\i(%rdi),%ymm0\n"
"vmovups 160+256*\\i(%rsi),%ymm3\n"
"vbroadcastss 384+4*\\i(%rdi),%ymm2\n"
"vaddps 8352+256*\\i(%rsi),%ymm0,%ymm1\n"
"vmovups 8384+256*\\i(%rsi),%ymm5\n"
"vaddps %ymm3,%ymm2,%ymm4\n"
"vfmadd231ps %ymm1,%ymm4,%ymm10\n"
"vmovups 192+256*\\i(%rsi),%ymm1\n"
"vaddps %ymm5,%ymm0,%ymm4\n"
"vaddps %ymm1,%ymm2,%ymm6\n"
"vfmadd231ps %ymm4,%ymm6,%ymm11\n"
"vmovups 8416+256*\\i(%rsi),%ymm4\n"
"vmovups 224+256*\\i(%rsi),%ymm6\n"
"vaddps %ymm4,%ymm0,%ymm0\n"
"vaddps %ymm6,%ymm2,%ymm2\n"
"vfmadd231ps %ymm0,%ymm2,%ymm12\n"
"vbroadcastss 0+4*\\i(%rdi),%ymm2\n"
"vbroadcastss 128+4*\\i(%rdi),%ymm0\n"
"vfmadd231ps %ymm3,%ymm2,%ymm7\n"
"vfmadd231ps %ymm1,%ymm2,%ymm8\n"
"vfmadd231ps %ymm6,%ymm2,%ymm9\n"
"vbroadcastss 640+4*\\i(%rdi),%ymm2\n"
"vaddps %ymm2,%ymm3,%ymm3\n"
"vaddps %ymm2,%ymm1,%ymm1\n"
"vaddps %ymm2,%ymm6,%ymm6\n"
"vbroadcastss 512+4*\\i(%rdi),%ymm2\n"
"vfmadd231ps %ymm5,%ymm0,%ymm8\n"
"vfmadd231ps %ymm4,%ymm0,%ymm9\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vaddps %ymm2,%ymm4,%ymm4\n"
"vfmadd231ps %ymm5,%ymm1,%ymm14\n"
"vfmadd231ps %ymm4,%ymm6,%ymm15\n"
"vmovups 8352+256*\\i(%rsi),%ymm1\n"
"vaddps %ymm1,%ymm2,%ymm2\n"
"vfmadd231ps %ymm1,%ymm0,%ymm7\n"
"vfmadd231ps %ymm2,%ymm3,%ymm13\n"
"vbroadcastss 516+4*\\i(%rdi),%ymm0\n"
"vmovups 416+256*\\i(%rsi),%ymm3\n"
"vbroadcastss 644+4*\\i(%rdi),%ymm2\n"
"vaddps 8608+256*\\i(%rsi),%ymm0,%ymm1\n"
"vmovups 8640+256*\\i(%rsi),%ymm5\n"
"vaddps %ymm3,%ymm2,%ymm4\n"
"vfmadd231ps %ymm1,%ymm4,%ymm13\n"
"vmovups 448+256*\\i(%rsi),%ymm1\n"
"vaddps %ymm5,%ymm0,%ymm4\n"
"vaddps %ymm1,%ymm2,%ymm6\n"
"vfmadd231ps %ymm4,%ymm6,%ymm14\n"
"vmovups 8672+256*\\i(%rsi),%ymm4\n"
"vmovups 480+256*\\i(%rsi),%ymm6\n"
"vaddps %ymm4,%ymm0,%ymm0\n"
"vaddps %ymm6,%ymm2,%ymm2\n"
"vfmadd231ps %ymm0,%ymm2,%ymm15\n"
"vbroadcastss 260+4*\\i(%rdi),%ymm2\n"
"vbroadcastss 388+4*\\i(%rdi),%ymm0\n"
"vfmadd231ps %ymm3,%ymm2,%ymm10\n"
"vfmadd231ps %ymm1,%ymm2,%ymm11\n"
"vfmadd231ps %ymm6,%ymm2,%ymm12\n"
"vbroadcastss 132+4*\\i(%rdi),%ymm2\n"
"vaddps %ymm2,%ymm3,%ymm3\n"
"vaddps %ymm2,%ymm1,%ymm1\n"
"vaddps %ymm2,%ymm6,%ymm6\n"
"vbroadcastss 4+4*\\i(%rdi),%ymm2\n"
"vfmadd231ps %ymm5,%ymm0,%ymm11\n"
"vfmadd231ps %ymm4,%ymm0,%ymm12\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vaddps %ymm2,%ymm4,%ymm4\n"
"vfmadd231ps %ymm5,%ymm1,%ymm8\n"
"vfmadd231ps %ymm4,%ymm6,%ymm9\n"
"vmovups 8608+256*\\i(%rsi),%ymm1\n"
"vaddps %ymm1,%ymm2,%ymm2\n"
"vfmadd231ps %ymm1,%ymm0,%ymm10\n"
"vfmadd231ps %ymm2,%ymm3,%ymm7\n"
"vbroadcastss 8+4*\\i(%rdi),%ymm0\n"
"vmovups 672+256*\\i(%rsi),%ymm3\n"
"vbroadcastss 136+4*\\i(%rdi),%ymm2\n"
"vaddps 8864+256*\\i(%rsi),%ymm0,%ymm1\n"
"vmovups 8896+256*\\i(%rsi),%ymm5\n"
"vaddps %ymm3,%ymm2,%ymm4\n"
"vfmadd231ps %ymm1,%ymm4,%ymm7\n"
"vmovups 704+256*\\i(%rsi),%ymm1\n"
"vaddps %ymm5,%ymm0,%ymm4\n"
"vaddps %ymm1,%ymm2,%ymm6\n"
"vfmadd231ps %ymm4,%ymm6,%ymm8\n"
"vmovups 8928+256*\\i(%rsi),%ymm4\n"
"vmovups 736+256*\\i(%rsi),%ymm6\n"
"vaddps %ymm4,%ymm0,%ymm0\n"
"vaddps %ymm6,%ymm2,%ymm2\n"
"vfmadd231ps %ymm0,%ymm2,%ymm9\n"
"vbroadcastss 520+4*\\i(%rdi),%ymm2\n"
"vbroadcastss 648+4*\\i(%rdi),%ymm0\n"
"vfmadd231ps %ymm3,%ymm2,%ymm13\n"
"vfmadd231ps %ymm1,%ymm2,%ymm14\n"
"vfmadd231ps %ymm6,%ymm2,%ymm15\n"
"vbroadcastss 392+4*\\i(%rdi),%ymm2\n"
"vaddps %ymm2,%ymm3,%ymm3\n"
"vaddps %ymm2,%ymm1,%ymm1\n"
"vaddps %ymm2,%ymm6,%ymm6\n"
"vbroadcastss 264+4*\\i(%rdi),%ymm2\n"
"vfmadd231ps %ymm5,%ymm0,%ymm14\n"
"vfmadd231ps %ymm4,%ymm0,%ymm15\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vaddps %ymm2,%ymm4,%ymm4\n"
"vfmadd231ps %ymm5,%ymm1,%ymm11\n"
"vfmadd231ps %ymm4,%ymm6,%ymm12\n"
"vmovups 8864+256*\\i(%rsi),%ymm1\n"
"vaddps %ymm1,%ymm2,%ymm2\n"
"vfmadd231ps %ymm1,%ymm0,%ymm13\n"
"vfmadd231ps %ymm2,%ymm3,%ymm10\n"
"vbroadcastss 268+4*\\i(%rdi),%ymm0\n"
"vmovups 928+256*\\i(%rsi),%ymm3\n"
"vbroadcastss 396+4*\\i(%rdi),%ymm2\n"
"vaddps 9120+256*\\i(%rsi),%ymm0,%ymm1\n"
"vmovups 9152+256*\\i(%rsi),%ymm5\n"
"vaddps %ymm3,%ymm2,%ymm4\n"
"vfmadd231ps %ymm1,%ymm4,%ymm10\n"
"vmovups 960+256*\\i(%rsi),%ymm1\n"
"vaddps %ymm5,%ymm0,%ymm4\n"
"vaddps %ymm1,%ymm2,%ymm6\n"
"vfmadd231ps %ymm4,%ymm6,%ymm11\n"
"vmovups 9184+256*\\i(%rsi),%ymm4\n"
"vmovups 992+256*\\i(%rsi),%ymm6\n"
"vaddps %ymm4,%ymm0,%ymm0\n"
"vaddps %ymm6,%ymm2,%ymm2\n"
"vfmadd231ps %ymm0,%ymm2,%ymm12\n"
"vbroadcastss 12+4*\\i(%rdi),%ymm2\n"
"vbroadcastss 140+4*\\i(%rdi),%ymm0\n"
"vfmadd231ps %ymm3,%ymm2,%ymm7\n"
"vfmadd231ps %ymm1,%ymm2,%ymm8\n"
"vfmadd231ps %ymm6,%ymm2,%ymm9\n"
"vbroadcastss 652+4*\\i(%rdi),%ymm2\n"
"vaddps %ymm2,%ymm3,%ymm3\n"
"vaddps %ymm2,%ymm1,%ymm1\n"
"vaddps %ymm2,%ymm6,%ymm6\n"
"vbroadcastss 524+4*\\i(%rdi),%ymm2\n"
"vfmadd231ps %ymm5,%ymm0,%ymm8\n"
"vfmadd231ps %ymm4,%ymm0,%ymm9\n"
"vaddps %ymm2,%ymm5,%ymm5\n"
"vaddps %ymm2,%ymm4,%ymm4\n"
"vfmadd231ps %ymm5,%ymm1,%ymm14\n"
"vfmadd231ps %ymm4,%ymm6,%ymm15\n"
"vmovups 9120+256*\\i(%rsi),%ymm1\n"
"vaddps %ymm1,%ymm2,%ymm2\n"
"vfmadd231ps %ymm1,%ymm0,%ymm7\n"
"vfmadd231ps %ymm2,%ymm3,%ymm13\n"
".endr\n"
"vmovups %ymm7,160(%rdx)\n"
"vmovups %ymm8,192(%rdx)\n"
"vmovups %ymm9,224(%rdx)\n"
"vmovups %ymm10,416(%rdx)\n"
"vmovups %ymm11,448(%rdx)\n"
"vmovups %ymm12,480(%rdx)\n"
"vmovups %ymm13,672(%rdx)\n"
"vmovups %ymm14,704(%rdx)\n"
"vmovups %ymm15,736(%rdx)\n"
"add $768,%rdi\n"
"add $768,%rdx\n"
"add $12,%rcx\n"
"dec %r9d\n"
"jnz 2b\n"
"vxorps %xmm0,%xmm0,%xmm0\n"
"vxorps %xmm1,%xmm1,%xmm1\n"
"vxorps %xmm2,%xmm2,%xmm2\n"
"vxorps %xmm3,%xmm3,%xmm3\n"
"vxorps %xmm4,%xmm4,%xmm4\n"
"vxorps %xmm5,%xmm5,%xmm5\n"
"vxorps %xmm6,%xmm6,%xmm6\n"
"vxorps %xmm7,%xmm7,%xmm7\n"
"vxorps %xmm8,%xmm8,%xmm8\n"
"vxorps %xmm9,%xmm9,%xmm9\n"
"vxorps %xmm10,%xmm10,%xmm10\n"
"vxorps %xmm11,%xmm11,%xmm11\n"
".irp i,0,4,8,12,16,20,24,28,32,36,40,44,48,52,56,60\n"
"vbroadcastss 0+4*\\i(%rdi),%ymm12\n"
"vfmadd231ps 160+256*\\i(%rsi),%ymm12,%ymm0\n"
"vfmadd231ps 192+256*\\i(%rsi),%ymm12,%ymm1\n"
"vfmadd231ps 224+256*\\i(%rsi),%ymm12,%ymm2\n"
"vbroadcastss 4+4*\\i(%rdi),%ymm13\n"
"vfmadd231ps 416+256*\\i(%rsi),%ymm13,%ymm3\n"
"vfmadd231ps 448+256*\\i(%rsi),%ymm13,%ymm4\n"
"vfmadd231ps 480+256*\\i(%rsi),%ymm13,%ymm5\n"
"vbroadcastss 8+4*\\i(%rdi),%ymm14\n"
"vfmadd231ps 672+256*\\i(%rsi),%ymm14,%ymm6\n"
"vfmadd231ps 704+256*\\i(%rsi),%ymm14,%ymm7\n"
"vfmadd231ps 736+256*\\i(%rsi),%ymm14,%ymm8\n"
"vbroadcastss 12+4*\\i(%rdi),%ymm15\n"
"vfmadd231ps 928+256*\\i(%rsi),%ymm15,%ymm9\n"
"vfmadd231ps 960+256*\\i(%rsi),%ymm15,%ymm10\n"
"vfmadd231ps 992+256*\\i(%rsi),%ymm15,%ymm11\n"
".endr\n"
"vaddps %ymm3,%ymm0,%ymm0\n"
"vaddps %ymm9,%ymm6,%ymm6\n"
"vaddps %ymm6,%ymm0,%ymm0\n"
"vmovups %ymm0,160(%rdx)\n"
"vaddps %ymm4,%ymm1,%ymm1\n"
"vaddps %ymm10,%ymm7,%ymm7\n"
"vaddps %ymm7,%ymm1,%ymm1\n"
"vmovups %ymm1,192(%rdx)\n"
"vaddps %ymm5,%ymm2,%ymm2\n"
"vaddps %ymm11,%ymm8,%ymm8\n"
"vaddps %ymm8,%ymm2,%ymm2\n"
"vmovups %ymm2,224(%rdx)\n"
"vzeroupper\n"
"ret\n"
".size td_tile40,.-td_tile40\n"
);
extern __m256i td_meter40(const float*,const float*,float*,float*);
extern void td_tile40(const float*,const float*,float*,const float*,const float*);
HOT void reduce_panel(const float *a,const float *b,float *c){
 if(_mm_getcsr()&0x6000u){wide64(a,b,c,64,64,64);return;}
 float x[384] ALIGN,y[144] ALIGN;
 __m256i m=td_meter40(a,b,x,y);
 if(above64(m,0x41ffc000)){
  if(above64(m,0x42800000))wide64(a,b,c,64,64,64);
  else direct(a,b,c);
  return;
 }
 td_tile40(a,b,c,x,y);
}
#endif
void challenge_gemm(const float*A,const float*B,float*C,int M,int N,int K){
#if defined(__x86_64__) && defined(__ELF__) && defined(__AVX2__) && defined(__FMA__)
 if(M==64 && N==64 && K==64){reduce_panel(A,B,C);return;}
#endif
 wide64(A,B,C,M,N,K);
}
