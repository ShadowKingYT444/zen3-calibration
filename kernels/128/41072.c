/* Terry-Ding, MIT. N128. Two independently corrected 46-product
 * sections. Fourteen ordinary depth pairs per section use alternating
 * B lanes and one A swap. Seven groups of bounds are reduced during
 * the A pass and B packing, with all raw coordinates covered. The
 * smaller first twelve updates get a separate error bound. All input
 * reads are unaligned-safe. Large or directed inputs go to binary64.
 * Widening and split-panel experience from our #40891 and #34788.
 * Panel architecture informed by Lexovian #35582 and apullin #13816.
 * The following upstream notices describe their original entries.
 */
/* WERR Zen 3 Milan N=128 v17b: 6-row-ahead A-reduction prefetch (as in SedgeRail27 #33520, MIT) + zero-AVX 6-point opposite-ends/4Q/row-spike integer guard + zero-.bss heap Higham fallback on Lexovian #29562 (v16c) / kamenlevi #29495 / tcb_dna #26741 (MIT); full credits follow. */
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

static inline unsigned bits128(const float *p){
 unsigned x;
 __builtin_memcpy(&x,p,4);return x;
}
static inline double widen128(const float *p){
 unsigned t=bits128(p),m=t&0x7fffffff;
 if(m>=0x800000)return (double)*p;
 return ((t>>31)?-(double)m:(double)m)*0x1p-149;
}
static __attribute__((noinline,cold,optimize("no-associative-math"))) void wide128(
 const float *A,const float *B,float *C,int M,int N,int K){
 for(int i=0;i<M;i++)for(int j=0;j<N;j++){
  double q=0;
  for(int k=0;k<K;k++)q+=widen128(A+(size_t)i*K+k)*widen128(B+(size_t)k*N+j);
  C[(size_t)i*N+j]=(float)q;
 }
}
#if defined(__x86_64__) && defined(__AVX2__) && defined(__ELF__) && defined(__FMA__)

__asm__(
".text\n"
".p2align 6\n"
".globl td_a128\n"
".hidden td_a128\n"
".type td_a128,@function\n"
"td_a128:\n"
"vpxor %xmm15,%xmm15,%xmm15\n"
"vpxor %xmm11,%xmm11,%xmm11\n"
"vpxor %xmm12,%xmm12,%xmm12\n"
"vpcmpeqd %xmm14,%xmm14,%xmm14\n"
"vpsrld $1,%xmm14,%xmm14\n"
"mov $128,%eax\n"
".p2align 5\n"
"1:\n"
"vmovups 0(%rdi),%ymm0\n"
"vmovups 64(%rdi),%ymm2\n"
"vmovups 32(%rdi),%ymm1\n"
"vmovups 96(%rdi),%ymm3\n"
"vmulps %ymm0,%ymm2,%ymm4\n"
"vmulps %ymm0,%ymm0,%ymm5\n"
"vmulps %ymm1,%ymm3,%ymm6\n"
"vmulps %ymm1,%ymm1,%ymm7\n"
"vfmadd231ps %ymm2,%ymm2,%ymm5\n"
"vfmadd231ps %ymm3,%ymm3,%ymm7\n"
"vmovups 128(%rdi),%ymm0\n"
"vmovups 160(%rdi),%ymm1\n"
"vmovups 192(%rdi),%ymm2\n"
"vmovups 224(%rdi),%ymm3\n"
"vblendps $15,%ymm15,%ymm4,%ymm8\n"
"vaddps %ymm6,%ymm4,%ymm4\n"
"vaddps %ymm6,%ymm8,%ymm6\n"
"vblendps $240,%ymm15,%ymm5,%ymm8\n"
"vaddps %ymm7,%ymm5,%ymm5\n"
"vpermilps $78,%ymm3,%ymm9\n"
"vmulps %ymm3,%ymm9,%ymm9\n"
"vmulps %ymm0,%ymm0,%ymm7\n"
"vmulps %ymm1,%ymm1,%ymm10\n"
"vmulps %ymm3,%ymm3,%ymm3\n"
"vfmadd231ps %ymm2,%ymm2,%ymm10\n"
"vaddps %ymm7,%ymm8,%ymm8\n"
"vaddps %ymm7,%ymm5,%ymm7\n"
"vblendps $15,%ymm15,%ymm3,%ymm0\n"
"vaddps %ymm3,%ymm10,%ymm10\n"
"vaddps %ymm10,%ymm7,%ymm7\n"
"vaddps %ymm0,%ymm5,%ymm13\n"
"vunpcklps %ymm6,%ymm4,%ymm0\n"
"vunpckhps %ymm6,%ymm4,%ymm1\n"
"vunpcklps %ymm8,%ymm7,%ymm2\n"
"vunpckhps %ymm8,%ymm7,%ymm3\n"
"vaddps %ymm1,%ymm0,%ymm0\n"
"vaddps %ymm3,%ymm2,%ymm2\n"
"vshufps $68,%ymm2,%ymm0,%ymm1\n"
"vshufps $238,%ymm2,%ymm0,%ymm3\n"
"vaddps %ymm1,%ymm3,%ymm3\n"
"vextractf128 $1,%ymm9,%xmm0\n"
"vpermilps $177,%xmm0,%xmm1\n"
"vaddps %xmm1,%xmm0,%xmm0\n"
"vblendps $12,%xmm15,%xmm0,%xmm0\n"
"vextractf128 $1,%ymm3,%xmm2\n"
"vaddps %xmm2,%xmm3,%xmm3\n"
"vaddps %xmm0,%xmm3,%xmm3\n"
"vmovss %xmm3,0(%rsi)\n"
"vandps %xmm14,%xmm3,%xmm0\n"
"vpermilps $85,%xmm0,%xmm0\n"
"vblendps $7,%xmm15,%xmm0,%xmm0\n"
"vaddps %xmm0,%xmm0,%xmm0\n"
"vaddps %xmm0,%xmm3,%xmm3\n"
"vpmaxud %xmm3,%xmm12,%xmm12\n"
"vmovups 256(%rdi),%ymm0\n"
"vmovups 320(%rdi),%ymm2\n"
"vmovups 288(%rdi),%ymm1\n"
"vmovups 352(%rdi),%ymm3\n"
"vmulps %ymm0,%ymm2,%ymm4\n"
"vmulps %ymm0,%ymm0,%ymm5\n"
"vmulps %ymm1,%ymm3,%ymm6\n"
"vmulps %ymm1,%ymm1,%ymm7\n"
"vfmadd231ps %ymm2,%ymm2,%ymm5\n"
"vfmadd231ps %ymm3,%ymm3,%ymm7\n"
"vmovups 384(%rdi),%ymm0\n"
"vmovups 416(%rdi),%ymm1\n"
"vmovups 448(%rdi),%ymm2\n"
"vmovups 480(%rdi),%ymm3\n"
"vblendps $15,%ymm15,%ymm4,%ymm8\n"
"vaddps %ymm6,%ymm4,%ymm4\n"
"vaddps %ymm6,%ymm8,%ymm6\n"
"vblendps $240,%ymm15,%ymm5,%ymm8\n"
"vaddps %ymm7,%ymm5,%ymm5\n"
"vpermilps $78,%ymm3,%ymm9\n"
"vmulps %ymm3,%ymm9,%ymm9\n"
"vmulps %ymm0,%ymm0,%ymm7\n"
"vmulps %ymm1,%ymm1,%ymm10\n"
"vmulps %ymm3,%ymm3,%ymm3\n"
"vfmadd231ps %ymm2,%ymm2,%ymm10\n"
"vaddps %ymm7,%ymm8,%ymm8\n"
"vaddps %ymm7,%ymm5,%ymm7\n"
"vblendps $15,%ymm15,%ymm3,%ymm0\n"
"vaddps %ymm3,%ymm10,%ymm10\n"
"vaddps %ymm10,%ymm7,%ymm7\n"
"vaddps %ymm0,%ymm5,%ymm5\n"
"vaddps %ymm5,%ymm13,%ymm13\n"
"vunpcklps %ymm6,%ymm4,%ymm0\n"
"vunpckhps %ymm6,%ymm4,%ymm1\n"
"vunpcklps %ymm8,%ymm7,%ymm2\n"
"vunpckhps %ymm8,%ymm7,%ymm3\n"
"vaddps %ymm1,%ymm0,%ymm0\n"
"vaddps %ymm3,%ymm2,%ymm2\n"
"vshufps $68,%ymm2,%ymm0,%ymm1\n"
"vshufps $238,%ymm2,%ymm0,%ymm3\n"
"vaddps %ymm1,%ymm3,%ymm3\n"
"vextractf128 $1,%ymm9,%xmm0\n"
"vpermilps $177,%xmm0,%xmm1\n"
"vaddps %xmm1,%xmm0,%xmm0\n"
"vblendps $12,%xmm15,%xmm0,%xmm0\n"
"vextractf128 $1,%ymm3,%xmm2\n"
"vaddps %xmm2,%xmm3,%xmm3\n"
"vaddps %xmm0,%xmm3,%xmm3\n"
"vmovss %xmm3,4(%rsi)\n"
"vandps %xmm14,%xmm3,%xmm0\n"
"vpermilps $85,%xmm0,%xmm0\n"
"vblendps $7,%xmm15,%xmm0,%xmm0\n"
"vaddps %xmm0,%xmm0,%xmm0\n"
"vaddps %xmm0,%xmm3,%xmm3\n"
"vpmaxud %xmm3,%xmm12,%xmm12\n"
"vextractf128 $1,%ymm13,%xmm0\n"
"vaddps %xmm0,%xmm13,%xmm0\n"
"vpermilps $78,%xmm0,%xmm1\n"
"vaddps %xmm0,%xmm1,%xmm0\n"
"vpermilps $177,%xmm0,%xmm1\n"
"vaddps %xmm0,%xmm1,%xmm0\n"
"vpmaxud %xmm0,%xmm11,%xmm11\n"
"add $512,%rdi\n"
"add $8,%rsi\n"
"dec %eax\n"
"jnz 1b\n"
"vblendps $3,%xmm11,%xmm12,%xmm12\n"
"vmovups %xmm12,(%rdx)\n"
"vzeroupper\n"
"ret\n"
".size td_a128,.-td_a128\n"
".text\n"
".p2align 6\n"
".globl td_b128\n"
".hidden td_b128\n"
".type td_b128,@function\n"
"td_b128:\n"
"vpxor %xmm12,%xmm12,%xmm12\n"
"vpxor %xmm13,%xmm13,%xmm13\n"
"vpxor %xmm15,%xmm15,%xmm15\n"
"mov $4,%eax\n"
".p2align 5\n"
"1:\n"
"vpxor %xmm14,%xmm14,%xmm14\n"
".irp h,0,1\n"
"vmovups 0+32768*\\h(%rdi),%ymm0\n"
"vmovups 8192+32768*\\h(%rdi),%ymm1\n"
"vmovaps %ymm0,256+8192*\\h(%rsi)\n"
"vmovaps %ymm1,384+8192*\\h(%rsi)\n"
"vmulps %ymm0,%ymm1,%ymm4\n"
"vmulps %ymm0,%ymm0,%ymm2\n"
"vmulps %ymm1,%ymm1,%ymm3\n"
"vmovups 512+32768*\\h(%rdi),%ymm0\n"
"vmovups 8704+32768*\\h(%rdi),%ymm1\n"
"vmovaps %ymm0,768+8192*\\h(%rsi)\n"
"vmovaps %ymm1,896+8192*\\h(%rsi)\n"
"vfmadd231ps %ymm0,%ymm1,%ymm4\n"
"vmulps %ymm0,%ymm0,%ymm9\n"
"vmulps %ymm1,%ymm1,%ymm10\n"
"vmovups 1024+32768*\\h(%rdi),%ymm0\n"
"vmovups 9216+32768*\\h(%rdi),%ymm1\n"
"vmovaps %ymm0,1280+8192*\\h(%rsi)\n"
"vmovaps %ymm1,1408+8192*\\h(%rsi)\n"
"vmulps %ymm0,%ymm1,%ymm8\n"
"vfmadd231ps %ymm0,%ymm0,%ymm2\n"
"vfmadd231ps %ymm1,%ymm1,%ymm3\n"
"vmovups 1536+32768*\\h(%rdi),%ymm0\n"
"vmovups 9728+32768*\\h(%rdi),%ymm1\n"
"vmovaps %ymm0,1792+8192*\\h(%rsi)\n"
"vmovaps %ymm1,1920+8192*\\h(%rsi)\n"
"vfmadd231ps %ymm0,%ymm1,%ymm8\n"
"vfmadd231ps %ymm0,%ymm0,%ymm9\n"
"vfmadd231ps %ymm1,%ymm1,%ymm10\n"
"vaddps %ymm8,%ymm4,%ymm4\n"
"vaddps %ymm2,%ymm3,%ymm11\n"
"vaddps %ymm9,%ymm11,%ymm11\n"
"vaddps %ymm10,%ymm11,%ymm11\n"
"vmovups 2048+32768*\\h(%rdi),%ymm0\n"
"vmovups 10240+32768*\\h(%rdi),%ymm1\n"
"vmovaps %ymm0,2304+8192*\\h(%rsi)\n"
"vmovaps %ymm1,2432+8192*\\h(%rsi)\n"
"vmulps %ymm0,%ymm1,%ymm5\n"
"vfmadd231ps %ymm0,%ymm0,%ymm2\n"
"vfmadd231ps %ymm1,%ymm1,%ymm3\n"
"vmovups 2560+32768*\\h(%rdi),%ymm0\n"
"vmovups 10752+32768*\\h(%rdi),%ymm1\n"
"vmovaps %ymm0,2560+8192*\\h(%rsi)\n"
"vmovaps %ymm1,2688+8192*\\h(%rsi)\n"
"vfmadd231ps %ymm0,%ymm1,%ymm5\n"
"vfmadd231ps %ymm0,%ymm0,%ymm9\n"
"vfmadd231ps %ymm1,%ymm1,%ymm10\n"
"vmovups 3072+32768*\\h(%rdi),%ymm0\n"
"vmovups 11264+32768*\\h(%rdi),%ymm1\n"
"vmovaps %ymm0,3072+8192*\\h(%rsi)\n"
"vmovaps %ymm1,3200+8192*\\h(%rsi)\n"
"vmulps %ymm0,%ymm1,%ymm8\n"
"vfmadd231ps %ymm0,%ymm0,%ymm2\n"
"vfmadd231ps %ymm1,%ymm1,%ymm3\n"
"vmovups 3584+32768*\\h(%rdi),%ymm0\n"
"vmovups 11776+32768*\\h(%rdi),%ymm1\n"
"vmovaps %ymm0,3584+8192*\\h(%rsi)\n"
"vmovaps %ymm1,3712+8192*\\h(%rsi)\n"
"vfmadd231ps %ymm0,%ymm1,%ymm8\n"
"vfmadd231ps %ymm0,%ymm0,%ymm9\n"
"vfmadd231ps %ymm1,%ymm1,%ymm10\n"
"vaddps %ymm8,%ymm5,%ymm5\n"
"vmovups 4096+32768*\\h(%rdi),%ymm0\n"
"vmovups 12288+32768*\\h(%rdi),%ymm1\n"
"vmovaps %ymm0,3840+8192*\\h(%rsi)\n"
"vmovaps %ymm1,3968+8192*\\h(%rsi)\n"
"vmulps %ymm0,%ymm1,%ymm6\n"
"vfmadd231ps %ymm0,%ymm0,%ymm2\n"
"vfmadd231ps %ymm1,%ymm1,%ymm3\n"
"vmovups 4608+32768*\\h(%rdi),%ymm0\n"
"vmovups 12800+32768*\\h(%rdi),%ymm1\n"
"vmovaps %ymm0,4352+8192*\\h(%rsi)\n"
"vmovaps %ymm1,4480+8192*\\h(%rsi)\n"
"vfmadd231ps %ymm0,%ymm1,%ymm6\n"
"vfmadd231ps %ymm0,%ymm0,%ymm9\n"
"vfmadd231ps %ymm1,%ymm1,%ymm10\n"
"vmovups 5120+32768*\\h(%rdi),%ymm0\n"
"vmovups 13312+32768*\\h(%rdi),%ymm1\n"
"vmovaps %ymm0,4864+8192*\\h(%rsi)\n"
"vmovaps %ymm1,4992+8192*\\h(%rsi)\n"
"vmulps %ymm0,%ymm1,%ymm8\n"
"vfmadd231ps %ymm0,%ymm0,%ymm2\n"
"vfmadd231ps %ymm1,%ymm1,%ymm3\n"
"vmovups 5632+32768*\\h(%rdi),%ymm0\n"
"vmovups 13824+32768*\\h(%rdi),%ymm1\n"
"vmovaps %ymm0,5120+8192*\\h(%rsi)\n"
"vmovaps %ymm1,5248+8192*\\h(%rsi)\n"
"vfmadd231ps %ymm0,%ymm1,%ymm8\n"
"vfmadd231ps %ymm0,%ymm0,%ymm9\n"
"vfmadd231ps %ymm1,%ymm1,%ymm10\n"
"vaddps %ymm8,%ymm6,%ymm6\n"
"vmovups 6144+32768*\\h(%rdi),%ymm0\n"
"vmovups 14336+32768*\\h(%rdi),%ymm1\n"
"vmovaps %ymm0,5632+8192*\\h(%rsi)\n"
"vmovaps %ymm1,5760+8192*\\h(%rsi)\n"
"vmulps %ymm0,%ymm1,%ymm7\n"
"vfmadd231ps %ymm0,%ymm0,%ymm2\n"
"vfmadd231ps %ymm1,%ymm1,%ymm3\n"
"vmovups 6656+32768*\\h(%rdi),%ymm0\n"
"vmovups 14848+32768*\\h(%rdi),%ymm1\n"
"vmovaps %ymm0,6144+8192*\\h(%rsi)\n"
"vmovaps %ymm1,6272+8192*\\h(%rsi)\n"
"vfmadd231ps %ymm0,%ymm1,%ymm7\n"
"vfmadd231ps %ymm0,%ymm0,%ymm9\n"
"vfmadd231ps %ymm1,%ymm1,%ymm10\n"
"vmovups 7168+32768*\\h(%rdi),%ymm0\n"
"vmovups 15360+32768*\\h(%rdi),%ymm1\n"
"vmovaps %ymm0,6400+8192*\\h(%rsi)\n"
"vmovaps %ymm1,6528+8192*\\h(%rsi)\n"
"vmulps %ymm0,%ymm1,%ymm8\n"
"vfmadd231ps %ymm0,%ymm0,%ymm2\n"
"vfmadd231ps %ymm1,%ymm1,%ymm3\n"
"vmovups 7680+32768*\\h(%rdi),%ymm0\n"
"vmovups 15872+32768*\\h(%rdi),%ymm1\n"
"vmovaps %ymm0,6912+8192*\\h(%rsi)\n"
"vmovaps %ymm1,7040+8192*\\h(%rsi)\n"
"vfmadd231ps %ymm0,%ymm1,%ymm8\n"
"vfmadd231ps %ymm0,%ymm0,%ymm9\n"
"vfmadd231ps %ymm1,%ymm1,%ymm10\n"
"vaddps %ymm8,%ymm7,%ymm7\n"
"vaddps %ymm7,%ymm6,%ymm6\n"
"vaddps %ymm5,%ymm4,%ymm4\n"
"vaddps %ymm5,%ymm6,%ymm5\n"
"vaddps %ymm6,%ymm4,%ymm4\n"
"vmovups 30720+32768*\\h(%rdi),%ymm0\n"
"vmovups 31744+32768*\\h(%rdi),%ymm1\n"
"vmovaps %ymm0,7424+8192*\\h(%rsi)\n"
"vmovaps %ymm1,7552+8192*\\h(%rsi)\n"
"vmulps %ymm0,%ymm1,%ymm8\n"
"vfmadd231ps %ymm0,%ymm0,%ymm2\n"
"vfmadd231ps %ymm1,%ymm1,%ymm3\n"
"vmovups 31232+32768*\\h(%rdi),%ymm0\n"
"vmovups 32256+32768*\\h(%rdi),%ymm1\n"
"vmovaps %ymm0,7936+8192*\\h(%rsi)\n"
"vmovaps %ymm1,8064+8192*\\h(%rsi)\n"
"vfmadd231ps %ymm0,%ymm1,%ymm8\n"
"vfmadd231ps %ymm0,%ymm0,%ymm9\n"
"vfmadd231ps %ymm1,%ymm1,%ymm10\n"
"vaddps %ymm8,%ymm4,%ymm4\n"
"vaddps %ymm8,%ymm5,%ymm5\n"
"vxorps %ymm6,%ymm6,%ymm6\n"
"vsubps %ymm4,%ymm6,%ymm4\n"
"vmovaps %ymm4,128*\\h(%rdx)\n"
"vpcmpeqd %ymm6,%ymm6,%ymm6\n"
"vpsrld $1,%ymm6,%ymm6\n"
"vandps %ymm5,%ymm6,%ymm5\n"
"vaddps %ymm5,%ymm5,%ymm5\n"
"vaddps %ymm2,%ymm3,%ymm2\n"
"vaddps %ymm9,%ymm10,%ymm9\n"
"vaddps %ymm2,%ymm9,%ymm4\n"
"vaddps %ymm4,%ymm14,%ymm14\n"
"vmovups 16384+32768*\\h(%rdi),%ymm0\n"
"vmovups 16896+32768*\\h(%rdi),%ymm1\n"
"vblendps $170,%ymm1,%ymm0,%ymm6\n"
"vblendps $85,%ymm1,%ymm0,%ymm7\n"
"vmovaps %ymm6,0+8192*\\h(%rsi)\n"
"vmovaps %ymm7,128+8192*\\h(%rsi)\n"
"vmulps %ymm0,%ymm0,%ymm2\n"
"vmulps %ymm1,%ymm1,%ymm3\n"
"vmovups 17408+32768*\\h(%rdi),%ymm0\n"
"vmovups 17920+32768*\\h(%rdi),%ymm1\n"
"vblendps $170,%ymm1,%ymm0,%ymm6\n"
"vblendps $85,%ymm1,%ymm0,%ymm7\n"
"vmovaps %ymm6,512+8192*\\h(%rsi)\n"
"vmovaps %ymm7,640+8192*\\h(%rsi)\n"
"vmulps %ymm0,%ymm0,%ymm9\n"
"vmulps %ymm1,%ymm1,%ymm10\n"
"vmovups 18432+32768*\\h(%rdi),%ymm0\n"
"vmovups 18944+32768*\\h(%rdi),%ymm1\n"
"vblendps $170,%ymm1,%ymm0,%ymm6\n"
"vblendps $85,%ymm1,%ymm0,%ymm7\n"
"vmovaps %ymm6,1024+8192*\\h(%rsi)\n"
"vmovaps %ymm7,1152+8192*\\h(%rsi)\n"
"vfmadd231ps %ymm0,%ymm0,%ymm2\n"
"vfmadd231ps %ymm1,%ymm1,%ymm3\n"
"vmovups 19456+32768*\\h(%rdi),%ymm0\n"
"vmovups 19968+32768*\\h(%rdi),%ymm1\n"
"vblendps $170,%ymm1,%ymm0,%ymm6\n"
"vblendps $85,%ymm1,%ymm0,%ymm7\n"
"vmovaps %ymm6,1536+8192*\\h(%rsi)\n"
"vmovaps %ymm7,1664+8192*\\h(%rsi)\n"
"vfmadd231ps %ymm0,%ymm0,%ymm9\n"
"vfmadd231ps %ymm1,%ymm1,%ymm10\n"
"vaddps %ymm2,%ymm3,%ymm6\n"
"vaddps %ymm9,%ymm10,%ymm7\n"
"vaddps %ymm6,%ymm7,%ymm6\n"
"vaddps %ymm6,%ymm11,%ymm11\n"
"vaddps %ymm5,%ymm11,%ymm5\n"
"vpmaxud %ymm5,%ymm13,%ymm13\n"
"vmovups 20480+32768*\\h(%rdi),%ymm0\n"
"vmovups 20992+32768*\\h(%rdi),%ymm1\n"
"vblendps $170,%ymm1,%ymm0,%ymm6\n"
"vblendps $85,%ymm1,%ymm0,%ymm7\n"
"vmovaps %ymm6,2048+8192*\\h(%rsi)\n"
"vmovaps %ymm7,2176+8192*\\h(%rsi)\n"
"vfmadd231ps %ymm0,%ymm0,%ymm2\n"
"vfmadd231ps %ymm1,%ymm1,%ymm3\n"
"vmovups 21504+32768*\\h(%rdi),%ymm0\n"
"vmovups 22016+32768*\\h(%rdi),%ymm1\n"
"vblendps $170,%ymm1,%ymm0,%ymm6\n"
"vblendps $85,%ymm1,%ymm0,%ymm7\n"
"vmovaps %ymm6,2816+8192*\\h(%rsi)\n"
"vmovaps %ymm7,2944+8192*\\h(%rsi)\n"
"vfmadd231ps %ymm0,%ymm0,%ymm9\n"
"vfmadd231ps %ymm1,%ymm1,%ymm10\n"
"vmovups 22528+32768*\\h(%rdi),%ymm0\n"
"vmovups 23040+32768*\\h(%rdi),%ymm1\n"
"vblendps $170,%ymm1,%ymm0,%ymm6\n"
"vblendps $85,%ymm1,%ymm0,%ymm7\n"
"vmovaps %ymm6,3328+8192*\\h(%rsi)\n"
"vmovaps %ymm7,3456+8192*\\h(%rsi)\n"
"vfmadd231ps %ymm0,%ymm0,%ymm2\n"
"vfmadd231ps %ymm1,%ymm1,%ymm3\n"
"vmovups 23552+32768*\\h(%rdi),%ymm0\n"
"vmovups 24064+32768*\\h(%rdi),%ymm1\n"
"vblendps $170,%ymm1,%ymm0,%ymm6\n"
"vblendps $85,%ymm1,%ymm0,%ymm7\n"
"vmovaps %ymm6,4096+8192*\\h(%rsi)\n"
"vmovaps %ymm7,4224+8192*\\h(%rsi)\n"
"vfmadd231ps %ymm0,%ymm0,%ymm9\n"
"vfmadd231ps %ymm1,%ymm1,%ymm10\n"
"vmovups 24576+32768*\\h(%rdi),%ymm0\n"
"vmovups 25088+32768*\\h(%rdi),%ymm1\n"
"vblendps $170,%ymm1,%ymm0,%ymm6\n"
"vblendps $85,%ymm1,%ymm0,%ymm7\n"
"vmovaps %ymm6,4608+8192*\\h(%rsi)\n"
"vmovaps %ymm7,4736+8192*\\h(%rsi)\n"
"vfmadd231ps %ymm0,%ymm0,%ymm2\n"
"vfmadd231ps %ymm1,%ymm1,%ymm3\n"
"vmovups 25600+32768*\\h(%rdi),%ymm0\n"
"vmovups 26112+32768*\\h(%rdi),%ymm1\n"
"vblendps $170,%ymm1,%ymm0,%ymm6\n"
"vblendps $85,%ymm1,%ymm0,%ymm7\n"
"vmovaps %ymm6,5376+8192*\\h(%rsi)\n"
"vmovaps %ymm7,5504+8192*\\h(%rsi)\n"
"vfmadd231ps %ymm0,%ymm0,%ymm9\n"
"vfmadd231ps %ymm1,%ymm1,%ymm10\n"
"vmovups 26624+32768*\\h(%rdi),%ymm0\n"
"vmovups 27136+32768*\\h(%rdi),%ymm1\n"
"vblendps $170,%ymm1,%ymm0,%ymm6\n"
"vblendps $85,%ymm1,%ymm0,%ymm7\n"
"vmovaps %ymm6,5888+8192*\\h(%rsi)\n"
"vmovaps %ymm7,6016+8192*\\h(%rsi)\n"
"vfmadd231ps %ymm0,%ymm0,%ymm2\n"
"vfmadd231ps %ymm1,%ymm1,%ymm3\n"
"vmovups 27648+32768*\\h(%rdi),%ymm0\n"
"vmovups 28160+32768*\\h(%rdi),%ymm1\n"
"vblendps $170,%ymm1,%ymm0,%ymm6\n"
"vblendps $85,%ymm1,%ymm0,%ymm7\n"
"vmovaps %ymm6,6656+8192*\\h(%rsi)\n"
"vmovaps %ymm7,6784+8192*\\h(%rsi)\n"
"vfmadd231ps %ymm0,%ymm0,%ymm9\n"
"vfmadd231ps %ymm1,%ymm1,%ymm10\n"
"vmovups 28672+32768*\\h(%rdi),%ymm0\n"
"vmovups 29184+32768*\\h(%rdi),%ymm1\n"
"vblendps $170,%ymm1,%ymm0,%ymm6\n"
"vblendps $85,%ymm1,%ymm0,%ymm7\n"
"vmovaps %ymm6,7168+8192*\\h(%rsi)\n"
"vmovaps %ymm7,7296+8192*\\h(%rsi)\n"
"vfmadd231ps %ymm0,%ymm0,%ymm2\n"
"vfmadd231ps %ymm1,%ymm1,%ymm3\n"
"vmovups 29696+32768*\\h(%rdi),%ymm0\n"
"vmovups 30208+32768*\\h(%rdi),%ymm1\n"
"vblendps $170,%ymm1,%ymm0,%ymm6\n"
"vblendps $85,%ymm1,%ymm0,%ymm7\n"
"vmovaps %ymm6,7680+8192*\\h(%rsi)\n"
"vmovaps %ymm7,7808+8192*\\h(%rsi)\n"
"vfmadd231ps %ymm0,%ymm0,%ymm9\n"
"vfmadd231ps %ymm1,%ymm1,%ymm10\n"
"vaddps %ymm2,%ymm3,%ymm2\n"
"vaddps %ymm9,%ymm10,%ymm9\n"
"vaddps %ymm2,%ymm9,%ymm2\n"
"vaddps %ymm4,%ymm2,%ymm2\n"
"vpmaxud %ymm2,%ymm12,%ymm12\n"
".endr\n"
"vpmaxud %ymm14,%ymm15,%ymm15\n"
"add $32,%rdi\n"
"add $32,%rsi\n"
"add $32,%rdx\n"
"dec %eax\n"
"jnz 1b\n"
"vextractf128 $1,%ymm12,%xmm0\n"
"vpmaxud %xmm0,%xmm12,%xmm12\n"
"vpshufd $78,%xmm12,%xmm0\n"
"vpmaxud %xmm0,%xmm12,%xmm12\n"
"vpshufd $177,%xmm12,%xmm0\n"
"vpmaxud %xmm0,%xmm12,%xmm12\n"
"vextractf128 $1,%ymm13,%xmm0\n"
"vpmaxud %xmm0,%xmm13,%xmm13\n"
"vpshufd $78,%xmm13,%xmm0\n"
"vpmaxud %xmm0,%xmm13,%xmm13\n"
"vpshufd $177,%xmm13,%xmm0\n"
"vpmaxud %xmm0,%xmm13,%xmm13\n"
"vextractf128 $1,%ymm15,%xmm0\n"
"vpmaxud %xmm0,%xmm15,%xmm15\n"
"vpshufd $78,%xmm15,%xmm0\n"
"vpmaxud %xmm0,%xmm15,%xmm15\n"
"vpshufd $177,%xmm15,%xmm0\n"
"vpmaxud %xmm0,%xmm15,%xmm15\n"
"vblendps $4,%xmm12,%xmm15,%xmm15\n"
"vblendps $8,%xmm13,%xmm15,%xmm15\n"
"vmovups %xmm15,(%rcx)\n"
"vzeroupper\n"
"ret\n"
".size td_b128,.-td_b128\n"
".macro pm128 k,l,d\n"
"vbroadcastss 0+4*\\k(%rdi),%ymm0\n"
"vbroadcastss 512+4*\\k(%rdi),%ymm1\n"
"vbroadcastss 0+4*\\l(%rdi),%ymm2\n"
"vbroadcastss 512+4*\\l(%rdi),%ymm3\n"
"vmovaps 0+\\d(%rsi),%ymm4\n"
"vmovaps 128+\\d(%rsi),%ymm5\n"
"vaddps %ymm0,%ymm5,%ymm6\n"
"vaddps %ymm2,%ymm4,%ymm7\n"
"vaddps %ymm1,%ymm5,%ymm5\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vfmadd231ps %ymm6,%ymm7,%ymm8\n"
"vfmadd231ps %ymm5,%ymm4,%ymm12\n"
"vmovaps 32+\\d(%rsi),%ymm4\n"
"vmovaps 160+\\d(%rsi),%ymm5\n"
"vaddps %ymm0,%ymm5,%ymm6\n"
"vaddps %ymm2,%ymm4,%ymm7\n"
"vaddps %ymm1,%ymm5,%ymm5\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vfmadd231ps %ymm6,%ymm7,%ymm9\n"
"vfmadd231ps %ymm5,%ymm4,%ymm13\n"
"vmovaps 64+\\d(%rsi),%ymm4\n"
"vmovaps 192+\\d(%rsi),%ymm5\n"
"vaddps %ymm0,%ymm5,%ymm6\n"
"vaddps %ymm2,%ymm4,%ymm7\n"
"vaddps %ymm1,%ymm5,%ymm5\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vfmadd231ps %ymm6,%ymm7,%ymm10\n"
"vfmadd231ps %ymm5,%ymm4,%ymm14\n"
"vmovaps 96+\\d(%rsi),%ymm4\n"
"vmovaps 224+\\d(%rsi),%ymm5\n"
"vaddps %ymm0,%ymm5,%ymm6\n"
"vaddps %ymm2,%ymm4,%ymm7\n"
"vaddps %ymm1,%ymm5,%ymm5\n"
"vaddps %ymm3,%ymm4,%ymm4\n"
"vfmadd231ps %ymm6,%ymm7,%ymm11\n"
"vfmadd231ps %ymm5,%ymm4,%ymm15\n"
".endm\n"
".macro hm128 k,d\n"
"vbroadcastsd 0+4*\\k(%rdi),%ymm0\n"
"vbroadcastsd 512+4*\\k(%rdi),%ymm1\n"
"vmovaps 0+\\d(%rsi),%ymm4\n"
"vfmadd231ps %ymm0,%ymm4,%ymm8\n"
"vfmadd231ps %ymm1,%ymm4,%ymm12\n"
"vmovaps 32+\\d(%rsi),%ymm5\n"
"vfmadd231ps %ymm0,%ymm5,%ymm9\n"
"vfmadd231ps %ymm1,%ymm5,%ymm13\n"
"vmovaps 64+\\d(%rsi),%ymm6\n"
"vfmadd231ps %ymm0,%ymm6,%ymm10\n"
"vfmadd231ps %ymm1,%ymm6,%ymm14\n"
"vmovaps 96+\\d(%rsi),%ymm7\n"
"vfmadd231ps %ymm0,%ymm7,%ymm11\n"
"vfmadd231ps %ymm1,%ymm7,%ymm15\n"
"vpermilps $177,%ymm0,%ymm2\n"
"vpermilps $177,%ymm1,%ymm3\n"
"vmovaps 128+\\d(%rsi),%ymm4\n"
"vfmadd231ps %ymm2,%ymm4,%ymm8\n"
"vfmadd231ps %ymm3,%ymm4,%ymm12\n"
"vmovaps 160+\\d(%rsi),%ymm5\n"
"vfmadd231ps %ymm2,%ymm5,%ymm9\n"
"vfmadd231ps %ymm3,%ymm5,%ymm13\n"
"vmovaps 192+\\d(%rsi),%ymm6\n"
"vfmadd231ps %ymm2,%ymm6,%ymm10\n"
"vfmadd231ps %ymm3,%ymm6,%ymm14\n"
"vmovaps 224+\\d(%rsi),%ymm7\n"
"vfmadd231ps %ymm2,%ymm7,%ymm11\n"
"vfmadd231ps %ymm3,%ymm7,%ymm15\n"
".endm\n"
".macro tm128 name,store\n"
".text\n"
".p2align 6\n"
".globl \\name\n"
".hidden \\name\n"
".type \\name,@function\n"
"\\name:\n"
"mov $64,%r10d\n"
"xor %r11d,%r11d\n"
".p2align 6\n"
"1:\n"
"vbroadcastss 0(%rcx),%ymm0\n"
"vbroadcastss 8(%rcx),%ymm1\n"
"vmovaps 0(%r8),%ymm4\n"
"vsubps %ymm0,%ymm4,%ymm8\n"
"vsubps %ymm1,%ymm4,%ymm12\n"
"vmovaps 32(%r8),%ymm4\n"
"vsubps %ymm0,%ymm4,%ymm9\n"
"vsubps %ymm1,%ymm4,%ymm13\n"
"vmovaps 64(%r8),%ymm4\n"
"vsubps %ymm0,%ymm4,%ymm10\n"
"vsubps %ymm1,%ymm4,%ymm14\n"
"vmovaps 96(%r8),%ymm4\n"
"vsubps %ymm0,%ymm4,%ymm11\n"
"vsubps %ymm1,%ymm4,%ymm15\n"
"hm128 32,0\n"
"pm128 0,16,256\n"
"hm128 34,512\n"
"pm128 1,17,768\n"
"hm128 36,1024\n"
"pm128 2,18,1280\n"
"hm128 38,1536\n"
"pm128 3,19,1792\n"
"hm128 40,2048\n"
"pm128 4,20,2304\n"
"pm128 5,21,2560\n"
"hm128 42,2816\n"
"pm128 6,22,3072\n"
"hm128 44,3328\n"
"pm128 7,23,3584\n"
"pm128 8,24,3840\n"
"hm128 46,4096\n"
"pm128 9,25,4352\n"
"hm128 48,4608\n"
"pm128 10,26,4864\n"
"pm128 11,27,5120\n"
"hm128 50,5376\n"
"pm128 12,28,5632\n"
"hm128 52,5888\n"
"pm128 13,29,6144\n"
"pm128 14,30,6400\n"
"hm128 54,6656\n"
"pm128 15,31,6912\n"
"hm128 56,7168\n"
"pm128 60,62,7424\n"
"hm128 58,7680\n"
"pm128 61,63,7936\n"
"test %r11d,%r11d\n"
"jnz 2f\n"
"vmovaps %ymm8,0(%r9)\n"
"vmovaps %ymm9,32(%r9)\n"
"vmovaps %ymm10,64(%r9)\n"
"vmovaps %ymm11,96(%r9)\n"
"vmovaps %ymm12,128(%r9)\n"
"vmovaps %ymm13,160(%r9)\n"
"vmovaps %ymm14,192(%r9)\n"
"vmovaps %ymm15,224(%r9)\n"
"add $256,%rdi\n"
"add $8192,%rsi\n"
"add $4,%rcx\n"
"add $128,%r8\n"
"inc %r11d\n"
"jmp 1b\n"
"2:\n"
"vaddps 0(%r9),%ymm8,%ymm8\n"
"vaddps 32(%r9),%ymm9,%ymm9\n"
"vaddps 64(%r9),%ymm10,%ymm10\n"
"vaddps 96(%r9),%ymm11,%ymm11\n"
"vaddps 128(%r9),%ymm12,%ymm12\n"
"vaddps 160(%r9),%ymm13,%ymm13\n"
"vaddps 192(%r9),%ymm14,%ymm14\n"
"vaddps 224(%r9),%ymm15,%ymm15\n"
"\\store %ymm8,0(%rdx)\n"
"\\store %ymm9,32(%rdx)\n"
"\\store %ymm10,64(%rdx)\n"
"\\store %ymm11,96(%rdx)\n"
"\\store %ymm12,512(%rdx)\n"
"\\store %ymm13,544(%rdx)\n"
"\\store %ymm14,576(%rdx)\n"
"\\store %ymm15,608(%rdx)\n"
"add $768,%rdi\n"
"sub $8192,%rsi\n"
"add $12,%rcx\n"
"sub $128,%r8\n"
"add $1024,%rdx\n"
"xor %r11d,%r11d\n"
"dec %r10d\n"
"jnz 1b\n"
"vzeroupper\n"
"ret\n"
".size \\name,.-\\name\n"
".endm\n"
"tm128 td_n128,vmovntps\n"
"tm128 td_u128,vmovups\n"
".purgem pm128\n"
".purgem hm128\n"
".purgem tm128\n"
".text\n"
".p2align 6\n"
".globl td_d128\n"
".hidden td_d128\n"
".type td_d128,@function\n"
"td_d128:\n"
"mov $128,%eax\n"
"1:\n"
"xor %r10d,%r10d\n"
".p2align 5\n"
"2:\n"
"vxorps %xmm0,%xmm0,%xmm0\n"
"vxorps %xmm1,%xmm1,%xmm1\n"
"vxorps %xmm2,%xmm2,%xmm2\n"
"vxorps %xmm3,%xmm3,%xmm3\n"
"vxorps %xmm4,%xmm4,%xmm4\n"
"vxorps %xmm5,%xmm5,%xmm5\n"
"vxorps %xmm6,%xmm6,%xmm6\n"
"vxorps %xmm7,%xmm7,%xmm7\n"
".irp i,0,8,16,24,32,40,48,56\n"
"vbroadcastss 0+4*\\i(%rdi),%ymm8\n"
"vfmadd231ps 0+512*\\i(%rsi,%r10),%ymm8,%ymm0\n"
"vbroadcastss 4+4*\\i(%rdi),%ymm8\n"
"vfmadd231ps 512+512*\\i(%rsi,%r10),%ymm8,%ymm1\n"
"vbroadcastss 8+4*\\i(%rdi),%ymm8\n"
"vfmadd231ps 1024+512*\\i(%rsi,%r10),%ymm8,%ymm2\n"
"vbroadcastss 12+4*\\i(%rdi),%ymm8\n"
"vfmadd231ps 1536+512*\\i(%rsi,%r10),%ymm8,%ymm3\n"
"vbroadcastss 16+4*\\i(%rdi),%ymm8\n"
"vfmadd231ps 2048+512*\\i(%rsi,%r10),%ymm8,%ymm4\n"
"vbroadcastss 20+4*\\i(%rdi),%ymm8\n"
"vfmadd231ps 2560+512*\\i(%rsi,%r10),%ymm8,%ymm5\n"
"vbroadcastss 24+4*\\i(%rdi),%ymm8\n"
"vfmadd231ps 3072+512*\\i(%rsi,%r10),%ymm8,%ymm6\n"
"vbroadcastss 28+4*\\i(%rdi),%ymm8\n"
"vfmadd231ps 3584+512*\\i(%rsi,%r10),%ymm8,%ymm7\n"
".endr\n"
"vaddps %ymm1,%ymm0,%ymm0\n"
"vaddps %ymm3,%ymm2,%ymm2\n"
"vaddps %ymm5,%ymm4,%ymm4\n"
"vaddps %ymm7,%ymm6,%ymm6\n"
"vaddps %ymm2,%ymm0,%ymm0\n"
"vaddps %ymm6,%ymm4,%ymm4\n"
"vaddps %ymm4,%ymm0,%ymm0\n"
"vmovaps %ymm0,%ymm9\n"
"vxorps %xmm0,%xmm0,%xmm0\n"
"vxorps %xmm1,%xmm1,%xmm1\n"
"vxorps %xmm2,%xmm2,%xmm2\n"
"vxorps %xmm3,%xmm3,%xmm3\n"
"vxorps %xmm4,%xmm4,%xmm4\n"
"vxorps %xmm5,%xmm5,%xmm5\n"
"vxorps %xmm6,%xmm6,%xmm6\n"
"vxorps %xmm7,%xmm7,%xmm7\n"
".irp i,0,8,16,24,32,40,48,56\n"
"vbroadcastss 256+4*\\i(%rdi),%ymm8\n"
"vfmadd231ps 32768+512*\\i(%rsi,%r10),%ymm8,%ymm0\n"
"vbroadcastss 260+4*\\i(%rdi),%ymm8\n"
"vfmadd231ps 33280+512*\\i(%rsi,%r10),%ymm8,%ymm1\n"
"vbroadcastss 264+4*\\i(%rdi),%ymm8\n"
"vfmadd231ps 33792+512*\\i(%rsi,%r10),%ymm8,%ymm2\n"
"vbroadcastss 268+4*\\i(%rdi),%ymm8\n"
"vfmadd231ps 34304+512*\\i(%rsi,%r10),%ymm8,%ymm3\n"
"vbroadcastss 272+4*\\i(%rdi),%ymm8\n"
"vfmadd231ps 34816+512*\\i(%rsi,%r10),%ymm8,%ymm4\n"
"vbroadcastss 276+4*\\i(%rdi),%ymm8\n"
"vfmadd231ps 35328+512*\\i(%rsi,%r10),%ymm8,%ymm5\n"
"vbroadcastss 280+4*\\i(%rdi),%ymm8\n"
"vfmadd231ps 35840+512*\\i(%rsi,%r10),%ymm8,%ymm6\n"
"vbroadcastss 284+4*\\i(%rdi),%ymm8\n"
"vfmadd231ps 36352+512*\\i(%rsi,%r10),%ymm8,%ymm7\n"
".endr\n"
"vaddps %ymm1,%ymm0,%ymm0\n"
"vaddps %ymm3,%ymm2,%ymm2\n"
"vaddps %ymm5,%ymm4,%ymm4\n"
"vaddps %ymm7,%ymm6,%ymm6\n"
"vaddps %ymm2,%ymm0,%ymm0\n"
"vaddps %ymm6,%ymm4,%ymm4\n"
"vaddps %ymm4,%ymm0,%ymm0\n"
"vaddps %ymm9,%ymm0,%ymm0\n"
"vmovups %ymm0,(%rdx,%r10)\n"
"add $32,%r10\n"
"cmp $128,%r10\n"
"jne 2b\n"
"add $512,%rdi\n"
"add $512,%rdx\n"
"dec %eax\n"
"jne 1b\n"
"vzeroupper\n"
"ret\n"
".size td_d128,.-td_d128\n"
);

extern void td_a128(const float*,float*,float*);
extern void td_b128(const float*,float*,float*,float*);
extern void td_d128(const float*,const float*,float*);
extern void td_n128(const float*,const float*,float*,const float*,const float*,float*);
extern void td_u128(const float*,const float*,float*,const float*,const float*,float*);

static __attribute__((noinline,hot)) void section128(const float *A,const float *B,float *C){
 float x[256] __attribute__((aligned(64)));
 float y[64] __attribute__((aligned(64)));
 float b[4096] __attribute__((aligned(64)));
 float spare[64] __attribute__((aligned(64)));
 float ca[4],cb[4];
 const int nt=((uintptr_t)C&63u)==0;
 td_a128(A,x,ca);
 for(int j=0;j<128;j+=32){
  td_b128(B+j,b,y,cb);
  __m128 sum;
  __asm__ ("vaddps %1,%2,%0":"=x"(sum):"x"(_mm_loadu_ps(ca)),"x"(_mm_loadu_ps(cb)));
  __m128i raw=_mm_castps_si128(sum);
  unsigned h=(unsigned)_mm_extract_epi32(raw,2);
  unsigned p=(unsigned)_mm_extract_epi32(raw,0);
  unsigned v=(unsigned)_mm_extract_epi32(raw,3);
  if(h<=0x427fc000u && p<=0x428c0000u && v<=0x41ffc000u){
   if(nt)td_n128(A,b,C+j,x,y,spare);
   else td_u128(A,b,C+j,x,y,spare);
  }else if(h<=0x42fe0000u){
   td_d128(A,B+j,C+j);
  }else{
   if(nt)_mm_sfence();
   wide128(A,B,C,128,128,128);
   return;
  }
 }
 if(nt)_mm_sfence();
}
#endif
void challenge_gemm(const float*A,const float*B,float*C,int M,int N,int K){
#if defined(__x86_64__) && defined(__AVX2__) && defined(__ELF__) && defined(__FMA__)
 if(M==128 && N==128 && K==128 && !(_mm_getcsr()&0x6000u)){
  section128(A,B,C);
  return;
 }
#endif
 wide128(A,B,C,M,N,K);
}
