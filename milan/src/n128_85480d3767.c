/* MIT. Terry-Ding. N128. Three independent 40, 40 and 48 term
 * sections with a single delayed self correction in each, injected
 * after four complete paired groups. Every A and B coordinate is
 * covered by the prefix error certificate. All uniform scales share
 * the same weighted comparison. Register order derived from #29915,
 * with new K placement and packed panel. The corrected accumulator
 * has no unobserved dependency on caller-provided output or padding.
 * Input recovery from our #41072 / sprint29 pilot. Original notices
 * retained below describe the respective prior implementations.
 */
/* MIT. @Terry-Ding. Adapted panel functions from Lexovian #29562.
 * New prologue, paired reduction, scratch placement and dispatch.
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
/* Terry-Ding MIT. N128. Uniform 5x16 Winograd tiles. Packed octet
 * differences let ten outputs survive every pair with one row and
 * column projection per half. The root octet alternates. Bound both
 * operands through every squared norm, all early and late projections,
 * and the error of each factor addition and difference. New assembly
 * and numerical tests based on our B1185, rectangle idea k128ring28
 * and #41072. Keep all prior notices. Wide input decoding from #41072.
 */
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
/* Width-preserving recovery even when DAZ or FTZ is active. */
static inline void write128(float *p,double q){
 if(__builtin_fabs(q)<0x1p-126){
  double s=__builtin_fabs(q)*0x1p149;
  unsigned z=(unsigned)s;
  double rem=s-z;
  if(rem>0.5 || (rem==0.5 && (z&1)))z++;
  if(q<0)z|=0x80000000u;
  __builtin_memcpy(p,&z,4);
 }else *p=(float)q;
}
static __attribute__((noinline,optimize("O3","no-associative-math"))) void wide128(
 const float *A,const float *B,float *C,int M,int N,int K){
 if(M==128 && N==128 && K==128){
  _Alignas(64) double a64[128][128],p[128][8];
  for(int i=0;i<128;i++)for(int k=0;k<128;k++)a64[i][k]=widen128(A+128*i+k);
  for(int j=0;j<128;j+=8){
   for(int k=0;k<128;k++)for(int t=0;t<8;t++)p[k][t]=widen128(B+k*128+j+t);
   for(int i=0;i<128;i+=4){
    double q[4][8]={{0}};
    for(int k=0;k<128;k++)for(int m=0;m<4;m++)
     for(int t=0;t<8;t++)q[m][t]+=a64[i+m][k]*p[k][t];
    for(int m=0;m<4;m++)for(int t=0;t<8;t++)
     write128(C+(i+m)*128+j+t,q[m][t]);
   }
  }
  return;
 }
 for(int i=0;i<M;i++)for(int j=0;j<N;j++){
  double q=0;
  for(int k=0;k<K;k++)q+=widen128(A+(size_t)i*K+k)*widen128(B+(size_t)k*N+j);
  write128(C+(size_t)i*N+j,q);
 }
}
#if defined(__x86_64__) && defined(__AVX2__) && defined(__ELF__) && defined(__FMA__)
#pragma GCC push_options
#pragma GCC optimize("no-associative-math","fp-contract=off")
typedef __m256 V;
typedef __m128 S;
typedef struct {float peak,w;} Bound;
#define AI static inline __attribute__((always_inline))
#define LD _mm256_loadu_ps
#define ST _mm256_store_ps
#define ADD _mm256_add_ps
#define MUL _mm256_mul_ps
#define FMA _mm256_fmadd_ps
#define MX _mm256_max_ps
#define V0 _mm256_setzero_ps()
AI V mag(V x){return _mm256_and_ps(x,_mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff)));}
AI V p2(V x,V y){return MX(mag(x),mag(y));}
AI float s4(S t){
 t=_mm_add_ps(t,_mm_movehl_ps(t,t));
 return _mm_cvtss_f32(_mm_add_ss(t,_mm_shuffle_ps(t,t,85)));
}
AI float s8(V x){return s4(_mm_add_ps(_mm256_castps256_ps128(x),_mm256_extractf128_ps(x,1)));}
AI float top(V x){
 S t=_mm_max_ps(_mm256_castps256_ps128(x),_mm256_extractf128_ps(x,1));
 t=_mm_max_ps(t,_mm_movehl_ps(t,t));
 return _mm_cvtss_f32(_mm_max_ss(t,_mm_shuffle_ps(t,t,85)));
}
AI float bigger(float a,float b){return a>b?a:b;}
_Alignas(64) static const float cost[8][8]={
  {53.f, 47.f, 41.f, 35.f, 31.f, 31.f, 31.f, 31.f},
  {33.f, 30.f, 27.f, 24.f, 20.f, 17.f, 14.f, 11.f},
  {53.f, 47.f, 41.f, 35.f, 31.f, 31.f, 31.f, 31.f},
  {33.f, 30.f, 27.f, 24.f, 20.f, 17.f, 14.f, 11.f},
  {58.f, 52.f, 46.f, 40.f, 36.f, 36.f, 36.f, 36.f},
  {38.f, 35.f, 32.f, 29.f, 25.f, 22.f, 19.f, 16.f},
  {31.f, 31.f, 31.f, 31.f, 36.f, 36.f, 36.f, 36.f},
  {8.f, 5.f, 8.f, 5.f, 13.f, 10.f, 7.f, 4.f},
};
AI float sf(S a){return _mm_cvtss_f32(a);}
static __attribute__((hot,noinline)) Bound rows(const float *A,float *q){
 V peak=V0;
 float H=0;
 _Pragma("GCC unroll 1")
 for(int i=0;i<128;i++){
  V P=V0,D=V0,Q[4];
  _Pragma("GCC unroll 4")
  for(int g=0;g<4;g++){
   const float *p=A+128*i+32*g;
   V x=LD(p),y=LD(p+8),d=LD(p+16),e=LD(p+24);
   peak=MX(peak,MX(p2(x,y),p2(d,e)));
   P=FMA(FMA(x,x,MUL(y,y)),LD(cost[2*g]),P);
   D=FMA(FMA(d,d,MUL(e,e)),LD(cost[2*g+1]),D);
   Q[g]=MUL(x,y);
  }
  S x=_mm256_castps256_ps128(Q[3]);
  S t=_mm_add_ps(x,_mm_shuffle_ps(x,x,177));
  q[3*i]=-(s8(Q[0])+sf(t));
  q[3*i+1]=-(s8(Q[1])+sf(_mm_movehl_ps(t,t)));
  q[3*i+2]=-(s8(Q[2])+s4(_mm256_extractf128_ps(Q[3],1)));
  H=bigger(H,s8(ADD(P,D)));
 }
 return (Bound){top(peak),H};
}
#define SLOT(I,J,VV) ST(pack+128*(I)+8*(J),VV)
#define UNIT(I,K,WP,WD,Q,STEP) do{                 \
 const float *t=p+128*(K);                         \
 V x=LD(t),y=LD(t+8*128),d=LD(t+16*128),e=LD(t+24*128); \
 SLOT(I,xb,x); SLOT(I,yb,y); SLOT(I,j,d); SLOT(I,eb,e); \
 peak=MX(peak,MX(p2(x,y),p2(d,e)));               \
 P=FMA(FMA(x,x,MUL(y,y)),_mm256_set1_ps(WP),P); \
 D=FMA(FMA(d,d,MUL(e,e)),_mm256_set1_ps(WD),D); \
 Q=(STEP)?FMA(x,y,Q):MUL(x,y);                   \
}while(0)
static __attribute__((hot,noinline)) Bound cols(const float *B,float *pack,float *col){
 V peak=V0,H=V0;
 _Pragma("GCC unroll 1")
 for(int j=0;j<4;j++){
  const float *p=B+8*j;
  int xb=(j<2?4:8)+2*j+(j==1),yb=xb^1,eb=8+(j^2);
  V P=V0,D=V0;
  { V pair0,pair1,pair2,pair3,q8;
   UNIT(0,0,53,33,pair0,0);
   UNIT(1,1,47,30,pair0,1);
   UNIT(2,2,41,27,pair1,0);
   UNIT(3,3,35,24,pair1,1);
   UNIT(4,4,31,20,pair2,0);
   UNIT(5,5,31,17,pair2,1);
   UNIT(6,6,31,14,pair3,0);
   UNIT(7,7,31,11,pair3,1);
   q8=ADD(ADD(pair0,pair1),ADD(pair2,pair3));
   UNIT(8,96,31,8,pair0,0);
   UNIT(9,97,31,5,pair0,1);
   ST(col+8*j+0,_mm256_sub_ps(V0,ADD(q8,pair0))); }
  { V pair0,pair1,pair2,pair3,q8;
   UNIT(10,32,53,33,pair0,0);
   UNIT(11,33,47,30,pair0,1);
   UNIT(12,34,41,27,pair1,0);
   UNIT(13,35,35,24,pair1,1);
   UNIT(14,36,31,20,pair2,0);
   UNIT(15,37,31,17,pair2,1);
   UNIT(16,38,31,14,pair3,0);
   UNIT(17,39,31,11,pair3,1);
   q8=ADD(ADD(pair0,pair1),ADD(pair2,pair3));
   UNIT(18,98,31,8,pair0,0);
   UNIT(19,99,31,5,pair0,1);
   ST(col+8*j+32,_mm256_sub_ps(V0,ADD(q8,pair0))); }
  { V pair0,pair1,pair2,pair3,q8;
   UNIT(20,64,58,38,pair0,0);
   UNIT(21,65,52,35,pair0,1);
   UNIT(22,66,46,32,pair1,0);
   UNIT(23,67,40,29,pair1,1);
   UNIT(24,68,36,25,pair2,0);
   UNIT(25,69,36,22,pair2,1);
   UNIT(26,70,36,19,pair3,0);
   UNIT(27,71,36,16,pair3,1);
   q8=ADD(ADD(pair0,pair1),ADD(pair2,pair3));
   UNIT(28,100,36,13,pair0,0);
   UNIT(29,101,36,10,pair0,1);
   UNIT(30,102,36,7,pair1,0);
   UNIT(31,103,36,4,pair1,1);
   ST(col+8*j+64,_mm256_sub_ps(V0,ADD(q8,ADD(pair0,pair1)))); }
  H=MX(H,ADD(P,D));
 }
 return (Bound){top(peak),top(H)};
}
__asm__(
".macro tdunit ax,bx,fst\nvbroadcastss \\ax+64(%rdi),%ymm0\nvbroadcastss \\ax+576(%rdi),%ymm1\nvbroadcastss \\ax+32(%rdi),%ymm2\nvbroadcastss \\ax+0(%rdi),%ymm3\n"
"vmovaps \\bx+96(%rsi),%ymm5\nvmovaps \\bx+0(%rsi),%ymm6\nvbroadcastss \\ax+544(%rdi),%ymm4\nvmovaps \\bx+32(%rsi),%ymm7\n\\fst %ymm6,%ymm0,%ymm8\n"
"\\fst %ymm6,%ymm1,%ymm12\n\\fst %ymm5,%ymm1,%ymm15\n\\fst %ymm7,%ymm1,%ymm13\n\\fst %ymm7,%ymm0,%ymm9\nvmovaps \\bx+160(%rsi),%ymm6\n"
"vmovaps \\bx+64(%rsi),%ymm7\n\\fst %ymm7,%ymm0,%ymm10\n\\fst %ymm7,%ymm1,%ymm14\n\\fst %ymm5,%ymm0,%ymm11\nvaddps %ymm6,%ymm3,%ymm0\n"
"vmovaps \\bx+128(%rsi),%ymm1\nvaddps %ymm1,%ymm2,%ymm5\nvaddps %ymm1,%ymm4,%ymm1\nvbroadcastss \\ax+512(%rdi),%ymm7\nvaddps %ymm6,%ymm7,%ymm6\n"
"vfmadd231ps %ymm0,%ymm5,%ymm8\nvfmadd231ps %ymm6,%ymm1,%ymm12\nvmovaps \\bx+192(%rsi),%ymm0\nvaddps %ymm0,%ymm3,%ymm1\nvmovaps \\bx+224(%rsi),%ymm5\n"
"vaddps %ymm5,%ymm4,%ymm6\nvaddps %ymm5,%ymm2,%ymm5\nvfmadd231ps %ymm1,%ymm5,%ymm9\nvaddps %ymm0,%ymm7,%ymm0\nvbroadcastss \\ax+96(%rdi),%ymm1\n"
"vfmadd231ps %ymm0,%ymm6,%ymm13\nvmovaps \\bx+288(%rsi),%ymm6\nvbroadcastss \\ax+608(%rdi),%ymm0\nvmovaps \\bx+256(%rsi),%ymm5\nvfmadd231ps %ymm5,%ymm0,%ymm14\n"
"vfmadd231ps %ymm5,%ymm1,%ymm10\nvmovaps \\bx+320(%rsi),%ymm5\nvfmadd231ps %ymm6,%ymm1,%ymm11\nvfmadd231ps %ymm6,%ymm0,%ymm15\nvmovaps \\bx+352(%rsi),%ymm6\n"
"vfmadd231ps %ymm5,%ymm0,%ymm12\nvfmadd231ps %ymm5,%ymm1,%ymm8\nvfmadd231ps %ymm6,%ymm1,%ymm9\nvfmadd231ps %ymm6,%ymm0,%ymm13\nvmovaps \\bx+384(%rsi),%ymm0\n"
"vmovaps \\bx+416(%rsi),%ymm1\nvaddps %ymm0,%ymm4,%ymm5\nvaddps %ymm0,%ymm2,%ymm0\nvaddps %ymm1,%ymm3,%ymm6\nvaddps %ymm1,%ymm7,%ymm1\n"
"vfmadd231ps %ymm6,%ymm0,%ymm10\nvmovaps \\bx+448(%rsi),%ymm6\nvmovaps \\bx+480(%rsi),%ymm0\nvaddps %ymm0,%ymm7,%ymm7\nvaddps %ymm0,%ymm3,%ymm3\n"
"vaddps %ymm6,%ymm2,%ymm2\nvfmadd231ps %ymm1,%ymm5,%ymm14\nvaddps %ymm6,%ymm4,%ymm4\nvfmadd231ps %ymm3,%ymm2,%ymm11\nvfmadd231ps %ymm7,%ymm4,%ymm15\n"
".endm\n"
);
__asm__(
".text\n.macro tdbody nm,st\n.p2align 6\n.globl \\nm\n.hidden \\nm\n"
".type \\nm,%function\n\\nm:\nmov $64,%r9d\nlea 16384(%rsi),%r10\n.p2align 5\n"
"1:\ntdunit 0,0,vmulps\ntdunit 4,512,vfmadd231ps\ntdunit 8,1024,vfmadd231ps\ntdunit 12,1536,vfmadd231ps\n"
"vbroadcastss 0(%rcx),%ymm4\nvbroadcastss 12(%rcx),%ymm5\nvmovaps 0(%r8),%ymm0\nvmovaps 32(%r8),%ymm1\nvmovaps 64(%r8),%ymm2\n"
"vmovaps 96(%r8),%ymm3\nvaddps %ymm4,%ymm0,%ymm6\nvaddps %ymm5,%ymm0,%ymm7\nvaddps %ymm6,%ymm8,%ymm8\nvaddps %ymm7,%ymm12,%ymm12\n"
"vaddps %ymm4,%ymm1,%ymm6\nvaddps %ymm5,%ymm1,%ymm7\nvaddps %ymm6,%ymm9,%ymm9\nvaddps %ymm7,%ymm13,%ymm13\nvaddps %ymm4,%ymm2,%ymm6\n"
"vaddps %ymm5,%ymm2,%ymm7\nvaddps %ymm6,%ymm10,%ymm10\nvaddps %ymm7,%ymm14,%ymm14\nvaddps %ymm4,%ymm3,%ymm6\nvaddps %ymm5,%ymm3,%ymm7\n"
"vaddps %ymm6,%ymm11,%ymm11\nvaddps %ymm7,%ymm15,%ymm15\ntdunit 16,2048,vfmadd231ps\ntdunit 20,2560,vfmadd231ps\ntdunit 24,3072,vfmadd231ps\n"
"tdunit 28,3584,vfmadd231ps\ntdunit 384,4096,vfmadd231ps\ntdunit 388,4608,vfmadd231ps\nvmovaps %ymm8,0(%r10)\nvmovaps %ymm9,32(%r10)\n"
"vmovaps %ymm10,64(%r10)\nvmovaps %ymm11,96(%r10)\nvmovaps %ymm12,128(%r10)\nvmovaps %ymm13,160(%r10)\nvmovaps %ymm14,192(%r10)\n"
"vmovaps %ymm15,224(%r10)\ntdunit 128,5120,vmulps\ntdunit 132,5632,vfmadd231ps\ntdunit 136,6144,vfmadd231ps\ntdunit 140,6656,vfmadd231ps\n"
"vbroadcastss 4(%rcx),%ymm4\nvbroadcastss 16(%rcx),%ymm5\nvmovaps 128(%r8),%ymm0\nvmovaps 160(%r8),%ymm1\nvmovaps 192(%r8),%ymm2\n"
"vmovaps 224(%r8),%ymm3\nvaddps %ymm4,%ymm0,%ymm6\nvaddps %ymm5,%ymm0,%ymm7\nvaddps %ymm6,%ymm8,%ymm8\nvaddps %ymm7,%ymm12,%ymm12\n"
"vaddps %ymm4,%ymm1,%ymm6\nvaddps %ymm5,%ymm1,%ymm7\nvaddps %ymm6,%ymm9,%ymm9\nvaddps %ymm7,%ymm13,%ymm13\nvaddps %ymm4,%ymm2,%ymm6\n"
"vaddps %ymm5,%ymm2,%ymm7\nvaddps %ymm6,%ymm10,%ymm10\nvaddps %ymm7,%ymm14,%ymm14\nvaddps %ymm4,%ymm3,%ymm6\nvaddps %ymm5,%ymm3,%ymm7\n"
"vaddps %ymm6,%ymm11,%ymm11\nvaddps %ymm7,%ymm15,%ymm15\ntdunit 144,7168,vfmadd231ps\ntdunit 148,7680,vfmadd231ps\ntdunit 152,8192,vfmadd231ps\n"
"tdunit 156,8704,vfmadd231ps\ntdunit 392,9216,vfmadd231ps\ntdunit 396,9728,vfmadd231ps\nvaddps 0(%r10),%ymm8,%ymm8\nvaddps 32(%r10),%ymm9,%ymm9\n"
"vaddps 64(%r10),%ymm10,%ymm10\nvaddps 96(%r10),%ymm11,%ymm11\nvaddps 128(%r10),%ymm12,%ymm12\nvaddps 160(%r10),%ymm13,%ymm13\nvaddps 192(%r10),%ymm14,%ymm14\n"
"vaddps 224(%r10),%ymm15,%ymm15\nvmovaps %ymm8,256(%r10)\nvmovaps %ymm9,288(%r10)\nvmovaps %ymm10,320(%r10)\nvmovaps %ymm11,352(%r10)\n"
"vmovaps %ymm12,384(%r10)\nvmovaps %ymm13,416(%r10)\nvmovaps %ymm14,448(%r10)\nvmovaps %ymm15,480(%r10)\ntdunit 256,10240,vmulps\n"
"tdunit 260,10752,vfmadd231ps\ntdunit 264,11264,vfmadd231ps\ntdunit 268,11776,vfmadd231ps\nvbroadcastss 8(%rcx),%ymm4\nvbroadcastss 20(%rcx),%ymm5\n"
"vmovaps 256(%r8),%ymm0\nvmovaps 288(%r8),%ymm1\nvmovaps 320(%r8),%ymm2\nvmovaps 352(%r8),%ymm3\nvaddps %ymm4,%ymm0,%ymm6\n"
"vaddps %ymm5,%ymm0,%ymm7\nvaddps %ymm6,%ymm8,%ymm8\nvaddps %ymm7,%ymm12,%ymm12\nvaddps %ymm4,%ymm1,%ymm6\nvaddps %ymm5,%ymm1,%ymm7\n"
"vaddps %ymm6,%ymm9,%ymm9\nvaddps %ymm7,%ymm13,%ymm13\nvaddps %ymm4,%ymm2,%ymm6\nvaddps %ymm5,%ymm2,%ymm7\nvaddps %ymm6,%ymm10,%ymm10\n"
"vaddps %ymm7,%ymm14,%ymm14\nvaddps %ymm4,%ymm3,%ymm6\nvaddps %ymm5,%ymm3,%ymm7\nvaddps %ymm6,%ymm11,%ymm11\nvaddps %ymm7,%ymm15,%ymm15\n"
"tdunit 272,12288,vfmadd231ps\ntdunit 276,12800,vfmadd231ps\ntdunit 280,13312,vfmadd231ps\ntdunit 284,13824,vfmadd231ps\ntdunit 400,14336,vfmadd231ps\n"
"tdunit 404,14848,vfmadd231ps\ntdunit 408,15360,vfmadd231ps\ntdunit 412,15872,vfmadd231ps\nvaddps 256(%r10),%ymm8,%ymm8\nvaddps 288(%r10),%ymm9,%ymm9\n"
"vaddps 320(%r10),%ymm10,%ymm10\nvaddps 352(%r10),%ymm11,%ymm11\nvaddps 384(%r10),%ymm12,%ymm12\nvaddps 416(%r10),%ymm13,%ymm13\nvaddps 448(%r10),%ymm14,%ymm14\n"
"vaddps 480(%r10),%ymm15,%ymm15\n\\st %ymm8,0(%rdx)\n\\st %ymm9,32(%rdx)\n\\st %ymm10,64(%rdx)\n\\st %ymm11,96(%rdx)\n"
"\\st %ymm12,512(%rdx)\n\\st %ymm13,544(%rdx)\n\\st %ymm14,576(%rdx)\n\\st %ymm15,608(%rdx)\nadd $1024,%rdi\n"
"add $1024,%rdx\nadd $24,%rcx\ndec %r9d\njnz 1b\nvzeroupper\n"
"ret\n.size \\nm,.-\\nm\n.endm\ntdbody td128nt,vmovntps\ntdbody td128rg,vmovups\n"
".purgem tdbody\n"
);
extern void td128nt(const float*,float*,float*,const float*,const float*);
extern void td128rg(const float*,float*,float*,const float*,const float*);
__asm__(".purgem tdunit\n");
#define WIDTH 32
/* All scales share the same decision. Error is charged against the
   measured product of actual peak magnitudes. At extreme exponents the
   unscaled squared norms could overflow or suffer too much FTZ loss. */
static __attribute__((noinline,hot)) int narrow(const float *A,const float *B,float *C){
 _Alignas(64) float q[384],col[3*WIDTH],buf[128*WIDTH+128];
 Bound a=rows(A,q);
 if(!(a.peak>=0x1p-40f && a.peak<=0x1p55f))return 0;
 for(int j=0;j<128;j+=WIDTH){
  Bound b=cols(B+j,buf,col);
  if(!(b.peak>=0x1p-40f && b.peak<=0x1p55f &&
      (double)a.w+b.w<3340.0*(double)a.peak*b.peak))return 0;
  if(((uintptr_t)C&63)==0)td128nt(A,buf,C+j,q,col);
  else td128rg(A,buf,C+j,q,col);
 }
 return 1;
}
#pragma GCC pop_options
#endif
void challenge_gemm(const float *A,const float *B,float *C,int M,int N,int K){
#if defined(__x86_64__) && defined(__AVX2__) && defined(__ELF__) && defined(__FMA__)
 if(M==128 && N==128 && K==128 && (_mm_getcsr()&0x7f80u)==0x1f80u){
  int ok=narrow(A,B,C);
  if(((uintptr_t)C&63)==0)_mm_sfence();
  if(ok)return;
 }
#endif
 if(M>0 && N>0)wide128(A,B,C,M,N,K);
}
