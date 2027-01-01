/* MIT. Terry-Ding. N128. Uniform 4x16, 9 pairs per 32 K.
 * One correction set per 32, four independent sections, balanced merge.
 * The complete weighted-energy tests bound all partials against actual
 * input peak products at any ordinary scale. Extra-wide computation on
 * true numerical risk. Complementary diagonal lanes use exact index
 * exchange. Based on our #29915, sprint29 arithmetic study and lab/leaf.
 * Weighted-prefix method from the General and N64 work, extended here
 * to all packing and computation rows with common projections.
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
#define NFIRST 0
#define PAIR 35.0f
#define EARLY 25.0f
#define LATE 13.0f
#define FIRST 25.0f
/* The scalar exchanges complement the B lane blends exactly.
   Every adjacent pair contributes twice in the following vector,
   so reduce only lanes 0,2,4,6. */
AI V swap(V x){return _mm256_permute_ps(x,0xb1);}
AI float adj4(V x){
 S h=_mm_add_ps(_mm256_castps256_ps128(x),_mm256_extractf128_ps(x,1));
 return _mm_cvtss_f32(_mm_add_ss(h,_mm_movehl_ps(h,h)));
}
AI float lane0(V x){return _mm_cvtss_f32(_mm256_castps256_ps128(x));}
#define VV _mm256_set1_ps
static __attribute__((hot,noinline)) Bound rows(const float *A,float *q){
 V peak=V0;
 float H=0;
 const V ew=_mm256_setr_ps(FIRST,FIRST,EARLY,EARLY,EARLY,EARLY,EARLY,EARLY);
 const V lw=_mm256_setr_ps(PAIR,PAIR,LATE,LATE,LATE,LATE,LATE,LATE);
 _Pragma("GCC unroll 1")
 for(int i=0;i<128;i++){
  V pp=V0,pe=V0,pl=V0;
  _Pragma("GCC unroll 1")
  for(int t=0;t<4;t++){
   const float *p=A+128*i+32*t;
   V x=LD(p),y=LD(p+8),z=LD(p+16),s=LD(p+24);
   peak=MX(peak,MX(p2(x,y),p2(z,s)));
   pp=FMA(z,z,FMA(x,x,pp)); pe=FMA(y,y,pe); pl=FMA(s,s,pl);
   V pq=FMA(z,swap(z),MUL(x,swap(x)));
   V extra=MUL(s,swap(s));
   if(NFIRST)extra=FMA(y,swap(y),extra);
   q[4*i+t]=-(adj4(pq)+lane0(extra));
  }
  V weighted=FMA(pp,VV(PAIR),FMA(pe,ew,MUL(pl,lw)));
  H=bigger(H,s8(weighted));
 }
 return (Bound){top(peak),H};
}
/* A shared fixed permutation across columns. Each projected row/column
   has eight primary pairs, then one or two extra pairs. The two raw
   energies are deliberately kept separate from the rounded products. */
#define XY(K,FLIP,UPDATE) do{                   \
 V x=LD(p+128*(K)),y=LD(p+128*((K)+1));       \
 peak=MX(peak,p2(x,y));                        \
 ST(out+16*(K),FLIP?_mm256_blend_ps(x,y,170):x); \
 ST(out+16*((K)+1),FLIP?_mm256_blend_ps(y,x,170):y); \
 UPDATE;                                       \
}while(0)
#define PR(K,F,W) XY(K,F,l=FMA(x,x,l);r=FMA(y,y,r);W)
#define DD(K,W) XY(K,0,W=FMA(x,x,FMA(y,y,W)))
#define SLICE(K,Q,E) do{                        \
 V t0,t1;                                       \
 PR(K,1,t0=MUL(x,y));                           \
 PR((K)+2,NFIRST,t0=FMA(x,y,t0));               \
 PR((K)+4,0,t1=MUL(x,y));                       \
 PR((K)+6,0,t1=FMA(x,y,t1));                    \
 Q=ADD(t0,t1);                                  \
 if((K)||NFIRST){PR((K)+8,0,extra=(K)&&NFIRST?FMA(x,y,extra):MUL(x,y));} \
 else{DD((K)+8,E);}                             \
 DD((K)+10,E); DD((K)+12,E); DD((K)+14,E);      \
}while(0)
static __attribute__((hot,noinline)) Bound cols(const float *B,float *pack,float *col){
 V peak=V0,H=V0;
 _Pragma("GCC unroll 1")
 for(int j=0;j<16;j+=8){
  V e=V0,f=V0,l=V0,r=V0;
  _Pragma("GCC unroll 1")
  for(int t=0;t<4;t++){
   const float *p=B+j+t*4096;
   float *out=pack+j+t*512;
   V q0,q1,extra=V0;
   SLICE(0,q0,e);
   SLICE(16,q1,f);
   ST(col+j+16*t,_mm256_sub_ps(V0,ADD(ADD(q0,q1),extra)));
  }
  V w=FMA(ADD(l,r),VV(PAIR),FMA(e,VV(EARLY),MUL(f,VV(LATE))));
  H=MX(H,w);
 }
 return (Bound){top(peak),top(H)};
}
__asm__(
".text\n.macro tdbody nm,st\n.p2align 6\n.globl \\nm\n.hidden \\nm\n"
".type \\nm,%function\n\\nm:\nmov $32,%r9d\nlea 8192(%rsi),%r10\n.p2align 5\n"
"1:\nxor %eax,%eax\n2:\nvmovaps 0(%r8),%ymm0\nvmovaps 32(%r8),%ymm1\n"
"vbroadcastss 0(%rcx,%rax,4),%ymm2\nvaddps %ymm0,%ymm2,%ymm8\nvaddps %ymm1,%ymm2,%ymm9\nvbroadcastss 16(%rcx,%rax,4),%ymm3\nvaddps %ymm0,%ymm3,%ymm10\n"
"vaddps %ymm1,%ymm3,%ymm11\nvbroadcastss 32(%rcx,%rax,4),%ymm2\nvaddps %ymm0,%ymm2,%ymm12\nvaddps %ymm1,%ymm2,%ymm13\nvbroadcastss 48(%rcx,%rax,4),%ymm3\n"
"vaddps %ymm0,%ymm3,%ymm14\nvaddps %ymm1,%ymm3,%ymm15\nvmovaps 256(%rsi),%ymm0\nvmovaps 320(%rsi),%ymm1\nvmovaps 288(%rsi),%ymm2\n"
"vmovaps 352(%rsi),%ymm3\nvbroadcastss 16(%rdi),%ymm4\nvbroadcastss 20(%rdi),%ymm5\nvaddps %ymm1,%ymm4,%ymm6\nvaddps %ymm0,%ymm5,%ymm7\n"
"vfmadd231ps %ymm6,%ymm7,%ymm8\nvaddps %ymm3,%ymm4,%ymm6\nvaddps %ymm2,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm9\nvbroadcastss 528(%rdi),%ymm4\n"
"vbroadcastss 532(%rdi),%ymm5\nvaddps %ymm1,%ymm4,%ymm6\nvaddps %ymm0,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm10\nvaddps %ymm3,%ymm4,%ymm6\n"
"vaddps %ymm2,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm11\nvbroadcastss 1040(%rdi),%ymm4\nvbroadcastss 1044(%rdi),%ymm5\nvaddps %ymm1,%ymm4,%ymm6\n"
"vaddps %ymm0,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm12\nvaddps %ymm3,%ymm4,%ymm6\nvaddps %ymm2,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm13\n"
"vbroadcastss 1552(%rdi),%ymm4\nvbroadcastss 1556(%rdi),%ymm5\nvaddps %ymm1,%ymm4,%ymm6\nvaddps %ymm0,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm14\n"
"vaddps %ymm3,%ymm4,%ymm6\nvaddps %ymm2,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm15\nvmovaps 640(%rsi),%ymm0\nvmovaps 672(%rsi),%ymm1\n"
"vbroadcastss 40(%rdi),%ymm2\nvfmadd231ps %ymm0,%ymm2,%ymm8\nvfmadd231ps %ymm1,%ymm2,%ymm9\nvbroadcastss 552(%rdi),%ymm3\nvfmadd231ps %ymm0,%ymm3,%ymm10\n"
"vfmadd231ps %ymm1,%ymm3,%ymm11\nvbroadcastss 1064(%rdi),%ymm4\nvfmadd231ps %ymm0,%ymm4,%ymm12\nvfmadd231ps %ymm1,%ymm4,%ymm13\nvbroadcastss 1576(%rdi),%ymm5\n"
"vfmadd231ps %ymm0,%ymm5,%ymm14\nvfmadd231ps %ymm1,%ymm5,%ymm15\nvmovaps 0(%rsi),%ymm0\nvmovaps 64(%rsi),%ymm1\nvmovaps 32(%rsi),%ymm2\n"
"vmovaps 96(%rsi),%ymm3\nvbroadcastsd 0(%rdi),%ymm4\nvpermilps $177,%ymm4,%ymm5\nvaddps %ymm1,%ymm4,%ymm6\nvaddps %ymm0,%ymm5,%ymm7\n"
"vfmadd231ps %ymm6,%ymm7,%ymm8\nvaddps %ymm3,%ymm4,%ymm6\nvaddps %ymm2,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm9\nvbroadcastsd 512(%rdi),%ymm4\n"
"vpermilps $177,%ymm4,%ymm5\nvaddps %ymm1,%ymm4,%ymm6\nvaddps %ymm0,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm10\nvaddps %ymm3,%ymm4,%ymm6\n"
"vaddps %ymm2,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm11\nvbroadcastsd 1024(%rdi),%ymm4\nvpermilps $177,%ymm4,%ymm5\nvaddps %ymm1,%ymm4,%ymm6\n"
"vaddps %ymm0,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm12\nvaddps %ymm3,%ymm4,%ymm6\nvaddps %ymm2,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm13\n"
"vbroadcastsd 1536(%rdi),%ymm4\nvpermilps $177,%ymm4,%ymm5\nvaddps %ymm1,%ymm4,%ymm6\nvaddps %ymm0,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm14\n"
"vaddps %ymm3,%ymm4,%ymm6\nvaddps %ymm2,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm15\nvmovaps 704(%rsi),%ymm0\nvmovaps 736(%rsi),%ymm1\n"
"vbroadcastss 44(%rdi),%ymm2\nvfmadd231ps %ymm0,%ymm2,%ymm8\nvfmadd231ps %ymm1,%ymm2,%ymm9\nvbroadcastss 556(%rdi),%ymm3\nvfmadd231ps %ymm0,%ymm3,%ymm10\n"
"vfmadd231ps %ymm1,%ymm3,%ymm11\nvbroadcastss 1068(%rdi),%ymm4\nvfmadd231ps %ymm0,%ymm4,%ymm12\nvfmadd231ps %ymm1,%ymm4,%ymm13\nvbroadcastss 1580(%rdi),%ymm5\n"
"vfmadd231ps %ymm0,%ymm5,%ymm14\nvfmadd231ps %ymm1,%ymm5,%ymm15\nvmovaps 384(%rsi),%ymm0\nvmovaps 448(%rsi),%ymm1\nvmovaps 416(%rsi),%ymm2\n"
"vmovaps 480(%rsi),%ymm3\nvbroadcastss 24(%rdi),%ymm4\nvbroadcastss 28(%rdi),%ymm5\nvaddps %ymm1,%ymm4,%ymm6\nvaddps %ymm0,%ymm5,%ymm7\n"
"vfmadd231ps %ymm6,%ymm7,%ymm8\nvaddps %ymm3,%ymm4,%ymm6\nvaddps %ymm2,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm9\nvbroadcastss 536(%rdi),%ymm4\n"
"vbroadcastss 540(%rdi),%ymm5\nvaddps %ymm1,%ymm4,%ymm6\nvaddps %ymm0,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm10\nvaddps %ymm3,%ymm4,%ymm6\n"
"vaddps %ymm2,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm11\nvbroadcastss 1048(%rdi),%ymm4\nvbroadcastss 1052(%rdi),%ymm5\nvaddps %ymm1,%ymm4,%ymm6\n"
"vaddps %ymm0,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm12\nvaddps %ymm3,%ymm4,%ymm6\nvaddps %ymm2,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm13\n"
"vbroadcastss 1560(%rdi),%ymm4\nvbroadcastss 1564(%rdi),%ymm5\nvaddps %ymm1,%ymm4,%ymm6\nvaddps %ymm0,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm14\n"
"vaddps %ymm3,%ymm4,%ymm6\nvaddps %ymm2,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm15\nvmovaps 768(%rsi),%ymm0\nvmovaps 800(%rsi),%ymm1\n"
"vbroadcastss 48(%rdi),%ymm2\nvfmadd231ps %ymm0,%ymm2,%ymm8\nvfmadd231ps %ymm1,%ymm2,%ymm9\nvbroadcastss 560(%rdi),%ymm3\nvfmadd231ps %ymm0,%ymm3,%ymm10\n"
"vfmadd231ps %ymm1,%ymm3,%ymm11\nvbroadcastss 1072(%rdi),%ymm4\nvfmadd231ps %ymm0,%ymm4,%ymm12\nvfmadd231ps %ymm1,%ymm4,%ymm13\nvbroadcastss 1584(%rdi),%ymm5\n"
"vfmadd231ps %ymm0,%ymm5,%ymm14\nvfmadd231ps %ymm1,%ymm5,%ymm15\nvmovaps 832(%rsi),%ymm0\nvmovaps 864(%rsi),%ymm1\nvbroadcastss 52(%rdi),%ymm2\n"
"vfmadd231ps %ymm0,%ymm2,%ymm8\nvfmadd231ps %ymm1,%ymm2,%ymm9\nvbroadcastss 564(%rdi),%ymm3\nvfmadd231ps %ymm0,%ymm3,%ymm10\nvfmadd231ps %ymm1,%ymm3,%ymm11\n"
"vbroadcastss 1076(%rdi),%ymm4\nvfmadd231ps %ymm0,%ymm4,%ymm12\nvfmadd231ps %ymm1,%ymm4,%ymm13\nvbroadcastss 1588(%rdi),%ymm5\nvfmadd231ps %ymm0,%ymm5,%ymm14\n"
"vfmadd231ps %ymm1,%ymm5,%ymm15\nvmovaps 128(%rsi),%ymm0\nvmovaps 192(%rsi),%ymm1\nvmovaps 160(%rsi),%ymm2\nvmovaps 224(%rsi),%ymm3\n"
"vbroadcastss 8(%rdi),%ymm4\nvbroadcastss 12(%rdi),%ymm5\nvaddps %ymm1,%ymm4,%ymm6\nvaddps %ymm0,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm8\n"
"vaddps %ymm3,%ymm4,%ymm6\nvaddps %ymm2,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm9\nvbroadcastss 520(%rdi),%ymm4\nvbroadcastss 524(%rdi),%ymm5\n"
"vaddps %ymm1,%ymm4,%ymm6\nvaddps %ymm0,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm10\nvaddps %ymm3,%ymm4,%ymm6\nvaddps %ymm2,%ymm5,%ymm7\n"
"vfmadd231ps %ymm6,%ymm7,%ymm11\nvbroadcastss 1032(%rdi),%ymm4\nvbroadcastss 1036(%rdi),%ymm5\nvaddps %ymm1,%ymm4,%ymm6\nvaddps %ymm0,%ymm5,%ymm7\n"
"vfmadd231ps %ymm6,%ymm7,%ymm12\nvaddps %ymm3,%ymm4,%ymm6\nvaddps %ymm2,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm13\nvbroadcastss 1544(%rdi),%ymm4\n"
"vbroadcastss 1548(%rdi),%ymm5\nvaddps %ymm1,%ymm4,%ymm6\nvaddps %ymm0,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm14\nvaddps %ymm3,%ymm4,%ymm6\n"
"vaddps %ymm2,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm15\nvmovaps 896(%rsi),%ymm0\nvmovaps 928(%rsi),%ymm1\nvbroadcastss 56(%rdi),%ymm2\n"
"vfmadd231ps %ymm0,%ymm2,%ymm8\nvfmadd231ps %ymm1,%ymm2,%ymm9\nvbroadcastss 568(%rdi),%ymm3\nvfmadd231ps %ymm0,%ymm3,%ymm10\nvfmadd231ps %ymm1,%ymm3,%ymm11\n"
"vbroadcastss 1080(%rdi),%ymm4\nvfmadd231ps %ymm0,%ymm4,%ymm12\nvfmadd231ps %ymm1,%ymm4,%ymm13\nvbroadcastss 1592(%rdi),%ymm5\nvfmadd231ps %ymm0,%ymm5,%ymm14\n"
"vfmadd231ps %ymm1,%ymm5,%ymm15\nvmovaps 512(%rsi),%ymm0\nvmovaps 544(%rsi),%ymm1\nvbroadcastss 32(%rdi),%ymm2\nvfmadd231ps %ymm0,%ymm2,%ymm8\n"
"vfmadd231ps %ymm1,%ymm2,%ymm9\nvbroadcastss 544(%rdi),%ymm3\nvfmadd231ps %ymm0,%ymm3,%ymm10\nvfmadd231ps %ymm1,%ymm3,%ymm11\nvbroadcastss 1056(%rdi),%ymm4\n"
"vfmadd231ps %ymm0,%ymm4,%ymm12\nvfmadd231ps %ymm1,%ymm4,%ymm13\nvbroadcastss 1568(%rdi),%ymm5\nvfmadd231ps %ymm0,%ymm5,%ymm14\nvfmadd231ps %ymm1,%ymm5,%ymm15\n"
"vmovaps 576(%rsi),%ymm0\nvmovaps 608(%rsi),%ymm1\nvbroadcastss 36(%rdi),%ymm2\nvfmadd231ps %ymm0,%ymm2,%ymm8\nvfmadd231ps %ymm1,%ymm2,%ymm9\n"
"vbroadcastss 548(%rdi),%ymm3\nvfmadd231ps %ymm0,%ymm3,%ymm10\nvfmadd231ps %ymm1,%ymm3,%ymm11\nvbroadcastss 1060(%rdi),%ymm4\nvfmadd231ps %ymm0,%ymm4,%ymm12\n"
"vfmadd231ps %ymm1,%ymm4,%ymm13\nvbroadcastss 1572(%rdi),%ymm5\nvfmadd231ps %ymm0,%ymm5,%ymm14\nvfmadd231ps %ymm1,%ymm5,%ymm15\nvmovaps 960(%rsi),%ymm0\n"
"vmovaps 992(%rsi),%ymm1\nvbroadcastss 60(%rdi),%ymm2\nvfmadd231ps %ymm0,%ymm2,%ymm8\nvfmadd231ps %ymm1,%ymm2,%ymm9\nvbroadcastss 572(%rdi),%ymm3\n"
"vfmadd231ps %ymm0,%ymm3,%ymm10\nvfmadd231ps %ymm1,%ymm3,%ymm11\nvbroadcastss 1084(%rdi),%ymm4\nvfmadd231ps %ymm0,%ymm4,%ymm12\nvfmadd231ps %ymm1,%ymm4,%ymm13\n"
"vbroadcastss 1596(%rdi),%ymm5\nvfmadd231ps %ymm0,%ymm5,%ymm14\nvfmadd231ps %ymm1,%ymm5,%ymm15\nvmovaps 1280(%rsi),%ymm0\nvmovaps 1344(%rsi),%ymm1\n"
"vmovaps 1312(%rsi),%ymm2\nvmovaps 1376(%rsi),%ymm3\nvbroadcastss 80(%rdi),%ymm4\nvbroadcastss 84(%rdi),%ymm5\nvaddps %ymm1,%ymm4,%ymm6\n"
"vaddps %ymm0,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm8\nvaddps %ymm3,%ymm4,%ymm6\nvaddps %ymm2,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm9\n"
"vbroadcastss 592(%rdi),%ymm4\nvbroadcastss 596(%rdi),%ymm5\nvaddps %ymm1,%ymm4,%ymm6\nvaddps %ymm0,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm10\n"
"vaddps %ymm3,%ymm4,%ymm6\nvaddps %ymm2,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm11\nvbroadcastss 1104(%rdi),%ymm4\nvbroadcastss 1108(%rdi),%ymm5\n"
"vaddps %ymm1,%ymm4,%ymm6\nvaddps %ymm0,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm12\nvaddps %ymm3,%ymm4,%ymm6\nvaddps %ymm2,%ymm5,%ymm7\n"
"vfmadd231ps %ymm6,%ymm7,%ymm13\nvbroadcastss 1616(%rdi),%ymm4\nvbroadcastss 1620(%rdi),%ymm5\nvaddps %ymm1,%ymm4,%ymm6\nvaddps %ymm0,%ymm5,%ymm7\n"
"vfmadd231ps %ymm6,%ymm7,%ymm14\nvaddps %ymm3,%ymm4,%ymm6\nvaddps %ymm2,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm15\nvmovaps 1664(%rsi),%ymm0\n"
"vmovaps 1696(%rsi),%ymm1\nvbroadcastss 104(%rdi),%ymm2\nvfmadd231ps %ymm0,%ymm2,%ymm8\nvfmadd231ps %ymm1,%ymm2,%ymm9\nvbroadcastss 616(%rdi),%ymm3\n"
"vfmadd231ps %ymm0,%ymm3,%ymm10\nvfmadd231ps %ymm1,%ymm3,%ymm11\nvbroadcastss 1128(%rdi),%ymm4\nvfmadd231ps %ymm0,%ymm4,%ymm12\nvfmadd231ps %ymm1,%ymm4,%ymm13\n"
"vbroadcastss 1640(%rdi),%ymm5\nvfmadd231ps %ymm0,%ymm5,%ymm14\nvfmadd231ps %ymm1,%ymm5,%ymm15\nvmovaps 1024(%rsi),%ymm0\nvmovaps 1088(%rsi),%ymm1\n"
"vmovaps 1056(%rsi),%ymm2\nvmovaps 1120(%rsi),%ymm3\nvbroadcastsd 64(%rdi),%ymm4\nvpermilps $177,%ymm4,%ymm5\nvaddps %ymm1,%ymm4,%ymm6\n"
"vaddps %ymm0,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm8\nvaddps %ymm3,%ymm4,%ymm6\nvaddps %ymm2,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm9\n"
"vbroadcastsd 576(%rdi),%ymm4\nvpermilps $177,%ymm4,%ymm5\nvaddps %ymm1,%ymm4,%ymm6\nvaddps %ymm0,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm10\n"
"vaddps %ymm3,%ymm4,%ymm6\nvaddps %ymm2,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm11\nvbroadcastsd 1088(%rdi),%ymm4\nvpermilps $177,%ymm4,%ymm5\n"
"vaddps %ymm1,%ymm4,%ymm6\nvaddps %ymm0,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm12\nvaddps %ymm3,%ymm4,%ymm6\nvaddps %ymm2,%ymm5,%ymm7\n"
"vfmadd231ps %ymm6,%ymm7,%ymm13\nvbroadcastsd 1600(%rdi),%ymm4\nvpermilps $177,%ymm4,%ymm5\nvaddps %ymm1,%ymm4,%ymm6\nvaddps %ymm0,%ymm5,%ymm7\n"
"vfmadd231ps %ymm6,%ymm7,%ymm14\nvaddps %ymm3,%ymm4,%ymm6\nvaddps %ymm2,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm15\nvmovaps 1728(%rsi),%ymm0\n"
"vmovaps 1760(%rsi),%ymm1\nvbroadcastss 108(%rdi),%ymm2\nvfmadd231ps %ymm0,%ymm2,%ymm8\nvfmadd231ps %ymm1,%ymm2,%ymm9\nvbroadcastss 620(%rdi),%ymm3\n"
"vfmadd231ps %ymm0,%ymm3,%ymm10\nvfmadd231ps %ymm1,%ymm3,%ymm11\nvbroadcastss 1132(%rdi),%ymm4\nvfmadd231ps %ymm0,%ymm4,%ymm12\nvfmadd231ps %ymm1,%ymm4,%ymm13\n"
"vbroadcastss 1644(%rdi),%ymm5\nvfmadd231ps %ymm0,%ymm5,%ymm14\nvfmadd231ps %ymm1,%ymm5,%ymm15\nvmovaps 1408(%rsi),%ymm0\nvmovaps 1472(%rsi),%ymm1\n"
"vmovaps 1440(%rsi),%ymm2\nvmovaps 1504(%rsi),%ymm3\nvbroadcastss 88(%rdi),%ymm4\nvbroadcastss 92(%rdi),%ymm5\nvaddps %ymm1,%ymm4,%ymm6\n"
"vaddps %ymm0,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm8\nvaddps %ymm3,%ymm4,%ymm6\nvaddps %ymm2,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm9\n"
"vbroadcastss 600(%rdi),%ymm4\nvbroadcastss 604(%rdi),%ymm5\nvaddps %ymm1,%ymm4,%ymm6\nvaddps %ymm0,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm10\n"
"vaddps %ymm3,%ymm4,%ymm6\nvaddps %ymm2,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm11\nvbroadcastss 1112(%rdi),%ymm4\nvbroadcastss 1116(%rdi),%ymm5\n"
"vaddps %ymm1,%ymm4,%ymm6\nvaddps %ymm0,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm12\nvaddps %ymm3,%ymm4,%ymm6\nvaddps %ymm2,%ymm5,%ymm7\n"
"vfmadd231ps %ymm6,%ymm7,%ymm13\nvbroadcastss 1624(%rdi),%ymm4\nvbroadcastss 1628(%rdi),%ymm5\nvaddps %ymm1,%ymm4,%ymm6\nvaddps %ymm0,%ymm5,%ymm7\n"
"vfmadd231ps %ymm6,%ymm7,%ymm14\nvaddps %ymm3,%ymm4,%ymm6\nvaddps %ymm2,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm15\nvmovaps 1792(%rsi),%ymm0\n"
"vmovaps 1824(%rsi),%ymm1\nvbroadcastss 112(%rdi),%ymm2\nvfmadd231ps %ymm0,%ymm2,%ymm8\nvfmadd231ps %ymm1,%ymm2,%ymm9\nvbroadcastss 624(%rdi),%ymm3\n"
"vfmadd231ps %ymm0,%ymm3,%ymm10\nvfmadd231ps %ymm1,%ymm3,%ymm11\nvbroadcastss 1136(%rdi),%ymm4\nvfmadd231ps %ymm0,%ymm4,%ymm12\nvfmadd231ps %ymm1,%ymm4,%ymm13\n"
"vbroadcastss 1648(%rdi),%ymm5\nvfmadd231ps %ymm0,%ymm5,%ymm14\nvfmadd231ps %ymm1,%ymm5,%ymm15\nvmovaps 1856(%rsi),%ymm0\nvmovaps 1888(%rsi),%ymm1\n"
"vbroadcastss 116(%rdi),%ymm2\nvfmadd231ps %ymm0,%ymm2,%ymm8\nvfmadd231ps %ymm1,%ymm2,%ymm9\nvbroadcastss 628(%rdi),%ymm3\nvfmadd231ps %ymm0,%ymm3,%ymm10\n"
"vfmadd231ps %ymm1,%ymm3,%ymm11\nvbroadcastss 1140(%rdi),%ymm4\nvfmadd231ps %ymm0,%ymm4,%ymm12\nvfmadd231ps %ymm1,%ymm4,%ymm13\nvbroadcastss 1652(%rdi),%ymm5\n"
"vfmadd231ps %ymm0,%ymm5,%ymm14\nvfmadd231ps %ymm1,%ymm5,%ymm15\nvmovaps 1152(%rsi),%ymm0\nvmovaps 1216(%rsi),%ymm1\nvmovaps 1184(%rsi),%ymm2\n"
"vmovaps 1248(%rsi),%ymm3\nvbroadcastss 72(%rdi),%ymm4\nvbroadcastss 76(%rdi),%ymm5\nvaddps %ymm1,%ymm4,%ymm6\nvaddps %ymm0,%ymm5,%ymm7\n"
"vfmadd231ps %ymm6,%ymm7,%ymm8\nvaddps %ymm3,%ymm4,%ymm6\nvaddps %ymm2,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm9\nvbroadcastss 584(%rdi),%ymm4\n"
"vbroadcastss 588(%rdi),%ymm5\nvaddps %ymm1,%ymm4,%ymm6\nvaddps %ymm0,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm10\nvaddps %ymm3,%ymm4,%ymm6\n"
"vaddps %ymm2,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm11\nvbroadcastss 1096(%rdi),%ymm4\nvbroadcastss 1100(%rdi),%ymm5\nvaddps %ymm1,%ymm4,%ymm6\n"
"vaddps %ymm0,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm12\nvaddps %ymm3,%ymm4,%ymm6\nvaddps %ymm2,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm13\n"
"vbroadcastss 1608(%rdi),%ymm4\nvbroadcastss 1612(%rdi),%ymm5\nvaddps %ymm1,%ymm4,%ymm6\nvaddps %ymm0,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm14\n"
"vaddps %ymm3,%ymm4,%ymm6\nvaddps %ymm2,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm15\nvmovaps 1920(%rsi),%ymm0\nvmovaps 1952(%rsi),%ymm1\n"
"vbroadcastss 120(%rdi),%ymm2\nvfmadd231ps %ymm0,%ymm2,%ymm8\nvfmadd231ps %ymm1,%ymm2,%ymm9\nvbroadcastss 632(%rdi),%ymm3\nvfmadd231ps %ymm0,%ymm3,%ymm10\n"
"vfmadd231ps %ymm1,%ymm3,%ymm11\nvbroadcastss 1144(%rdi),%ymm4\nvfmadd231ps %ymm0,%ymm4,%ymm12\nvfmadd231ps %ymm1,%ymm4,%ymm13\nvbroadcastss 1656(%rdi),%ymm5\n"
"vfmadd231ps %ymm0,%ymm5,%ymm14\nvfmadd231ps %ymm1,%ymm5,%ymm15\nvmovaps 1536(%rsi),%ymm0\nvmovaps 1600(%rsi),%ymm1\nvmovaps 1568(%rsi),%ymm2\n"
"vmovaps 1632(%rsi),%ymm3\nvbroadcastss 96(%rdi),%ymm4\nvbroadcastss 100(%rdi),%ymm5\nvaddps %ymm1,%ymm4,%ymm6\nvaddps %ymm0,%ymm5,%ymm7\n"
"vfmadd231ps %ymm6,%ymm7,%ymm8\nvaddps %ymm3,%ymm4,%ymm6\nvaddps %ymm2,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm9\nvbroadcastss 608(%rdi),%ymm4\n"
"vbroadcastss 612(%rdi),%ymm5\nvaddps %ymm1,%ymm4,%ymm6\nvaddps %ymm0,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm10\nvaddps %ymm3,%ymm4,%ymm6\n"
"vaddps %ymm2,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm11\nvbroadcastss 1120(%rdi),%ymm4\nvbroadcastss 1124(%rdi),%ymm5\nvaddps %ymm1,%ymm4,%ymm6\n"
"vaddps %ymm0,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm12\nvaddps %ymm3,%ymm4,%ymm6\nvaddps %ymm2,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm13\n"
"vbroadcastss 1632(%rdi),%ymm4\nvbroadcastss 1636(%rdi),%ymm5\nvaddps %ymm1,%ymm4,%ymm6\nvaddps %ymm0,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm14\n"
"vaddps %ymm3,%ymm4,%ymm6\nvaddps %ymm2,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm15\nvmovaps 1984(%rsi),%ymm0\nvmovaps 2016(%rsi),%ymm1\n"
"vbroadcastss 124(%rdi),%ymm2\nvfmadd231ps %ymm0,%ymm2,%ymm8\nvfmadd231ps %ymm1,%ymm2,%ymm9\nvbroadcastss 636(%rdi),%ymm3\nvfmadd231ps %ymm0,%ymm3,%ymm10\n"
"vfmadd231ps %ymm1,%ymm3,%ymm11\nvbroadcastss 1148(%rdi),%ymm4\nvfmadd231ps %ymm0,%ymm4,%ymm12\nvfmadd231ps %ymm1,%ymm4,%ymm13\nvbroadcastss 1660(%rdi),%ymm5\n"
"vfmadd231ps %ymm0,%ymm5,%ymm14\nvfmadd231ps %ymm1,%ymm5,%ymm15\nadd $128,%rdi\nadd $2048,%rsi\ntest $1,%eax\n"
"jnz 4f\nvmovaps %ymm8,0(%r10)\nvmovaps %ymm9,32(%r10)\nvmovaps %ymm10,64(%r10)\nvmovaps %ymm11,96(%r10)\n"
"vmovaps %ymm12,128(%r10)\nvmovaps %ymm13,160(%r10)\nvmovaps %ymm14,192(%r10)\nvmovaps %ymm15,224(%r10)\njmp 5f\n"
"4:\nvaddps 0(%r10),%ymm8,%ymm8\nvaddps 32(%r10),%ymm9,%ymm9\nvaddps 64(%r10),%ymm10,%ymm10\nvaddps 96(%r10),%ymm11,%ymm11\n"
"vaddps 128(%r10),%ymm12,%ymm12\nvaddps 160(%r10),%ymm13,%ymm13\nvaddps 192(%r10),%ymm14,%ymm14\nvaddps 224(%r10),%ymm15,%ymm15\ncmp $3,%eax\n"
"je 6f\nvmovaps %ymm8,256(%r10)\nvmovaps %ymm9,288(%r10)\nvmovaps %ymm10,320(%r10)\nvmovaps %ymm11,352(%r10)\n"
"vmovaps %ymm12,384(%r10)\nvmovaps %ymm13,416(%r10)\nvmovaps %ymm14,448(%r10)\nvmovaps %ymm15,480(%r10)\n5:\n"
"add $64,%r8\ninc %eax\njmp 2b\n6:\nvaddps 256(%r10),%ymm8,%ymm8\n"
"vaddps 288(%r10),%ymm9,%ymm9\nvaddps 320(%r10),%ymm10,%ymm10\nvaddps 352(%r10),%ymm11,%ymm11\nvaddps 384(%r10),%ymm12,%ymm12\nvaddps 416(%r10),%ymm13,%ymm13\n"
"vaddps 448(%r10),%ymm14,%ymm14\nvaddps 480(%r10),%ymm15,%ymm15\n\\st %ymm8,0(%rdx)\n\\st %ymm9,32(%rdx)\n\\st %ymm10,512(%rdx)\n"
"\\st %ymm11,544(%rdx)\n\\st %ymm12,1024(%rdx)\n\\st %ymm13,1056(%rdx)\n\\st %ymm14,1536(%rdx)\n\\st %ymm15,1568(%rdx)\n"
"sub $8192,%rsi\nsub $192,%r8\nadd $1536,%rdi\nadd $2048,%rdx\nadd $64,%rcx\n"
"dec %r9d\njnz 1b\nvzeroupper\nret\n.size \\nm,.-\\nm\n"
".endm\ntdbody td128nt,vmovntps\ntdbody td128rg,vmovups\n.purgem tdbody\n"
);
extern void td128nt(const float*,float*,float*,const float*,const float*);
extern void td128rg(const float*,float*,float*,const float*,const float*);
#define WIDTH 16
/* All scales share the same decision. Error is charged against the
   measured product of actual peak magnitudes. At extreme exponents the
   unscaled squared norms could overflow or suffer too much FTZ loss. */
static __attribute__((noinline,hot)) int narrow(const float *A,const float *B,float *C){
 _Alignas(64) float q[512],col[4*WIDTH],buf[128*WIDTH+128];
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
