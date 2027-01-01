/* MIT. Terry-Ding. N128. Two independent K64 contractions.
 * New 3x24 folded row-difference panel and 2x32 raw edge.
 * A panel changes root order between the two K sections.
 * Each signed self projection is injected midway through its group.
 * Bound every prefix forward or backward from the two observed
 * endpoints. A and B weighted norms cover every raw coordinate.
 * New assembly, packing and guard. Based on the General, N64 and
 * N512 row-difference studies and our own #29915 and #41072.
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
/* Each K64 half contains 8 pairs and 16 directs, then 12 pairs
   and 8 directs. Cost vectors follow the actual prefix order. */
_Alignas(64) static const float charge[8][8]={
 {40, 34, 28, 22, 18, 18, 18, 18},
 {40, 34, 28, 22, 18, 18, 18, 18},
 {25, 22, 19, 16, 12, 9, 6, 3},
 {23, 20, 17, 14, 10, 7, 4, 1},
 {17, 17, 17, 17, 17, 17, 19, 23},
 {17, 17, 17, 17, 17, 17, 19, 23},
 {27, 29, 33, 37, 27, 29, 33, 37},
 {2, 4, 7, 9, 13, 15, 18, 20},
};
typedef struct {float w,p,h;} Energy;
#define SUB _mm256_sub_ps
#define SUBXY(X,O) (previous?SUB(X,LD(previous+(O))):(X))
AI Energy measure(const float *a,const float *left,const float *right,
                  float *target,float *q,V *peak){
 V H=V0; float half[2];
 _Pragma("GCC unroll 2")
 for(int t=0;t<2;t++){
  const float *p=a+64*t,*previous=t?right:left;
  V x=LD(p),y=LD(p+8),d=LD(p+16),e=LD(p+24);
  if(target){
   ST(target+64*t,SUBXY(x,0)); ST(target+64*t+8,SUBXY(y,8));
   ST(target+64*t+16,d); ST(target+64*t+24,e);
  }
  V first=MX(p2(x,y),p2(d,e));
  V xy=FMA(x,x,MUL(y,y));
  q[2*t]=-s8(MUL(x,y));
  H=FMA(xy,LD(charge[0]),H);
  H=FMA(MUL(d,d),LD(charge[2]),H);
  H=FMA(MUL(e,e),LD(charge[3]),H);
  V u=LD(p+32),v=LD(p+40),z=LD(p+48),f=LD(p+56);
  if(target){
   ST(target+64*t+32,SUBXY(u,32)); ST(target+64*t+40,SUBXY(v,40));
   ST(target+64*t+48,SUBXY(z,48)); ST(target+64*t+56,f);
  }
  *peak=MX(*peak,MX(first,MX(p2(u,v),p2(z,f))));
  V uv=FMA(u,u,MUL(v,v)),zz=MUL(z,z);
  q[2*t+1]=-(s8(MUL(u,v))+s4(_mm_mul_ps(_mm256_castps256_ps128(z),_mm256_extractf128_ps(z,1))));
  half[t]=s8(ADD(ADD(xy,uv),zz));
  H=FMA(uv,LD(charge[4]),H);
  H=FMA(zz,LD(charge[6]),H);
  H=FMA(MUL(f,f),LD(charge[7]),H);
 }
 return (Energy){s8(H),half[0],half[1]};
}
static __attribute__((noinline,hot)) float basis(const float *A,float *ap,float *q){
 V peak=V0;
 _Pragma("GCC unroll 1")
 for(int i=0;i<126;i+=3){
  const float *a=A+128*i; float *p=ap+128*i,*s=q+5*i;
  Energy x=measure(a,0,a+192,p,s,&peak);
  Energy y=measure(a+128,a,a+320,p+128,s+5,&peak);
  Energy z=measure(a+256,a+128,0,p+256,s+10,&peak);
  s[4]=(x.w+4*x.p+12*x.h+5.25f*y.h+3.5f*z.h)*(1.f/44);
  s[9]=(y.w+7.25f*(y.p+y.h)+3*(x.p+z.h))*(1.f/44);
  s[14]=(z.w+12*z.p+5.25f*y.p+3.5f*x.p+4*z.h)*(1.f/44);
 }
 _Pragma("GCC unroll 1")
 for(int i=126;i<128;i++){
  Energy x=measure(A+128*i,0,0,0,q+5*i,&peak);
  q[5*i+4]=(x.w+4*(x.p+x.h))*(1.f/44);
 }
 return top(peak);
}
#define RAW(K,X) V X=LD(b+128*(K)); ST(dst+8*(K),X)
#define COLPAIR(K,L,T,W,Q,R) do{              \
 RAW(K,x); RAW(L,y);                          \
 peak=MX(peak,p2(x,y));                       \
 V sq=FMA(x,x,MUL(y,y));                      \
 T=ADD(T,sq); H=FMA(sq,_mm256_set1_ps(W),H);  \
 Q=(R)?FMA(x,y,Q):MUL(x,y);                   \
}while(0)
#define COLDIR(K,W) do{                       \
 RAW(K,x); peak=MX(peak,mag(x));              \
 D=FMA(MUL(x,x),_mm256_set1_ps(W),D);         \
}while(0)
static __attribute__((noinline,hot)) float panels(const float *B,float *bp,float *q){
 V peak=V0;
 _Pragma("GCC unroll 1")
 for(int j=0;j<16;j++){
  const float *b=B+8*j; float *dst=bp+1024*j,*c=q+40*j;
  V H=V0,D=V0,E0=V0,E1=V0;
  { V x0,x1,x2,x3,q8;
   COLDIR(16,25);
   COLPAIR(0,8,E0,40,x0,0);
   COLDIR(24,23);
   COLDIR(17,22);
   COLPAIR(1,9,E0,34,x0,1);
   COLDIR(25,20);
   COLDIR(18,19);
   COLPAIR(2,10,E0,28,x1,0);
   COLDIR(26,17);
   COLDIR(19,16);
   COLPAIR(3,11,E0,22,x1,1);
   COLDIR(27,14);
   COLDIR(20,12);
   COLPAIR(4,12,E0,18,x2,0);
   COLDIR(28,10);
   COLDIR(21,9);
   COLPAIR(5,13,E0,18,x2,1);
   COLDIR(29,7);
   COLDIR(22,6);
   COLPAIR(6,14,E0,18,x3,0);
   COLDIR(30,4);
   COLDIR(23,3);
   COLPAIR(7,15,E0,18,x3,1);
   q8=ADD(ADD(x0,x1),ADD(x2,x3));
   COLDIR(31,1);
   ST(c+0,SUB(V0,q8)); }
  { V x0,x1,x2,x3,q8;
   COLPAIR(32,40,E0,17,x0,0);
   COLDIR(56,2);
   COLPAIR(33,41,E0,17,x0,1);
   COLDIR(57,4);
   COLPAIR(34,42,E0,17,x1,0);
   COLPAIR(35,43,E0,17,x1,1);
   COLDIR(58,7);
   COLPAIR(36,44,E0,17,x2,0);
   COLDIR(59,9);
   COLPAIR(37,45,E0,17,x2,1);
   COLPAIR(38,46,E0,19,x3,0);
   COLDIR(60,13);
   COLPAIR(39,47,E0,23,x3,1);
   q8=ADD(ADD(x0,x1),ADD(x2,x3));
   COLDIR(61,15);
   COLPAIR(48,52,E0,27,x0,0);
   COLPAIR(49,53,E0,29,x0,1);
   COLDIR(62,18);
   COLPAIR(50,54,E0,33,x1,0);
   COLDIR(63,20);
   COLPAIR(51,55,E0,37,x1,1);
   ST(c+8,SUB(V0,ADD(q8,ADD(x0,x1)))); }
  { V x0,x1,x2,x3,q8;
   COLDIR(80,25);
   COLPAIR(64,72,E1,40,x0,0);
   COLDIR(88,23);
   COLDIR(81,22);
   COLPAIR(65,73,E1,34,x0,1);
   COLDIR(89,20);
   COLDIR(82,19);
   COLPAIR(66,74,E1,28,x1,0);
   COLDIR(90,17);
   COLDIR(83,16);
   COLPAIR(67,75,E1,22,x1,1);
   COLDIR(91,14);
   COLDIR(84,12);
   COLPAIR(68,76,E1,18,x2,0);
   COLDIR(92,10);
   COLDIR(85,9);
   COLPAIR(69,77,E1,18,x2,1);
   COLDIR(93,7);
   COLDIR(86,6);
   COLPAIR(70,78,E1,18,x3,0);
   COLDIR(94,4);
   COLDIR(87,3);
   COLPAIR(71,79,E1,18,x3,1);
   q8=ADD(ADD(x0,x1),ADD(x2,x3));
   COLDIR(95,1);
   ST(c+16,SUB(V0,q8)); }
  { V x0,x1,x2,x3,q8;
   COLPAIR(96,104,E1,17,x0,0);
   COLDIR(120,2);
   COLPAIR(97,105,E1,17,x0,1);
   COLDIR(121,4);
   COLPAIR(98,106,E1,17,x1,0);
   COLPAIR(99,107,E1,17,x1,1);
   COLDIR(122,7);
   COLPAIR(100,108,E1,17,x2,0);
   COLDIR(123,9);
   COLPAIR(101,109,E1,17,x2,1);
   COLPAIR(102,110,E1,19,x3,0);
   COLDIR(124,13);
   COLPAIR(103,111,E1,23,x3,1);
   q8=ADD(ADD(x0,x1),ADD(x2,x3));
   COLDIR(125,15);
   COLPAIR(112,116,E1,27,x0,0);
   COLPAIR(113,117,E1,29,x0,1);
   COLDIR(126,18);
   COLPAIR(114,118,E1,33,x1,0);
   COLDIR(127,20);
   COLPAIR(115,119,E1,37,x1,1);
   ST(c+24,SUB(V0,ADD(q8,ADD(x0,x1)))); }
  V tail=FMA(MX(E0,E1),_mm256_set1_ps(10),MUL(ADD(E0,E1),_mm256_set1_ps(4)));
  ST(c+32,MUL(ADD(ADD(H,D),tail),_mm256_set1_ps(1.f/44)));
 }
 return top(peak);
}
__asm__(
".text\n.macro direct k,ins\nvbroadcastss 4*\\k(%rdi),%ymm9\nvbroadcastss 4*\\k(%r10),%ymm10\nvbroadcastss 4*\\k(%r11),%ymm11\n"
"vmovaps 32*\\k+0(%rsi),%ymm12\nvmovaps 32*\\k+4096(%rsi),%ymm13\nvmovaps 32*\\k+8192(%rsi),%ymm14\n\\ins %ymm9,%ymm12,%ymm0\n\\ins %ymm9,%ymm13,%ymm1\n"
"\\ins %ymm9,%ymm14,%ymm2\n\\ins %ymm10,%ymm12,%ymm3\n\\ins %ymm10,%ymm13,%ymm4\n\\ins %ymm10,%ymm14,%ymm5\n\\ins %ymm11,%ymm12,%ymm6\n"
"\\ins %ymm11,%ymm13,%ymm7\n\\ins %ymm11,%ymm14,%ymm8\n.endm\n.macro couple k,l\nvbroadcastss 4*\\l(%rdi),%ymm15\n"
"vaddps 32*\\k+0(%rsi),%ymm15,%ymm9\nvaddps 32*\\k+4096(%rsi),%ymm15,%ymm10\nvaddps 32*\\k+8192(%rsi),%ymm15,%ymm11\nvbroadcastss 4*\\k(%rdi),%ymm15\nvaddps 32*\\l+0(%rsi),%ymm15,%ymm12\n"
"vaddps 32*\\l+4096(%rsi),%ymm15,%ymm13\nvaddps 32*\\l+8192(%rsi),%ymm15,%ymm14\nvfmadd231ps %ymm9,%ymm12,%ymm0\nvfmadd231ps %ymm10,%ymm13,%ymm1\nvfmadd231ps %ymm11,%ymm14,%ymm2\n"
"vbroadcastss 4*\\l(%r10),%ymm15\nvaddps %ymm9,%ymm15,%ymm9\nvaddps %ymm10,%ymm15,%ymm10\nvaddps %ymm11,%ymm15,%ymm11\nvbroadcastss 4*\\k(%r10),%ymm15\n"
"vaddps %ymm12,%ymm15,%ymm12\nvaddps %ymm13,%ymm15,%ymm13\nvaddps %ymm14,%ymm15,%ymm14\nvfmadd231ps %ymm9,%ymm12,%ymm3\nvfmadd231ps %ymm10,%ymm13,%ymm4\n"
"vfmadd231ps %ymm11,%ymm14,%ymm5\nvbroadcastss 4*\\l(%r11),%ymm15\nvaddps %ymm9,%ymm15,%ymm9\nvaddps %ymm10,%ymm15,%ymm10\nvaddps %ymm11,%ymm15,%ymm11\n"
"vbroadcastss 4*\\k(%r11),%ymm15\nvaddps %ymm12,%ymm15,%ymm12\nvaddps %ymm13,%ymm15,%ymm13\nvaddps %ymm14,%ymm15,%ymm14\nvfmadd231ps %ymm9,%ymm12,%ymm6\n"
"vfmadd231ps %ymm10,%ymm13,%ymm7\nvfmadd231ps %ymm11,%ymm14,%ymm8\n.endm\n.macro inject g\nvmovaps 32*\\g+0(%r8),%ymm9\n"
"vmovaps 32*\\g+160(%r8),%ymm10\nvmovaps 32*\\g+320(%r8),%ymm11\nvbroadcastss 4*\\g(%rcx),%ymm13\nvaddps %ymm9,%ymm13,%ymm14\nvaddps %ymm14,%ymm0,%ymm0\n"
"vaddps %ymm10,%ymm13,%ymm14\nvaddps %ymm14,%ymm1,%ymm1\nvaddps %ymm11,%ymm13,%ymm14\nvaddps %ymm14,%ymm2,%ymm2\nvbroadcastss 4*\\g(%rcx,%r12,1),%ymm13\n"
"vaddps %ymm9,%ymm13,%ymm14\nvaddps %ymm14,%ymm3,%ymm3\nvaddps %ymm10,%ymm13,%ymm14\nvaddps %ymm14,%ymm4,%ymm4\nvaddps %ymm11,%ymm13,%ymm14\n"
"vaddps %ymm14,%ymm5,%ymm5\nvbroadcastss 4*\\g(%rcx,%r12,2),%ymm13\nvaddps %ymm9,%ymm13,%ymm14\nvaddps %ymm14,%ymm6,%ymm6\nvaddps %ymm10,%ymm13,%ymm14\n"
"vaddps %ymm14,%ymm7,%ymm7\nvaddps %ymm11,%ymm13,%ymm14\nvaddps %ymm14,%ymm8,%ymm8\n.endm\n.p2align 7\n"
".globl fan3\n.hidden fan3\n.type fan3,%function\nfan3:\nmov $84,%eax\n"
"lea 1024(%rdi),%r11\npush %r12\nmov $20,%r12d\nlea 512(%rdi),%r10\n.p2align 6\n"
"1:\ndirect 16,vmulps\ncouple 0,8\ndirect 24,vfmadd231ps\ndirect 17,vfmadd231ps\n"
"couple 1,9\ndirect 25,vfmadd231ps\ndirect 18,vfmadd231ps\ncouple 2,10\ndirect 26,vfmadd231ps\n"
"direct 19,vfmadd231ps\ncouple 3,11\ndirect 27,vfmadd231ps\ninject 0\ndirect 20,vfmadd231ps\n"
"couple 4,12\ndirect 28,vfmadd231ps\ndirect 21,vfmadd231ps\ncouple 5,13\ndirect 29,vfmadd231ps\n"
"direct 22,vfmadd231ps\ncouple 6,14\ndirect 30,vfmadd231ps\ndirect 23,vfmadd231ps\ncouple 7,15\n"
"direct 31,vfmadd231ps\ncouple 32,40\ndirect 56,vfmadd231ps\ncouple 33,41\ndirect 57,vfmadd231ps\n"
"couple 34,42\ncouple 35,43\ndirect 58,vfmadd231ps\ncouple 36,44\ndirect 59,vfmadd231ps\n"
"couple 37,45\ninject 1\ncouple 38,46\ndirect 60,vfmadd231ps\ncouple 39,47\n"
"direct 61,vfmadd231ps\ncouple 48,52\ncouple 49,53\ndirect 62,vfmadd231ps\ncouple 50,54\n"
"direct 63,vfmadd231ps\ncouple 51,55\ntest $1,%eax\njnz 2f\nvmovaps %ymm0,192(%r9)\n"
"vmovaps %ymm1,224(%r9)\nvmovaps %ymm2,256(%r9)\nvmovaps %ymm3,96(%r9)\nvmovaps %ymm4,128(%r9)\nvmovaps %ymm5,160(%r9)\n"
"vmovaps %ymm6,0(%r9)\nvmovaps %ymm7,32(%r9)\nvmovaps %ymm8,64(%r9)\nxchg %rdi,%r11\nadd $256,%r11\n"
"neg %r12\nadd $48,%rcx\nadd $256,%rdi\nadd $256,%r10\nadd $2048,%rsi\n"
"add $64,%r8\ndec %eax\njmp 1b\n2:\nvpcmpeqd %ymm9,%ymm9,%ymm9\n"
"vpsrld $1,%ymm9,%ymm9\nvmovaps 288(%r9),%ymm10\nvmovaps 0(%r9),%ymm12\nvaddps %ymm12,%ymm0,%ymm15\nvmovups %ymm15,1024(%rdx)\n"
"vandps %ymm9,%ymm12,%ymm13\nvandps %ymm9,%ymm0,%ymm14\nvaddps %ymm13,%ymm14,%ymm14\nvaddps 64(%r8),%ymm14,%ymm11\nvmovaps 32(%r9),%ymm12\n"
"vaddps %ymm12,%ymm1,%ymm15\nvmovups %ymm15,1056(%rdx)\nvandps %ymm9,%ymm12,%ymm13\nvandps %ymm9,%ymm1,%ymm14\nvaddps %ymm13,%ymm14,%ymm14\n"
"vaddps 224(%r8),%ymm14,%ymm14\nvmaxps %ymm14,%ymm11,%ymm11\nvmovaps 64(%r9),%ymm12\nvaddps %ymm12,%ymm2,%ymm15\nvmovups %ymm15,1088(%rdx)\n"
"vandps %ymm9,%ymm12,%ymm13\nvandps %ymm9,%ymm2,%ymm14\nvaddps %ymm13,%ymm14,%ymm14\nvaddps 384(%r8),%ymm14,%ymm14\nvmaxps %ymm14,%ymm11,%ymm11\n"
"vbroadcastss 8(%rcx),%ymm15\nvaddps %ymm15,%ymm11,%ymm11\nvmaxps %ymm11,%ymm10,%ymm10\nvmovaps 96(%r9),%ymm12\nvaddps %ymm12,%ymm3,%ymm15\n"
"vmovups %ymm15,512(%rdx)\nvandps %ymm9,%ymm12,%ymm13\nvandps %ymm9,%ymm3,%ymm14\nvaddps %ymm13,%ymm14,%ymm14\nvaddps 64(%r8),%ymm14,%ymm11\n"
"vmovaps 128(%r9),%ymm12\nvaddps %ymm12,%ymm4,%ymm15\nvmovups %ymm15,544(%rdx)\nvandps %ymm9,%ymm12,%ymm13\nvandps %ymm9,%ymm4,%ymm14\n"
"vaddps %ymm13,%ymm14,%ymm14\nvaddps 224(%r8),%ymm14,%ymm14\nvmaxps %ymm14,%ymm11,%ymm11\nvmovaps 160(%r9),%ymm12\nvaddps %ymm12,%ymm5,%ymm15\n"
"vmovups %ymm15,576(%rdx)\nvandps %ymm9,%ymm12,%ymm13\nvandps %ymm9,%ymm5,%ymm14\nvaddps %ymm13,%ymm14,%ymm14\nvaddps 384(%r8),%ymm14,%ymm14\n"
"vmaxps %ymm14,%ymm11,%ymm11\nvbroadcastss 8(%rcx,%r12,1),%ymm15\nvaddps %ymm15,%ymm11,%ymm11\nvmaxps %ymm11,%ymm10,%ymm10\nvmovaps 192(%r9),%ymm12\n"
"vaddps %ymm12,%ymm6,%ymm15\nvmovups %ymm15,0(%rdx)\nvandps %ymm9,%ymm12,%ymm13\nvandps %ymm9,%ymm6,%ymm14\nvaddps %ymm13,%ymm14,%ymm14\n"
"vaddps 64(%r8),%ymm14,%ymm11\nvmovaps 224(%r9),%ymm12\nvaddps %ymm12,%ymm7,%ymm15\nvmovups %ymm15,32(%rdx)\nvandps %ymm9,%ymm12,%ymm13\n"
"vandps %ymm9,%ymm7,%ymm14\nvaddps %ymm13,%ymm14,%ymm14\nvaddps 224(%r8),%ymm14,%ymm14\nvmaxps %ymm14,%ymm11,%ymm11\nvmovaps 256(%r9),%ymm12\n"
"vaddps %ymm12,%ymm8,%ymm15\nvmovups %ymm15,64(%rdx)\nvandps %ymm9,%ymm12,%ymm13\nvandps %ymm9,%ymm8,%ymm14\nvaddps %ymm13,%ymm14,%ymm14\n"
"vaddps 384(%r8),%ymm14,%ymm14\nvmaxps %ymm14,%ymm11,%ymm11\nvbroadcastss 8(%rcx,%r12,2),%ymm15\nvaddps %ymm15,%ymm11,%ymm11\nvmaxps %ymm11,%ymm10,%ymm10\n"
"vmovaps %ymm10,288(%r9)\nadd $256,%rdi\nadd $1280,%r10\nadd $2304,%r11\nneg %r12\n"
"add $12,%rcx\nsub $2048,%rsi\nsub $64,%r8\nadd $1536,%rdx\ndec %eax\n"
"jnz 1b\npop %r12\nvzeroupper\nret\n.size fan3,.-fan3\n"
".purgem direct\n.purgem couple\n.purgem inject\n"
);
extern void fan3(const float*,const float*,float*,const float*,const float*,float*);
__asm__(
".text\n.macro direct k,ins\nvbroadcastss 4*\\k(%rdi),%ymm9\nvbroadcastss 4*\\k(%r10),%ymm10\nvmovaps 32*\\k+0(%rsi),%ymm11\n"
"vmovaps 32*\\k+4096(%rsi),%ymm12\nvmovaps 32*\\k+8192(%rsi),%ymm13\nvmovaps 32*\\k+12288(%rsi),%ymm14\n\\ins %ymm9,%ymm11,%ymm0\n\\ins %ymm9,%ymm12,%ymm1\n"
"\\ins %ymm9,%ymm13,%ymm2\n\\ins %ymm9,%ymm14,%ymm3\n\\ins %ymm10,%ymm11,%ymm4\n\\ins %ymm10,%ymm12,%ymm5\n\\ins %ymm10,%ymm13,%ymm6\n"
"\\ins %ymm10,%ymm14,%ymm7\n.endm\n.macro couple k,l\nvbroadcastss 4*\\l(%rdi),%ymm12\nvbroadcastss 4*\\k(%rdi),%ymm13\n"
"vbroadcastss 4*\\l(%r10),%ymm14\nvbroadcastss 4*\\k(%r10),%ymm15\nvmovaps 32*\\k+0(%rsi),%ymm8\nvmovaps 32*\\l+0(%rsi),%ymm9\nvaddps %ymm8,%ymm12,%ymm10\n"
"vaddps %ymm9,%ymm13,%ymm11\nvfmadd231ps %ymm10,%ymm11,%ymm0\nvaddps %ymm8,%ymm14,%ymm8\nvaddps %ymm9,%ymm15,%ymm9\nvfmadd231ps %ymm8,%ymm9,%ymm4\n"
"vmovaps 32*\\k+4096(%rsi),%ymm8\nvmovaps 32*\\l+4096(%rsi),%ymm9\nvaddps %ymm8,%ymm12,%ymm10\nvaddps %ymm9,%ymm13,%ymm11\nvfmadd231ps %ymm10,%ymm11,%ymm1\n"
"vaddps %ymm8,%ymm14,%ymm8\nvaddps %ymm9,%ymm15,%ymm9\nvfmadd231ps %ymm8,%ymm9,%ymm5\nvmovaps 32*\\k+8192(%rsi),%ymm8\nvmovaps 32*\\l+8192(%rsi),%ymm9\n"
"vaddps %ymm8,%ymm12,%ymm10\nvaddps %ymm9,%ymm13,%ymm11\nvfmadd231ps %ymm10,%ymm11,%ymm2\nvaddps %ymm8,%ymm14,%ymm8\nvaddps %ymm9,%ymm15,%ymm9\n"
"vfmadd231ps %ymm8,%ymm9,%ymm6\nvmovaps 32*\\k+12288(%rsi),%ymm8\nvmovaps 32*\\l+12288(%rsi),%ymm9\nvaddps %ymm8,%ymm12,%ymm10\nvaddps %ymm9,%ymm13,%ymm11\n"
"vfmadd231ps %ymm10,%ymm11,%ymm3\nvaddps %ymm8,%ymm14,%ymm8\nvaddps %ymm9,%ymm15,%ymm9\nvfmadd231ps %ymm8,%ymm9,%ymm7\n.endm\n"
".macro inject g\nvmovaps 32*\\g+0(%r8),%ymm9\nvmovaps 32*\\g+160(%r8),%ymm10\nvmovaps 32*\\g+320(%r8),%ymm11\nvmovaps 32*\\g+480(%r8),%ymm12\n"
"vbroadcastss 4*\\g(%rcx),%ymm13\nvaddps %ymm9,%ymm13,%ymm14\nvaddps %ymm14,%ymm0,%ymm0\nvaddps %ymm10,%ymm13,%ymm14\nvaddps %ymm14,%ymm1,%ymm1\n"
"vaddps %ymm11,%ymm13,%ymm14\nvaddps %ymm14,%ymm2,%ymm2\nvaddps %ymm12,%ymm13,%ymm14\nvaddps %ymm14,%ymm3,%ymm3\nvbroadcastss 4*\\g(%rcx,%r12,1),%ymm13\n"
"vaddps %ymm9,%ymm13,%ymm14\nvaddps %ymm14,%ymm4,%ymm4\nvaddps %ymm10,%ymm13,%ymm14\nvaddps %ymm14,%ymm5,%ymm5\nvaddps %ymm11,%ymm13,%ymm14\n"
"vaddps %ymm14,%ymm6,%ymm6\nvaddps %ymm12,%ymm13,%ymm14\nvaddps %ymm14,%ymm7,%ymm7\n.endm\n.p2align 7\n"
".globl fan2\n.hidden fan2\n.type fan2,%function\nfan2:\nmov 8(%rsp),%eax\n"
"push %r12\nmov $20,%r12d\nlea 512(%rdi),%r10\n.p2align 6\n1:\n"
"direct 16,vmulps\ncouple 0,8\ndirect 24,vfmadd231ps\ndirect 17,vfmadd231ps\ncouple 1,9\n"
"direct 25,vfmadd231ps\ndirect 18,vfmadd231ps\ncouple 2,10\ndirect 26,vfmadd231ps\ndirect 19,vfmadd231ps\n"
"couple 3,11\ndirect 27,vfmadd231ps\ninject 0\ndirect 20,vfmadd231ps\ncouple 4,12\n"
"direct 28,vfmadd231ps\ndirect 21,vfmadd231ps\ncouple 5,13\ndirect 29,vfmadd231ps\ndirect 22,vfmadd231ps\n"
"couple 6,14\ndirect 30,vfmadd231ps\ndirect 23,vfmadd231ps\ncouple 7,15\ndirect 31,vfmadd231ps\n"
"couple 32,40\ndirect 56,vfmadd231ps\ncouple 33,41\ndirect 57,vfmadd231ps\ncouple 34,42\n"
"couple 35,43\ndirect 58,vfmadd231ps\ncouple 36,44\ndirect 59,vfmadd231ps\ncouple 37,45\n"
"inject 1\ncouple 38,46\ndirect 60,vfmadd231ps\ncouple 39,47\ndirect 61,vfmadd231ps\n"
"couple 48,52\ncouple 49,53\ndirect 62,vfmadd231ps\ncouple 50,54\ndirect 63,vfmadd231ps\n"
"couple 51,55\ntest $1,%eax\njnz 2f\nvmovaps %ymm0,0(%r9)\nvmovaps %ymm1,32(%r9)\n"
"vmovaps %ymm2,64(%r9)\nvmovaps %ymm3,96(%r9)\nvmovaps %ymm4,128(%r9)\nvmovaps %ymm5,160(%r9)\nvmovaps %ymm6,192(%r9)\n"
"vmovaps %ymm7,224(%r9)\nadd $8,%rcx\nadd $256,%rdi\nadd $256,%r10\nadd $2048,%rsi\n"
"add $64,%r8\ndec %eax\njmp 1b\n2:\nvpcmpeqd %ymm9,%ymm9,%ymm9\n"
"vpsrld $1,%ymm9,%ymm9\nvmovaps 288(%r9),%ymm10\nvmovaps 0(%r9),%ymm12\nvaddps %ymm12,%ymm0,%ymm15\nvmovups %ymm15,0(%rdx)\n"
"vandps %ymm9,%ymm12,%ymm13\nvandps %ymm9,%ymm0,%ymm14\nvaddps %ymm13,%ymm14,%ymm14\nvaddps 64(%r8),%ymm14,%ymm11\nvmovaps 32(%r9),%ymm12\n"
"vaddps %ymm12,%ymm1,%ymm15\nvmovups %ymm15,32(%rdx)\nvandps %ymm9,%ymm12,%ymm13\nvandps %ymm9,%ymm1,%ymm14\nvaddps %ymm13,%ymm14,%ymm14\n"
"vaddps 224(%r8),%ymm14,%ymm14\nvmaxps %ymm14,%ymm11,%ymm11\nvmovaps 64(%r9),%ymm12\nvaddps %ymm12,%ymm2,%ymm15\nvmovups %ymm15,64(%rdx)\n"
"vandps %ymm9,%ymm12,%ymm13\nvandps %ymm9,%ymm2,%ymm14\nvaddps %ymm13,%ymm14,%ymm14\nvaddps 384(%r8),%ymm14,%ymm14\nvmaxps %ymm14,%ymm11,%ymm11\n"
"vmovaps 96(%r9),%ymm12\nvaddps %ymm12,%ymm3,%ymm15\nvmovups %ymm15,96(%rdx)\nvandps %ymm9,%ymm12,%ymm13\nvandps %ymm9,%ymm3,%ymm14\n"
"vaddps %ymm13,%ymm14,%ymm14\nvaddps 544(%r8),%ymm14,%ymm14\nvmaxps %ymm14,%ymm11,%ymm11\nvbroadcastss 8(%rcx),%ymm15\nvaddps %ymm15,%ymm11,%ymm11\n"
"vmaxps %ymm11,%ymm10,%ymm10\nvmovaps 128(%r9),%ymm12\nvaddps %ymm12,%ymm4,%ymm15\nvmovups %ymm15,512(%rdx)\nvandps %ymm9,%ymm12,%ymm13\n"
"vandps %ymm9,%ymm4,%ymm14\nvaddps %ymm13,%ymm14,%ymm14\nvaddps 64(%r8),%ymm14,%ymm11\nvmovaps 160(%r9),%ymm12\nvaddps %ymm12,%ymm5,%ymm15\n"
"vmovups %ymm15,544(%rdx)\nvandps %ymm9,%ymm12,%ymm13\nvandps %ymm9,%ymm5,%ymm14\nvaddps %ymm13,%ymm14,%ymm14\nvaddps 224(%r8),%ymm14,%ymm14\n"
"vmaxps %ymm14,%ymm11,%ymm11\nvmovaps 192(%r9),%ymm12\nvaddps %ymm12,%ymm6,%ymm15\nvmovups %ymm15,576(%rdx)\nvandps %ymm9,%ymm12,%ymm13\n"
"vandps %ymm9,%ymm6,%ymm14\nvaddps %ymm13,%ymm14,%ymm14\nvaddps 384(%r8),%ymm14,%ymm14\nvmaxps %ymm14,%ymm11,%ymm11\nvmovaps 224(%r9),%ymm12\n"
"vaddps %ymm12,%ymm7,%ymm15\nvmovups %ymm15,608(%rdx)\nvandps %ymm9,%ymm12,%ymm13\nvandps %ymm9,%ymm7,%ymm14\nvaddps %ymm13,%ymm14,%ymm14\n"
"vaddps 544(%r8),%ymm14,%ymm14\nvmaxps %ymm14,%ymm11,%ymm11\nvbroadcastss 8(%rcx,%r12,1),%ymm15\nvaddps %ymm15,%ymm11,%ymm11\nvmaxps %ymm11,%ymm10,%ymm10\n"
"vmovaps %ymm10,288(%r9)\nadd $768,%rdi\nadd $768,%r10\nadd $32,%rcx\nsub $2048,%rsi\n"
"sub $64,%r8\nadd $1024,%rdx\ndec %eax\njnz 1b\npop %r12\n"
"vzeroupper\nret\n.size fan2,.-fan2\n.purgem direct\n.purgem couple\n"
".purgem inject\n"
);
extern void fan2(const float*,const float*,float*,const float*,const float*,float*,int);
static __attribute__((noinline,hot)) int narrow(const float *A,const float *B,float *C){
 _Alignas(64) float ap[126*128],bp[128*128],aq[128*5],bq[128*5],tmp[80];
 float a=basis(A,ap,aq),b=panels(B,bp,bq);
 if(!(a>=0x1p-40f && a<=0x1p55f && b>=0x1p-40f && b<=0x1p55f))return 0;
 ST(tmp+72,V0);
 for(int j=0;j<12;j+=3)fan3(ap,bp+1024*j,C+8*j,aq,bq+40*j,tmp);
 for(int j=0;j<12;j+=4)fan2(A+126*128,bp+1024*j,C+126*128+8*j,aq+630,bq+40*j,tmp,2);
 fan2(A,bp+12*1024,C+96,aq,bq+480,tmp,128);
 return (double)top(LD(tmp+72))*22.0<1670.0*(double)a*b;
}
#pragma GCC pop_options
#endif
void challenge_gemm(const float *A,const float *B,float *C,int M,int N,int K){
#if defined(__x86_64__) && defined(__AVX2__) && defined(__ELF__) && defined(__FMA__)
 if(M==128 && N==128 && K==128 && (_mm_getcsr()&0x7f80u)==0x1f80u && narrow(A,B,C))return;
#endif
 if(M>0 && N>0)wide128(A,B,C,M,N,K);
}
