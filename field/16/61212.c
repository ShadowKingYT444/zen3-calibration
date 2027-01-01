/* N=16 cand_z3_v18 (DaysSky, MIT): v17 + 11x exact-0B high-gap (gap=9..46) commutative vmulps/vaddps older-in-VEX.vvvv swaps (exact 0B shift verified across all 2,374 insns, 0+0=0 FMA splits, retW=6/6) on top of: SohaibAli9 Wave 125 (#59906/#60463, MIT, 100% compliant Wave 100 3-sub per-pair log-magnitude guard, 62x older-in-vvvv from Lexovian #59518, entry 23 mod 64) + shrink_d32 & {vex3}-only DP + 2 exact-0B independent odd swaps -> 0+0=0 FMA splits across BOTH even (CL=101, sp=26/0, d32=152, retW=6) and odd (CL=100, sp=32/0, d32=158, retW=6), 64B>4=0, maxI=13. */
/* MIT (2026): 0+0=0 FMA splits + sparse vzeroupper/ret windows (<=6 insns on BOTH ev & od) + +1x 0B gap>=5 vmulps/vaddps swaps + reduced >12w + shrink_d32/{vex3}-only DP (exact 0x17/0x1957, ZERO extra CLs) on SohaibAli9 Wave 125 (#59906, MIT). All upstream MIT notices below. */
/* SohaibAli9 2026 MIT, Wave 125. Put the older input in VEX.vvvv in 62 FMAs per body (Lexovian #59518, MIT). Entry at byte 23 modulo 64. */
/* Wave 100 by SohaibAli9 (MIT). Based on our Wave 38 N=16 and CR-461.
 * Test the individual signed Winograd corrections before they can hide one another.
 * Three vector subtractions compare the individual FP32 log magnitudes modulo
 * the sign bit. They cover the 12 paired rows of A and all 16 columns of B.
 * A difference outside [-16,16) exponent units in any lane invokes the original
 * magnitude scan and FP64 repair. The older guard notes are historical. */
/* Wave 38 by SohaibAli9 (Pod G16), MIT. N=16. Same arithmetic, guard, constants and entry as our CR-23 file below, itself after our #34156.
 * The kernel body has a new instruction order, register assignment and VEX/displacement lengths, found by timing changes on Milan
 * with three callers in equal parts: direct loop, function pointer and public dispatcher. All upstream notices follow. */
/* SohaibAli9 (MIT, 2026), Clean-Room CR-23. Milan N=16. Start independent A and B loads directly from the incoming pointers while preparing the biased A base. Keep arithmetic, guard and panel placement unchanged. */
/* Wave 19 by SohaibAli9, after our #34156 and Wave 8. Code: the Wave 8 order search winners of two machines joined
 * into one order, entry 23 bytes into a line. Same instructions, guard and constants as Wave 8. The Wave 8 list below also applies to
 * this file except that the cold functions stay in .text. Timed against #34156, our Wave 8 file and RouteLark #35571 at four caller placements. All notices follow. */
/* Wave 8 by SohaibAli9 (Pod I1). N=16 AVX2/FMA 4-pair Winograd kernel on compact 27KB layout.
 * - Re-scheduled the 1,131-op body with a regression-proof, dispatcher-aware on-chip Zen 3 search
 *   (6 surgical moves preserving both Pass-0 4-byte op-cache pads and the Pass-0->1 shldq barrier,
 *   including advancing the Pass-3 abs-guard vpor and reordering the final C stores).
 * - Added .skip 23,0x90 before .Lodd so the odd-phase copy matches the even body's mod-32 fetch phase.
 * - Marked n16_fallback and n16_recheck_fp64 __attribute__((cold)) to isolate cold paths.
 * Derived from SohaibAli9 Wave 5 / Wave 4 (MIT, all upstream notices preserved below). */
/* SohaibAli9. Rephase the first panel for the public dispatcher.
 * Drop the entry shld, keep the later one and pad the first panel. */
/* Wave 5 by SohaibAli9. Same arithmetic as the Wave 4 final path, including
 * the alternate k permutation. Use unaligned vector loads at every alignment.
 * Removed the stack copy of B. The entry and guard below supersede earlier notes.
 * Guard: combine the three A and two B correction vectors separately.
 * Recheck when any magnitude lies outside [2^-13,8). Cancellation can cause a recheck.
 * Placement follows the page-offset experiments of saatvik-viniak #33848
 * and kamenlevi #30247 (MIT). No static scratch buffers. */
/* Wave 4 by SohaibAli9, from Wave 50 below (MIT, all notices kept). Arithmetic as in Wave 48.
 * - Two copies of the main path, picked by bit 5 of A xor B. When A and B sit on opposite 32-byte halves of a line, the
 *   second copy takes k in the order k xor 8. Loads then meet the same L1 banks as in the first copy.
 * - New guard. The bits of eight column sums are subtracted from those of eight row sums, which gives the logarithm of their ratio.
 *   One ratio within 2^7 is enough to go on, otherwise n16_recheck_fp64 looks at A and B as before. This finds a mismatch in scale
 *   between the whole of A and the whole of B, at any common scale. It does not look for one large row or column.
 * - The order of all instructions was searched again by timing on Zen 3 over unrelated page offsets.
 * B off 32 bytes: the Wave 50 path with its own guard, unchanged. */
/* Wave 50 by SohaibAli9. Wave 49 with its guard ops moved. Taking the two maxima in one block cost about 5% of a call
 * on Zen 3, because the ops form one long chain. They are now spread among the last instructions, at places found by timing on
 * Zen 3. Same sums, limits and slow path, and results are bit-identical to Wave 49. All other instructions keep their order
 * and registers. The notice of Wave 49 follows; its remark on where the guard sits is out of date. */
/* Wave 49 by SohaibAli9, fast guard. The Winograd pairs add entries of A to
 * entries of B, so they lose accuracy when the two differ greatly in size.
 * C holds the 12 row sums of A and the 16 column sums of B until the last
 * eight stores. Just before those, the largest of each kind is taken, and after
 * them the two are compared. If they are zero, not finite, extreme or more than
 * 64x apart (8x in scale), n16_recheck_fp64 takes exact maxima and recomputes C
 * in double precision unless they match. Every Wave 48 instruction is unchanged
 * and in the same order. Testing the correction sums follows kamenlevi #30247
 * and saatvik-viniak #29809 (MIT), which use one sum of each kind.
 * Earlier notices follow and describe older versions. */
/* Wave 48 by SohaibAli9. B not aligned to 32 bytes: now the design of the
 * aligned path (four Winograd pairs in each later panel) instead of two. The
 * first panel saves every B vector to an aligned stack copy after loading it,
 * and the later panels read the copy. Order refined by timing on Zen 3.
 * FP32 reduction order on that path differs from Wave 42.
 * Aligned B: Wave 47, unchanged. Earlier notices follow and describe older
 * versions. */
/* Wave 47 by SohaibAli9. Aligned B: the arithmetic of Wave 42 with
 * staggered panel seams. Each row of a panel is finished, stored and restarted
 * in turn over one shared column, instead of all rows together. The order was
 * then refined by timing changes in groups on Zen 3, mostly with the same change
 * made in all three later panels.
 * B not aligned to 32 bytes: the Wave 42 path, unchanged.
 * FP32 reduction order differs from Wave 42. Earlier notices follow and
 * describe older versions. */
/* Wave 36 by SohaibAli9, h3_2. Retains the Wave 33 FP32 reduction order.
 * Check B after two B vectors and one A broadcast. Aligned B uses the
 * original body. For other B addresses, save each vector on first use
 * and read its aligned stack slot on subsequent panels.
 * The scratch path preserves rsp in r9 and uses 1024 bytes in a frame
 * of at most 4095 bytes. It makes no calls. Earlier notices follow. */
/* Wave 33 by SohaibAli9. Split final accumulator chains and recombine by addition.
 * The new reduction order can change FP32 rounding. Earlier notices follow. */
/* Wave 33. s252 */
/* Wave 29. Final panel scheduling from Wave 27. */
/* Wave 27. Joint B reuse, Wave 005 factor swap and whole-call schedule.
 * The carry variant also swaps K1 and K9 in panel zero, changing FP32 order.
 * Earlier notices follow. */
/* Changes by SohaibAli9. N=16 AVX2/FMA, complete call scheduled by measurement
 * on Zen 3.
 * Starts from Lexovian #24234 (C used as scratch, first panel direct, two
 * Winograd pairs in each later panel). The order of every instruction in the
 * call, across panel boundaries, was searched with timed runs of the complete
 * call. Register names follow from the order. The order of additions into each
 * output element is unchanged, so results are bit-identical to #14037.
 * #14037 itself derives from apullin #12600 through saatvik-viniak #12980.
 * Earlier notices follow.
 */
/* Derived from autoprize entries #14329 (apullin), #14037 (saatvik-viniak), and #22128 (SohaibAli9), MIT-licensed.
 * WERR Zen 3 Milan N=16 in-place C scratch + FP-domain SEED16 + destructive PAIR16 microarchitecture upgrade by Lexovian.
 */
/* SPDX-License-Identifier: MIT
 * Derived from apullin champ_n16_v6 and saatvik-viniak #14037.
 * Schedule the B half-row loads around independent row products.
 * Based on cedarloop27 #12138, tcb_dna #12334, saatvik-viniak #12223,
 * and apullin's champ_n16_v4. Copyright (c) 2026 AutoPrize contributors.
 * Keep (4,6) and (5,7) corrections in the first panel's direct stream.
 * For each of the last three panels, seed the next two accumulators
 * as soon as their predecessors have been stored. In the final panel
 * each completed row is written immediately.
 *
 * Mixed direct and Winograd panels inspired by saatvik-viniak #10218
 * and #9888, tcb_dna #9805/#9357/#2669, apullin #9295/#7393,
 * sgemm-claude #1632, Thijs-Missiaen #1792, saatvik-viniak #2999
 * and tugay #3225.
 *
 * MIT License
 *
 * Copyright (c) 2026 AutoPrize contributors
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
#pragma GCC optimize("O3,fast-math")
#include <stddef.h>

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
__asm__(
".text\n.p2align 12\n.Lslow: jmp n16_fallback\n.skip 18,0x90\n.globl challenge_gemm\n.type challenge_gemm,@function\nchallenge_gemm:\ncmpl $16,%ecx\njne .Lslow\ncmpl $16,%r8d\n"
"jne .Lslow\ncmpl $16,%r9d\njne .Lslow\n.macro qa args:vararg\nvaddps \\args\n.endm\n.macro qb args:vararg\nvblendps \\args\n.endm\n.macro qc args:vararg\nvbroadcastss \\args\n.endm\n"
".macro qd args:vararg\nvfmadd231ps \\args\n.endm\n.macro qe args:vararg\nvmovshdup \\args\n.endm\n.macro qf args:vararg\nvmovups \\args\n.endm\n.macro qg args:vararg\nvmulps \\args\n.endm\n"
".macro qh args:vararg\nvshufpd \\args\n.endm\n.macro qi args:vararg\nvsubps \\args\n.endm\n.macro qj args:vararg\nvfnmadd231ps \\args\n.endm\n.macro za a,b,c\n"
"vaddps %ymm\\a,%ymm\\b,%ymm\\c\n.endm\n.macro zd a,b,c\nvfmadd231ps %ymm\\a,%ymm\\b,%ymm\\c\n.endm\n.macro zi a,b,c\nvsubps %ymm\\a,%ymm\\b,%ymm\\c\n.endm\n.macro zj a,b,c\n"
"vfnmadd231ps %ymm\\a,%ymm\\b,%ymm\\c\n.endm\n.macro v3f args:vararg\n{vex3} vmovups \\args\n.endm\n.macro v3a args:vararg\n{vex3} vaddps \\args\n.endm\n.macro v3i args:vararg\n{vex3} vsubps \\args\n.endm\n.macro v3g args:vararg\n{vex3} vmulps \\args\n.endm\n.macro v3c args:vararg\n{vex3} vbroadcastss \\args\n.endm\n.macro v3e args:vararg\n{vex3} vmovshdup \\args\n.endm\n.macro v3h args:vararg\n{vex3} vshufpd \\args\n.endm\n.macro v3b args:vararg\n{vex3} vblendps \\args\n.endm\nnop\nnop\nnop\nmovl %esi,%eax\nxorl %edi,%eax\ntestb $32,%al\njne .Lodd\n"
"qf 96(%rsi),%ymm5\nlea  0x80(%rdi),%rax\nqf 64(%rsi),%ymm2\nqc 4(%rax),%ymm1\n"
"qc (12)(%rdi),%ymm0\nv3g %ymm1,%ymm2,%ymm13\nqc (4)(%rdi),%ymm4\nqg %ymm1,%ymm5,%ymm1\n"
"qc 68(%rax),%ymm6\nqg %ymm4,%ymm5,%ymm8\nv3g %ymm6,%ymm5,%ymm7\nv3g %ymm6,%ymm2,%ymm6\n"
"vbroadcastss (68)(%rdi),%ymm9\n.byte 0x0f,0x1f,0x40,0x00\nv3g %ymm9,%ymm2,%ymm10\nqg %ymm5,%ymm9,%ymm9\n"
"qg %ymm4,%ymm2,%ymm4\nqf 192(%rsi),%ymm11\nv3f 224(%rsi),%ymm12\nqc 76(%rax),%ymm3\n"
"zd 12,0,8\nvbroadcastss 12(%rax),%ymm14\nzd 14,11,13\nzd 11,0,4\n"
"qc (76)(%rdi),%ymm0\nzd 0,12,9\nzd 3,11,6\nzd 0,11,10\n"
"v3g %ymm11,%ymm2,%ymm0\nzd 3,12,7\nv3f (320)(%rdi),%ymm11\nv3g %ymm12,%ymm5,%ymm5\n"
"zd 12,14,1\nqf (256)(%rdi),%ymm14\nqb $204,%ymm11,%ymm14,%ymm12\nqh $5,%ymm11,%ymm14,%ymm2\n"
"v3g %ymm2,%ymm12,%ymm15\nqc 16(%rax),%ymm11\nv3f (384)(%rdi),%ymm12\nv3f (448)(%rdi),%ymm2\n"
"qb $204,%ymm2,%ymm12,%ymm14\nv3h $5,%ymm2,%ymm12,%ymm12\nqg %ymm12,%ymm14,%ymm12\nqc -112(%rax),%ymm14\n"
"qb $240,%ymm12,%ymm15,%ymm2\nvperm2f128 $33,%ymm12,%ymm15,%ymm15\nqf 288(%rsi),%ymm12\n.byte 0x0f,0x1f,0x40,0x00\n"
"za 15,2,15\nqe %ymm15,%ymm2\nvbroadcastss 80(%rax),%ymm3\nzd 14,12,8\n"
"zd 3,12,7\nza 15,2,2\nlea  0x3c0(%rdx),%rcx\nv3f 256(%rsi),%ymm15\n"
"v3f %ymm2,0(%rcx)\nv3f 416(%rsi),%ymm2\nzd 15,3,6\nzd 12,11,1\n"
"zd 15,14,4\nqc -48(%rax),%ymm14\nv3f 384(%rsi),%ymm3\nzd 14,12,9\n"
"zd 14,15,10\nzd 15,11,13\nzd 2,12,5\nzd 3,15,0\n"
"qc -40(%rax),%ymm11\nqf (512)(%rdi),%ymm14\nzd 11,2,9\nqc 88(%rax),%ymm15\n"
"qc 24(%rax),%ymm12\nzd 15,2,7\nzd 12,3,13\nzd 11,3,10\n"
"zd 12,2,1\nzd 15,3,6\nqf (576)(%rdi),%ymm11\nqc -104(%rax),%ymm15\n"
"zd 15,3,4\nzd 15,2,8\nqf (640)(%rdi),%ymm2\nqc 20(%rax),%ymm12\n"
"qb $204,%ymm11,%ymm14,%ymm15\nqh $5,%ymm11,%ymm14,%ymm11\nqg %ymm11,%ymm15,%ymm11\nqf (704)(%rdi),%ymm14\n"
"v3f 320(%rsi),%ymm3\nqh $5,%ymm14,%ymm2,%ymm15\nqb $204,%ymm14,%ymm2,%ymm2\nv3g %ymm2,%ymm15,%ymm15\n"
"v3f 352(%rsi),%ymm14\nzd 3,12,13\nqb $240,%ymm15,%ymm11,%ymm2\nvperm2f128 $33,%ymm15,%ymm11,%ymm11\n"
"za 11,2,11\nqe %ymm11,%ymm15\nza 11,15,15\nqc -108(%rax),%ymm11\n"
"zd 14,12,1\nqc 28(%rax),%ymm12\nqc 84(%rax),%ymm2\nzd 2,3,6\n"
"v3f %ymm15,-32(%rcx)\nzd 11,3,4\nqc -44(%rax),%ymm15\nzd 15,14,9\n"
"zd 2,14,7\nzd 11,14,8\nv3f 480(%rsi),%ymm11\nv3f 448(%rsi),%ymm2\n"
"zd 15,3,10\nzd 2,3,0\nzd 11,12,1\nqc -36(%rax),%ymm15\n"
"qc 92(%rax),%ymm3\nshld  $0x1,%rcx,%r11\nzd 15,2,10\nzd 2,12,13\n"
"zd 15,11,9\nv3f (768)(%rdi),%ymm12\nzd 3,11,7\nzd 3,2,6\n"
"v3f 128(%rsi),%ymm15\nqc -100(%rax),%ymm3\nzd 3,2,4\nzd 3,11,8\n"
"v3f (960)(%rdi),%ymm3\nzd 11,14,5\nv3f (832)(%rdi),%ymm2\nv3f (896)(%rdi),%ymm11\n"
"v3h $5,%ymm2,%ymm12,%ymm14\nqb $204,%ymm2,%ymm12,%ymm12\nv3h $5,%ymm3,%ymm11,%ymm2\nqg %ymm14,%ymm12,%ymm12\n"
"qb $204,%ymm3,%ymm11,%ymm14\nv3f 0(%rsi),%ymm3\nv3g %ymm14,%ymm2,%ymm2\nqb $240,%ymm2,%ymm12,%ymm11\n"
"vperm2f128 $33,%ymm2,%ymm12,%ymm2\nv3a %ymm2,%ymm11,%ymm12\nv3e %ymm12,%ymm2\nqc -128(%rax),%ymm14\n"
"za 12,2,2\nqc -64(%rax),%ymm12\nqf 32(%rsi),%ymm11\nqf %ymm2,768(%rdx)\n"
"qc 0(%rax),%ymm2\nzd 2,3,13\nzd 12,3,10\nzd 12,11,9\n"
"v3f 160(%rsi),%ymm12\nzd 2,11,1\nqc 64(%rax),%ymm2\nzd 2,3,6\n"
"zd 14,3,4\nzd 2,11,7\nzd 14,11,8\nqc -56(%rax),%ymm2\n"
"qc 8(%rax),%ymm14\nzd 14,12,1\nzd 14,15,13\nqc 72(%rax),%ymm14\n"
"zd 2,15,10\nzd 14,15,6\nzd 14,12,7\nzd 3,15,0\n"
"{disp32} vbroadcastss -120(%rax),%ymm3\nzd 2,12,9\nqf 896(%rsi),%ymm14\nzd 3,15,4\n"
"qf %ymm0,-64(%rcx)\nzd 3,12,8\nzd 12,11,5\nv3f %ymm5,-96(%rcx)\n"
"qc 120(%rax),%ymm5\nqf 928(%rsi),%ymm12\nqc 56(%rax),%ymm3\nzd 3,12,1\n"
"zd 3,14,13\nzd 5,12,7\nzd 5,14,6\nqc -8(%rax),%ymm15\n"
"vbroadcastss -76(%rax),%ymm5\nqc -72(%rax),%ymm11\nzd 15,14,10\nzd 15,12,9\n"
"qf 832(%rsi),%ymm3\nzd 11,14,4\nv3f 864(%rsi),%ymm2\nqc -12(%rax),%ymm0\n"
"zd 11,12,8\nqc 116(%rax),%ymm12\nzd 2,5,8\nvbroadcastss 44(%rax),%ymm11\n"
"qc 52(%rax),%ymm14\nzd 14,3,13\nzd 14,2,1\nzd 12,3,6\n"
"v3f 704(%rsi),%ymm14\nzd 0,3,10\nzd 14,11,13\nv3f 736(%rsi),%ymm15\n"
"zd 12,2,7\nzd 5,3,4\n{disp32} vbroadcastss -20(%rax),%ymm3\nqc -84(%rax),%ymm5\n"
"qc 108(%rax),%ymm12\nzd 3,15,9\nzd 15,11,1\nzd 3,14,10\n"
"v3f 768(%rsi),%ymm11\nzd 12,14,6\nzd 5,15,8\nzd 5,14,4\n"
"v3f 800(%rsi),%ymm14\nqc 48(%rax),%ymm5\nzd 12,15,7\nzd 0,2,9\n"
"zd 5,11,13\nzd 14,5,1\nqc 124(%rax),%ymm2\nqc 112(%rax),%ymm5\n"
"{disp32} vbroadcastss -24(%rax),%ymm12\nqc -16(%rax),%ymm3\nqc 40(%rax),%ymm0\nzd 3,14,9\n"
"qc -80(%rax),%ymm15\nzd 15,11,4\nzd 15,14,8\nqf 672(%rsi),%ymm15\n"
"zd 3,11,10\nzd 5,14,7\nqf 640(%rsi),%ymm3\nqc 104(%rax),%ymm14\n"
"zd 15,0,1\nzd 5,11,6\nqc -88(%rax),%ymm11\nqc 60(%rax),%ymm5\n"
"zd 15,12,9\nzd 3,0,13\nzd 14,3,6\nzd 11,3,4\n"
"zd 14,15,7\nqf 960(%rsi),%ymm14\nzd 14,5,13\nzd 11,15,8\n"
"qf 992(%rsi),%ymm11\nzd 11,5,1\nzd 14,2,6\nqf 512(%rsi),%ymm15\n"
"qc -68(%rax),%ymm0\nzd 3,12,10\nqc 96(%rax),%ymm12\nzd 0,14,4\n"
"zd 0,11,8\nqc -4(%rax),%ymm5\nzd 11,2,7\nzd 5,11,9\n"
"qf 544(%rsi),%ymm2\nv3f 576(%rsi),%ymm0\nqc 32(%rax),%ymm11\nqc 36(%rax),%ymm3\n"
"zd 11,15,13\nzd 11,2,1\nzd 12,15,6\nzd 2,12,7\n"
"qc -32(%rax),%ymm11\nzd 11,15,10\nzd 11,2,9\nzd 5,14,10\n"
"qc -96(%rax),%ymm11\nzd 11,2,8\nv3f 608(%rsi),%ymm12\nqf -64(%rcx),%ymm14\n"
"zd 11,15,4\nzd 12,3,1\nzd 3,0,13\nqf %ymm1,160(%rdx)\n"
"qf %ymm13,128(%rdx)\nqc 24(%rcx),%ymm1\nza 1,14,13\nqf -96(%rcx),%ymm11\n"
"za 1,11,1\nlea  0x180(%rdi),%r8\nqc 100(%r8),%ymm5\nqc 100(%rax),%ymm3\n"
"zd 5,0,13\nzd 5,12,1\nzd 3,0,6\nzd 3,12,7\n"
"qc 8(%rcx),%ymm5\nza 5,11,3\nqf %ymm6,192(%rdx)\nqc -28(%r8),%ymm6\n"
"v3a %ymm5,%ymm14,%ymm5\nzd 6,12,3\nzd 6,0,5\nqf %ymm7,224(%rdx)\n"
"qc 16(%rcx),%ymm7\nqc -28(%rax),%ymm6\nzd 6,0,10\nzd 6,12,9\n"
"qc 36(%r8),%ymm6\nqf %ymm9,96(%rdx)\nqf %ymm10,64(%rdx)\nza 7,14,9\n"
"za 7,11,7\nzd 6,0,9\nzd 6,12,7\nqc -92(%rax),%ymm10\n"
"zd 10,12,8\nzd 10,0,4\nv3f %ymm4,0(%rdx)\nqc -32(%r8),%ymm4\n"
"qc 0(%rcx),%ymm10\nza 10,14,14\nv3a %ymm10,%ymm11,%ymm10\nqc -92(%r8),%ymm11\n"
"zd 11,12,10\nzd 11,0,14\nqc 96(%r8),%ymm11\nzd 11,2,1\n"
"zd 11,15,13\nqf %ymm8,32(%rdx)\nzd 4,15,5\nzd 4,2,3\n"
"qc 32(%r8),%ymm4\nzd 4,15,9\nzd 4,2,7\nqc 76(%r8),%ymm4\n"
"v3f 64(%rsi),%ymm11\nv3f 96(%rsi),%ymm12\nqc -96(%r8),%ymm8\nzd 8,15,14\n"
"zd 8,2,10\nzi 12,4,15\nzi 11,4,4\nqf 224(%rsi),%ymm6\n"
"qc 68(%r8),%ymm2\nv3f 192(%rsi),%ymm0\nzi 0,2,8\nzj 8,4,13\n"
"qc 4(%r8),%ymm4\nzi 6,2,8\nzj 8,15,1\nvsubps %ymm0,%ymm4,%ymm2\n"
"qc 12(%r8),%ymm15\nv3i %ymm11,%ymm15,%ymm8\nzi 6,4,4\nv3i %ymm12,%ymm15,%ymm15\n"
"zj 2,8,9\nqc -60(%r8),%ymm8\nqc -52(%r8),%ymm2\nzj 4,15,7\n"
"zi 0,8,15\nzi 11,2,4\nzj 15,4,5\nqc -124(%r8),%ymm15\n"
"zi 6,8,8\nvbroadcastss -116(%r8),%ymm4\nzi 12,2,2\nzj 2,8,3\n"
"zi 12,4,12\nv3i %ymm0,%ymm15,%ymm8\nqc -24(%r8),%ymm2\nv3i %ymm11,%ymm4,%ymm4\n"
"zi 6,15,6\nqf 256(%rsi),%ymm11\nqc 104(%r8),%ymm15\nzj 6,12,10\n"
"zj 8,4,14\nv3f 672(%rsi),%ymm8\nv3f 640(%rsi),%ymm4\nqc 40(%r8),%ymm12\n"
"v3f 384(%rsi),%ymm0\nzd 15,4,13\nzd 8,2,3\nzd 15,8,1\n"
"zd 12,8,7\nqc 80(%r8),%ymm6\nqc -88(%r8),%ymm15\nzd 12,4,9\n"
"zd 4,2,5\nzd 15,8,10\nqc 88(%r8),%ymm2\nqf 416(%rsi),%ymm12\n"
"zd 15,4,14\nzi 11,2,4\nzi 12,6,15\nzi 0,6,6\n"
"qc 24(%r8),%ymm8\nzj 6,4,13\nqf 288(%rsi),%ymm4\nzi 4,2,2\n"
"zj 2,15,1\nzi 4,8,2\nqc 16(%r8),%ymm6\nv3i %ymm12,%ymm6,%ymm15\n"
"v3i %ymm11,%ymm8,%ymm8\nzj 15,2,7\nzi 0,6,2\nqc -40(%r8),%ymm6\n"
"zj 2,8,9\nqc -48(%r8),%ymm2\nzi 11,6,15\nzi 0,2,8\n"
"zj 15,8,5\nzi 4,6,6\nzi 12,2,15\nqc -112(%r8),%ymm8\n"
"qc -104(%r8),%ymm2\nzj 15,6,3\nzi 11,2,6\nzi 12,8,15\n"
"zi 0,8,11\nzi 4,2,8\nzj 11,6,14\nqc -8(%r8),%ymm12\n"
"qc 108(%r8),%ymm0\nqf 736(%rsi),%ymm11\nv3f 704(%rsi),%ymm6\nzd 0,6,13\n"
"qc -20(%r8),%ymm4\nv3f 320(%rsi),%ymm2\nzj 15,8,10\nqc -84(%r8),%ymm8\n"
"{disp32} vbroadcastss 44(%r8),%ymm15\nzd 4,6,5\nzd 11,4,3\nqc 56(%r8),%ymm4\n"
"zd 0,11,1\nzd 15,11,7\nqf 928(%rsi),%ymm0\nzd 8,11,10\n"
"zd 15,6,9\nzd 8,6,14\nqc -72(%r8),%ymm11\nqc 120(%r8),%ymm15\n"
"v3f 896(%rsi),%ymm8\nv3f 448(%rsi),%ymm6\nzd 15,8,13\nzd 4,0,7\n"
"zd 15,0,1\nv3f 352(%rsi),%ymm15\nzd 8,12,5\nzd 8,4,9\n"
"qc 92(%r8),%ymm4\nzd 11,8,14\nzd 11,0,10\nzi 2,4,8\n"
"zd 0,12,3\nvmovups 480(%rsi),%ymm11\nqc 84(%r8),%ymm12\nzi 15,4,0\n"
"vsubps %ymm6,%ymm12,%ymm4\nzj 4,8,13\nqc 28(%r8),%ymm8\nzi 11,12,4\n"
"zj 0,4,1\nqc 20(%r8),%ymm4\nzi 15,8,12\nvsubps %ymm2,%ymm8,%ymm8\n"
"zi 6,4,0\nzi 11,4,4\nzj 12,4,7\nvbroadcastss -44(%r8),%ymm4\n"
"zi 11,4,12\nzj 8,0,9\nqc -36(%r8),%ymm8\nzi 2,8,0\n"
"zi 6,4,4\nzj 0,4,5\nvmovups 32(%rsi),%ymm4\nqc -108(%r8),%ymm0\n"
"zi 11,0,11\nzi 15,8,8\nzi 6,0,6\nqc -100(%r8),%ymm0\n"
"zj 8,12,3\nzi 2,0,2\nzi 15,0,12\nqc 116(%r8),%ymm15\n"
"qf 832(%rsi),%ymm0\nqf 864(%rsi),%ymm8\nzj 2,6,14\nqc 52(%r8),%ymm2\n"
"zd 15,8,1\nzd 15,0,13\nqf 128(%rsi),%ymm15\nzj 12,11,10\n"
"zd 2,8,7\nqc -76(%r8),%ymm11\nvbroadcastss 64(%r8),%ymm12\nqc -12(%r8),%ymm6\n"
"zd 6,0,5\nzd 6,8,3\nzi 15,12,6\nzd 2,0,9\n"
"zd 11,0,14\nqc 72(%r8),%ymm2\nqf 0(%rsi),%ymm0\nzd 11,8,10\n"
"zi 0,2,8\nzj 8,6,13\nv3f 160(%rsi),%ymm6\nv3i %ymm4,%ymm2,%ymm2\n"
"qc 8(%r8),%ymm11\nzi 6,12,8\nzj 2,8,1\nqc 0(%r8),%ymm2\n"
"zi 0,11,8\nzi 4,11,12\nzi 15,2,11\nzj 8,11,9\n"
"zi 6,2,2\nqc -64(%r8),%ymm8\nzj 12,2,7\nv3i %ymm15,%ymm8,%ymm2\n"
"qc -56(%r8),%ymm12\nzi 0,12,11\nzi 4,12,12\nzi 6,8,8\n"
"zj 11,2,5\nqc -128(%r8),%ymm2\nqc -120(%r8),%ymm11\nzj 12,8,3\n"
"zi 6,2,6\nzi 4,11,12\nqf 800(%rsi),%ymm8\nzi 0,11,11\n"
"zi 15,2,15\nzj 11,15,14\nzj 12,6,10\nqc 112(%r8),%ymm4\n"
"qf 768(%rsi),%ymm15\nqf 960(%rsi),%ymm11\nqc 48(%r8),%ymm0\nzd 4,15,13\n"
"zd 4,8,1\nqc -16(%r8),%ymm12\nzd 12,15,5\nzd 12,8,3\n"
"qf -96(%rcx),%ymm2\nzd 0,8,7\nqc 124(%r8),%ymm12\nqc -80(%r8),%ymm4\n"
"zd 0,15,9\nzd 4,8,10\nzd 4,15,14\nv3f 992(%rsi),%ymm4\n"
"zd 4,12,1\nzd 12,11,13\nqf -64(%rcx),%ymm12\nqf %ymm13,448(%rdx)\n"
"qc -24(%rcx),%ymm13\nza 13,2,0\nv3f %ymm1,480(%rdx)\nqc -4(%r8),%ymm1\n"
"lea  0x280(%rdi),%rax\nza 13,12,6\nqc -4(%rax),%ymm13\nzd 13,11,6\n"
"zd 13,4,0\nzd 1,4,3\nzd 1,11,5\nqf %ymm5,320(%rdx)\n"
"qf %ymm3,352(%rdx)\nqc -32(%rcx),%ymm3\nv3a %ymm3,%ymm2,%ymm5\nza 3,12,13\n"
"qc -68(%rax),%ymm1\nzd 1,11,13\nzd 1,4,5\nvbroadcastss -16(%rcx),%ymm1\n"
"qc 60(%r8),%ymm3\nzd 3,11,9\nzd 3,4,7\nqf %ymm7,416(%rdx)\n"
"qf %ymm9,384(%rdx)\nqc 60(%rax),%ymm9\nza 1,12,3\nza 1,2,7\n"
"zd 9,11,3\nzd 9,4,7\nqc -68(%r8),%ymm9\nzd 9,11,14\n"
"zd 9,4,10\nv3f %ymm14,256(%rdx)\nqc -8(%rcx),%ymm9\nv3f %ymm10,288(%rdx)\n"
"qc -16(%rax),%ymm10\nza 9,12,14\nqc 124(%rax),%ymm12\nza 9,2,9\n"
"qc -80(%rax),%ymm1\nzd 12,11,14\nzd 12,4,9\nzd 10,8,0\n"
"zd 10,15,6\nzd 1,8,5\nzd 1,15,13\nqc -36(%rax),%ymm2\n"
"qc 48(%rax),%ymm11\nzd 11,8,7\nqf 320(%rsi),%ymm1\nqc 112(%rax),%ymm10\n"
"zd 11,15,3\nzd 10,15,14\nzd 10,8,9\nqf 352(%rsi),%ymm11\n"
"qc -44(%rax),%ymm12\nv3f 480(%rsi),%ymm10\nv3f 448(%rsi),%ymm8\nv3i %ymm1,%ymm2,%ymm15\n"
"zi 8,12,4\nzj 4,15,6\nzi 10,12,4\nzi 11,2,15\n"
"qc 20(%rax),%ymm2\nzi 8,2,12\nzj 4,15,0\nqc 28(%rax),%ymm4\n"
"v3i %ymm1,%ymm4,%ymm15\nzi 11,4,4\nzi 10,2,2\nzj 2,4,7\n"
"qc -108(%rax),%ymm4\nqc -100(%rax),%ymm2\nzj 12,15,3\nzi 8,4,15\n"
"v3i %ymm1,%ymm2,%ymm12\nzj 15,12,13\nqc 84(%rax),%ymm12\nzi 10,4,15\n"
"qc 92(%rax),%ymm4\nzi 11,2,2\nzj 15,2,5\nqc -72(%rax),%ymm2\n"
"v3i %ymm1,%ymm4,%ymm15\nzi 10,12,10\nzi 8,12,12\nzi 11,4,11\n"
"v3f 0(%rsi),%ymm1\nqc -8(%rax),%ymm8\nzj 11,10,9\nzj 12,15,14\n"
"qf 928(%rsi),%ymm10\nv3f 896(%rsi),%ymm4\nqc 120(%rax),%ymm15\nqc 56(%rax),%ymm11\n"
"zd 11,10,7\nzd 11,4,3\nzd 15,4,14\nzd 8,4,6\n"
"zd 8,10,0\nzd 10,2,5\nqf 128(%rsi),%ymm8\nzd 4,2,13\n"
"qc -64(%rax),%ymm12\nqc -56(%rax),%ymm11\nqf 160(%rsi),%ymm2\nzd 15,10,9\n"
"zi 8,12,10\nv3i %ymm2,%ymm12,%ymm15\nv3i %ymm1,%ymm11,%ymm12\nqc 8(%rax),%ymm4\n"
"zj 10,12,6\nqf 32(%rsi),%ymm10\nv3i %ymm10,%ymm11,%ymm11\nzj 11,15,0\n"
"zi 10,4,12\nqc 0(%rax),%ymm11\nzi 2,11,15\nv3i %ymm1,%ymm4,%ymm4\n"
"zj 15,12,7\nzi 8,11,11\nqc -120(%rax),%ymm12\nzj 4,11,3\n"
"qc -128(%rax),%ymm11\nzi 8,11,4\nv3i %ymm10,%ymm12,%ymm15\nv3i %ymm1,%ymm12,%ymm12\n"
"v3i %ymm2,%ymm11,%ymm11\nzj 11,15,5\nzj 4,12,13\nqc 64(%rax),%ymm11\n"
"vbroadcastss 72(%rax),%ymm12\nv3i %ymm1,%ymm12,%ymm15\nzi 8,11,8\nv3i %ymm10,%ymm12,%ymm10\n"
"zj 8,15,14\nqc 32(%rax),%ymm15\nv3i %ymm2,%ymm11,%ymm11\nqc -24(%rax),%ymm8\n"
"qf 640(%rsi),%ymm1\nqf 672(%rsi),%ymm12\nv3f 544(%rsi),%ymm4\nvbroadcastss -88(%rax),%ymm2\n"
"zj 11,10,9\nzd 8,1,6\nqc 96(%rax),%ymm10\nzd 8,12,0\n"
"qc 104(%rax),%ymm11\nqc 40(%rax),%ymm8\nzd 2,12,5\nzd 2,1,13\n"
"zd 8,12,7\nqc -32(%rax),%ymm2\nzd 11,12,9\nzd 8,1,3\n"
"zd 11,1,14\nqf 64(%rsi),%ymm11\nqc -96(%rax),%ymm12\nqf 192(%rsi),%ymm1\n"
"v3f 512(%rsi),%ymm8\nzd 8,2,6\nzd 2,4,0\nzd 8,15,3\n"
"zd 8,10,14\nzd 4,15,7\nv3f 96(%rsi),%ymm2\nzd 12,8,13\n"
"zd 12,4,5\nqc -52(%rax),%ymm15\nzi 11,15,8\nzd 10,4,9\n"
"qf 224(%rsi),%ymm10\nzi 2,15,15\nqc -60(%rax),%ymm12\nzi 1,12,4\n"
"zj 4,8,6\nzi 10,12,4\nqc 12(%rax),%ymm12\nzj 15,4,0\n"
"qc 4(%rax),%ymm15\nzi 2,12,4\nzi 11,12,12\nzi 10,15,8\n"
"zi 1,15,15\nzj 4,8,7\nqc -124(%rax),%ymm8\nzi 10,8,4\n"
"zi 1,8,8\nzj 12,15,3\nqc -116(%rax),%ymm12\nzi 11,12,15\n"
"zj 15,8,13\nqc 68(%rax),%ymm8\nzi 2,12,15\nqc 52(%rax),%ymm12\n"
"zi 10,8,10\nzi 1,8,1\nzj 15,4,5\nqc 76(%rax),%ymm4\n"
"v3i %ymm11,%ymm4,%ymm8\nzi 2,4,2\nv3f 832(%rsi),%ymm15\nqc -12(%rax),%ymm11\n"
"v3f 864(%rsi),%ymm4\nzj 8,1,14\nqf 288(%rsi),%ymm1\nzd 11,4,0\n"
"zj 2,10,9\nzd 4,12,7\nzd 11,15,6\nqf 384(%rsi),%ymm10\n"
"qc -76(%rax),%ymm8\nqc -48(%rax),%ymm11\nzd 8,15,13\nzd 15,12,3\n"
"qc 116(%rax),%ymm2\nzd 2,15,14\nqc -40(%rax),%ymm12\nzi 10,11,15\n"
"zd 8,4,5\nqf 256(%rsi),%ymm8\nzd 2,4,9\nzi 8,12,4\n"
"qf 416(%rsi),%ymm2\nzj 4,15,6\nzi 1,12,4\nqc 24(%rax),%ymm12\n"
"zi 2,11,15\nzj 4,15,0\nzi 8,12,11\nzi 1,12,4\n"
"qc 16(%rax),%ymm12\nzi 10,12,15\nzj 11,15,3\nv3i %ymm2,%ymm12,%ymm15\n"
"qc -112(%rax),%ymm11\nzj 4,15,7\nzi 10,11,15\nqc -104(%rax),%ymm12\n"
"zi 8,12,4\nzj 4,15,13\nzi 2,11,15\nzi 1,12,4\n"
"qc 80(%rax),%ymm11\nv3i %ymm2,%ymm11,%ymm2\nzj 4,15,5\nvbroadcastss 88(%rax),%ymm12\n"
"v3i %ymm1,%ymm12,%ymm4\nv3i %ymm8,%ymm12,%ymm15\nzi 10,11,11\nv3f 608(%rsi),%ymm10\n"
"zj 15,11,14\nzj 4,2,9\nqf 576(%rsi),%ymm2\nqc -28(%rax),%ymm15\n"
"qf 704(%rsi),%ymm8\nvbroadcastss 36(%rax),%ymm12\nzd 15,10,0\nqc -92(%rax),%ymm11\n"
"zd 12,10,7\nzd 11,2,13\nzd 11,10,5\nqf -64(%rcx),%ymm11\n"
"qc -20(%rax),%ymm1\nzd 12,2,3\nqc 100(%rax),%ymm12\nzd 12,10,9\n"
"zd 12,2,14\nv3f 736(%rsi),%ymm12\nzd 12,1,0\nzd 1,8,6\n"
"qc 768(%rdx),%ymm4\nzd 15,2,6\nv3f %ymm0,608(%rdx)\nv3f -96(%rcx),%ymm15\n"
"qc -84(%rax),%ymm0\nlea  0x380(%rdi),%r8\nqc -84(%r8),%ymm1\nv3f %ymm6,576(%rdx)\n"
"v3a %ymm4,%ymm11,%ymm6\nza 15,4,4\nzd 1,12,4\nzd 1,8,6\n"
"zd 0,12,5\nzd 0,8,13\nqf %ymm5,544(%rdx)\nqc 792(%rdx),%ymm5\n"
"vbroadcastss 108(%r8),%ymm1\nza 5,11,0\nv3a %ymm5,%ymm15,%ymm5\nqf %ymm13,512(%rdx)\n"
"zd 1,8,0\nzd 1,12,5\nqc 784(%rdx),%ymm13\nqc 44(%rax),%ymm1\n"
"zd 1,12,7\nzd 1,8,3\nqf %ymm3,640(%rdx)\nqf %ymm7,672(%rdx)\n"
"za 13,15,7\nqc 44(%r8),%ymm3\nza 13,11,13\nzd 3,8,13\n"
"zd 3,12,7\nqc 108(%rax),%ymm3\nzd 3,12,9\nzd 3,8,14\n"
"v3f %ymm14,704(%rdx)\nqc 776(%rdx),%ymm3\nv3f %ymm9,736(%rdx)\nqc 36(%r8),%ymm9\n"
"v3a %ymm3,%ymm11,%ymm11\nzd 9,2,13\nzd 9,10,7\nqc -20(%r8),%ymm14\n"
"qc -92(%r8),%ymm9\nv3a %ymm3,%ymm15,%ymm15\nzd 14,12,15\nzd 14,8,11\n"
"zd 9,2,6\nzd 9,10,4\nqc 100(%r8),%ymm8\nvmovups 128(%rsi),%ymm9\n"
"{disp32} vbroadcastss -28(%r8),%ymm1\nzd 8,2,0\nzd 8,10,5\nqf 160(%rsi),%ymm12\n"
"qc -128(%r8),%ymm14\nzd 1,10,15\nzd 1,2,11\nqc -120(%r8),%ymm3\n"
"qf 32(%rsi),%ymm10\nzi 9,14,2\nv3f 0(%rsi),%ymm8\nzi 8,3,1\n"
"zj 1,2,6\nzi 12,14,14\nqc 8(%r8),%ymm2\nzi 10,3,1\n"
"qc 0(%r8),%ymm3\nzj 1,14,4\nv3i %ymm8,%ymm2,%ymm14\nzi 10,2,2\n"
"zi 12,3,1\nzi 9,3,3\nzj 2,1,7\nzj 3,14,13\n"
"qc 72(%r8),%ymm14\nqc 64(%r8),%ymm3\nzi 8,14,2\nzi 9,3,1\n"
"zj 2,1,0\nqc -56(%r8),%ymm2\nzi 10,14,14\nqc -64(%r8),%ymm1\n"
"zi 12,3,3\nzj 14,3,5\nzi 12,1,3\nqc 120(%r8),%ymm14\n"
"zi 10,2,12\nzi 8,2,10\nqf 256(%rsi),%ymm8\nzi 9,1,9\n"
"qf 928(%rsi),%ymm2\nzj 12,3,15\nzj 10,9,11\nqc -72(%r8),%ymm9\n"
"qf 896(%rsi),%ymm3\nqc 56(%r8),%ymm10\nv3f 384(%rsi),%ymm12\nzd 9,3,6\n"
"zd 10,3,13\nzd 9,2,4\nzd 10,2,7\nqc -8(%r8),%ymm1\n"
"qc -112(%r8),%ymm9\nzd 3,14,0\nzd 2,14,5\nzd 1,2,15\n"
"qc -104(%r8),%ymm2\nv3f 416(%rsi),%ymm14\nzd 1,3,11\nzi 8,2,10\n"
"v3i %ymm14,%ymm9,%ymm3\nzi 12,9,1\nqc 24(%r8),%ymm9\nzj 1,10,6\n"
"v3f 288(%rsi),%ymm10\nv3i %ymm10,%ymm2,%ymm2\nzj 2,3,4\nzi 10,9,2\n"
"qc 16(%r8),%ymm3\nzi 14,3,1\nzi 8,9,9\nzj 1,2,7\n"
"zi 12,3,1\nqc 88(%r8),%ymm3\nzj 1,9,13\nqc 80(%r8),%ymm2\n"
"zi 12,2,9\nzi 14,2,2\nzi 10,3,1\nzi 8,3,3\n"
"zj 9,3,0\nqc -48(%r8),%ymm3\nqc -40(%r8),%ymm9\nzj 2,1,5\n"
"zi 8,9,2\nzi 14,3,14\nzi 12,3,3\nv3i %ymm10,%ymm9,%ymm10\n"
"zj 3,2,11\nqc -68(%r8),%ymm3\nqf 960(%rsi),%ymm1\nqc 112(%r8),%ymm2\n"
"qf 992(%rsi),%ymm8\nzd 3,1,6\nqc 124(%r8),%ymm9\nqf 192(%rsi),%ymm12\n"
"zj 10,14,15\nqc 60(%r8),%ymm10\nzd 8,9,5\nzd 9,1,0\n"
"qf 800(%rsi),%ymm9\nqc -4(%r8),%ymm14\nzd 3,8,4\nzd 10,8,7\n"
"qc -80(%r8),%ymm3\nzd 14,8,15\nqc -16(%r8),%ymm8\nzd 14,1,11\n"
"zd 10,1,13\nqc 48(%r8),%ymm10\nqf 768(%rsi),%ymm14\nzd 10,9,7\n"
"zd 3,9,4\nqf 64(%rsi),%ymm1\nzd 14,3,6\nv3f 224(%rsi),%ymm3\n"
"zd 14,2,0\nzd 8,14,11\nzd 10,14,13\nzd 9,2,5\n"
"qc -124(%r8),%ymm10\nzi 12,10,2\nzd 8,9,15\nv3f 96(%rsi),%ymm8\n"
"qc -116(%r8),%ymm9\nvsubps %ymm3,%ymm10,%ymm10\nvsubps %ymm1,%ymm9,%ymm14\nzj 14,2,6\n"
"qc 4(%r8),%ymm2\nzi 8,9,9\nzj 10,9,4\nvbroadcastss 12(%r8),%ymm14\n"
"zi 12,2,10\nzi 3,2,9\nzi 8,14,2\nzi 1,14,14\n"
"zj 9,2,7\nqc 76(%r8),%ymm9\nzi 8,9,2\nzj 10,14,13\n"
"qc 68(%r8),%ymm10\nv3i %ymm12,%ymm10,%ymm14\nvsubps %ymm1,%ymm9,%ymm9\nzj 14,9,0\n"
"qc -52(%r8),%ymm9\nzi 1,9,1\nvsubps %ymm3,%ymm10,%ymm14\nzj 14,2,5\n"
"qc 40(%r8),%ymm10\nqc -60(%r8),%ymm14\nzi 8,9,2\nqf 640(%rsi),%ymm9\n"
"qc -88(%r8),%ymm8\nzi 12,14,12\nzi 3,14,3\nvmovups 672(%rsi),%ymm14\n"
"zj 12,1,11\nqf 352(%rsi),%ymm1\nqf 448(%rsi),%ymm12\nzj 3,2,15\n"
"zd 8,14,4\nzd 8,9,6\nzd 14,10,7\nqc -24(%r8),%ymm3\n"
"qc -108(%r8),%ymm8\nqc 104(%r8),%ymm2\nzd 2,9,0\nzd 10,9,13\n"
"zi 12,8,10\nzd 2,14,5\nzd 3,9,11\nqc -100(%r8),%ymm9\n"
"qf 320(%rsi),%ymm2\nzd 3,14,15\nzi 2,9,14\nvsubps %ymm1,%ymm9,%ymm3\n"
"vmovups 480(%rsi),%ymm9\nzj 14,10,6\nqc 28(%r8),%ymm14\nzi 9,8,10\n"
"zj 3,10,4\nvsubps %ymm2,%ymm14,%ymm10\nvsubps %ymm1,%ymm14,%ymm14\nqc 20(%r8),%ymm8\n"
"zi 12,8,3\nzj 10,3,13\nzi 9,8,10\nqc 84(%r8),%ymm3\n"
"zj 14,10,7\nzi 12,3,10\nqc 92(%r8),%ymm8\nzi 9,3,14\n"
"zi 1,8,3\nzi 2,8,8\nzj 8,10,0\nqc -44(%r8),%ymm10\n"
"qc -36(%r8),%ymm8\nzj 3,14,5\nzi 1,8,3\nzi 9,10,14\n"
"v3i %ymm12,%ymm10,%ymm1\nqf 864(%rsi),%ymm9\nqc -76(%r8),%ymm12\nv3i %ymm2,%ymm8,%ymm8\n"
"v3f 832(%rsi),%ymm2\nqc 52(%r8),%ymm10\nzj 8,1,11\nzj 3,14,15\n"
"zd 12,9,4\nzd 12,2,6\nqf .Lk(%rip),%ymm3\n{vex3} vpaddd -96(%rcx),%ymm3,%ymm14\n"
"zd 10,2,13\nzd 9,10,7\nqc 116(%r8),%ymm10\n{vex3} vpaddd -64(%rcx),%ymm3,%ymm8\n"
"qc -12(%r8),%ymm1\nzd 10,2,0\nvpsubd -32(%rcx),%ymm8,%ymm3\nqf 544(%rsi),%ymm12\n"
"zd 1,2,11\nvpsubd 768(%rdx),%ymm14,%ymm8\nzd 1,9,15\nqc 96(%r8),%ymm1\n"
"qc -96(%r8),%ymm2\nvpsubd 0(%rcx),%ymm14,%ymm14\nzd 2,12,4\nzd 10,9,5\n"
"qf 512(%rsi),%ymm9\nv3f %ymm4,800(%rdx)\nvpor %ymm8,%ymm3,%ymm10\nvbroadcastss 32(%r8),%ymm4\n"
"vpor %ymm10,%ymm14,%ymm10\nzd 2,9,6\nzd 1,12,5\nzd 4,9,13\n"
"qf %ymm5,32(%rcx)\nvptest 32+.Lk(%rip),%ymm10\nqc -32(%r8),%ymm3\nzd 3,12,15\n"
"zd 3,9,11\nqf %ymm15,-96(%rcx)\nzd 9,1,0\nzd 4,12,7\n"
"qf %ymm11,-128(%rcx)\nqf %ymm0,0(%rcx)\nqf %ymm13,-64(%rcx)\nqf %ymm7,-32(%rcx)\n"
"qf %ymm6,768(%rdx)\njnz .Lrec\nvzeroupper\nret\n"
".org challenge_gemm+0x1940,0x90\n.Lodd:\n"
"qf 608(%rsi),%ymm5\nlea  0x80(%rdi),%rax\nqf 576(%rsi),%ymm2\nqc 36(%rax),%ymm1\n"
"qc (44)(%rdi),%ymm0\nvmulps %ymm1,%ymm2,%ymm13\nqc (36)(%rdi),%ymm4\nqg %ymm1,%ymm5,%ymm1\n"
"qc 100(%rax),%ymm6\nqg %ymm4,%ymm5,%ymm8\nqg %ymm6,%ymm5,%ymm7\nqg %ymm6,%ymm2,%ymm6\n"
"vbroadcastss (100)(%rdi),%ymm9\n.byte 0x0f,0x1f,0x40,0x00\nqg %ymm2,%ymm9,%ymm10\nqg %ymm5,%ymm9,%ymm9\n"
"qg %ymm4,%ymm2,%ymm4\nqf 704(%rsi),%ymm11\nqf 736(%rsi),%ymm12\nqc 108(%rax),%ymm3\n"
"zd 12,0,8\nvbroadcastss 44(%rax),%ymm14\nzd 14,11,13\nzd 11,0,4\n"
"qc (108)(%rdi),%ymm0\nzd 0,12,9\nzd 3,11,6\nzd 0,11,10\n"
"v3g %ymm11,%ymm2,%ymm0\nzd 3,12,7\nqf (352)(%rdi),%ymm11\nv3g %ymm12,%ymm5,%ymm5\n"
"zd 12,14,1\nqf (288)(%rdi),%ymm14\nqb $204,%ymm11,%ymm14,%ymm12\nqh $5,%ymm11,%ymm14,%ymm2\n"
"qg %ymm2,%ymm12,%ymm15\nqc 48(%rax),%ymm11\nqf (416)(%rdi),%ymm12\nqf (480)(%rdi),%ymm2\n"
"qb $204,%ymm2,%ymm12,%ymm14\nvshufpd $5,%ymm2,%ymm12,%ymm12\nqg %ymm12,%ymm14,%ymm12\nqc -80(%rax),%ymm14\n"
"qb $240,%ymm12,%ymm15,%ymm2\nvperm2f128 $33,%ymm12,%ymm15,%ymm15\nqf 800(%rsi),%ymm12\n.byte 0x0f,0x1f,0x40,0x00\n"
"za 15,2,15\nqe %ymm15,%ymm2\n{disp32} vbroadcastss 112(%rax),%ymm3\nzd 14,12,8\n"
"zd 3,12,7\nza 15,2,2\nlea  0x3c0(%rdx),%rcx\nv3f 768(%rsi),%ymm15\n"
"qf %ymm2,0(%rcx)\nqf 928(%rsi),%ymm2\nzd 15,3,6\nzd 12,11,1\n"
"zd 15,14,4\nqc -16(%rax),%ymm14\nqf 896(%rsi),%ymm3\nzd 14,12,9\n"
"zd 14,15,10\nzd 15,11,13\nzd 2,12,5\nzd 3,15,0\n"
"qc -8(%rax),%ymm11\nqf (544)(%rdi),%ymm14\nzd 11,2,9\nqc 120(%rax),%ymm15\n"
"qc 56(%rax),%ymm12\nzd 15,2,7\nzd 12,3,13\nzd 11,3,10\n"
"zd 12,2,1\nzd 15,3,6\nqf (608)(%rdi),%ymm11\nqc -72(%rax),%ymm15\n"
"zd 15,3,4\nzd 15,2,8\nqf (672)(%rdi),%ymm2\nqc 52(%rax),%ymm12\n"
"qb $204,%ymm11,%ymm14,%ymm15\nqh $5,%ymm11,%ymm14,%ymm11\nqg %ymm11,%ymm15,%ymm11\nv3f (736)(%rdi),%ymm14\n"
"qf 832(%rsi),%ymm3\nqh $5,%ymm14,%ymm2,%ymm15\nqb $204,%ymm14,%ymm2,%ymm2\nqg %ymm2,%ymm15,%ymm15\n"
"v3f 864(%rsi),%ymm14\nzd 3,12,13\nqb $240,%ymm15,%ymm11,%ymm2\nvperm2f128 $33,%ymm15,%ymm11,%ymm11\n"
"za 11,2,11\nqe %ymm11,%ymm15\nza 11,15,15\nqc -76(%rax),%ymm11\n"
"zd 14,12,1\nqc 60(%rax),%ymm12\nqc 116(%rax),%ymm2\nzd 2,3,6\n"
"qf %ymm15,-32(%rcx)\nzd 11,3,4\nqc -12(%rax),%ymm15\nzd 15,14,9\n"
"zd 2,14,7\nzd 11,14,8\nqf 992(%rsi),%ymm11\nqf 960(%rsi),%ymm2\n"
"zd 15,3,10\nzd 2,3,0\nzd 11,12,1\nqc -4(%rax),%ymm15\n"
"qc 124(%rax),%ymm3\nshld  $0x1,%rcx,%r11\nzd 15,2,10\nzd 2,12,13\n"
"zd 15,11,9\nqf (800)(%rdi),%ymm12\nzd 3,11,7\nzd 3,2,6\n"
"qf 640(%rsi),%ymm15\nqc -68(%rax),%ymm3\nzd 3,2,4\nzd 3,11,8\n"
"v3f (992)(%rdi),%ymm3\nzd 11,14,5\nqf (864)(%rdi),%ymm2\nqf (928)(%rdi),%ymm11\n"
"qh $5,%ymm2,%ymm12,%ymm14\nqb $204,%ymm2,%ymm12,%ymm12\nqh $5,%ymm3,%ymm11,%ymm2\nqg %ymm14,%ymm12,%ymm12\n"
"qb $204,%ymm3,%ymm11,%ymm14\nqf 512(%rsi),%ymm3\nv3g %ymm14,%ymm2,%ymm2\nqb $240,%ymm2,%ymm12,%ymm11\n"
"vperm2f128 $33,%ymm2,%ymm12,%ymm2\nza 2,11,12\nv3e %ymm12,%ymm2\nqc -96(%rax),%ymm14\n"
"za 12,2,2\nqc -32(%rax),%ymm12\nqf 544(%rsi),%ymm11\nqf %ymm2,768(%rdx)\n"
"qc 32(%rax),%ymm2\nzd 2,3,13\nzd 12,3,10\nzd 12,11,9\n"
"v3f 672(%rsi),%ymm12\nzd 2,11,1\nqc 96(%rax),%ymm2\nzd 2,3,6\n"
"zd 14,3,4\nzd 2,11,7\nzd 14,11,8\nqc 40(%rax),%ymm14\n"
"zd 14,12,1\nqc -24(%rax),%ymm2\nzd 14,15,13\nqc 104(%rax),%ymm14\n"
"zd 2,15,10\nzd 14,15,6\nzd 14,12,7\nzd 3,15,0\n"
"vbroadcastss -88(%rax),%ymm3\nzd 2,12,9\nv3f 384(%rsi),%ymm14\nzd 3,15,4\n"
"qf %ymm0,-64(%rcx)\nzd 3,12,8\nzd 12,11,5\nqf %ymm5,-96(%rcx)\n"
"qc 88(%rax),%ymm5\nqf 416(%rsi),%ymm12\nqc 24(%rax),%ymm3\nzd 3,12,1\n"
"zd 3,14,13\nzd 5,12,7\nzd 5,14,6\nqc -40(%rax),%ymm15\n"
"vbroadcastss -108(%rax),%ymm5\nqc -104(%rax),%ymm11\nzd 15,14,10\nzd 15,12,9\n"
"qf 320(%rsi),%ymm3\nzd 11,14,4\nqf 352(%rsi),%ymm2\nqc -44(%rax),%ymm0\n"
"zd 11,12,8\nqc 84(%rax),%ymm12\nzd 2,5,8\nvbroadcastss 12(%rax),%ymm11\n"
"qc 20(%rax),%ymm14\nzd 14,3,13\nzd 14,2,1\nzd 12,3,6\n"
"qf 192(%rsi),%ymm14\nzd 0,3,10\nzd 14,11,13\nqf 224(%rsi),%ymm15\n"
"zd 12,2,7\nzd 5,3,4\nvbroadcastss -52(%rax),%ymm3\nqc -116(%rax),%ymm5\n"
"qc 76(%rax),%ymm12\nzd 3,15,9\nzd 15,11,1\nzd 3,14,10\n"
"qf 256(%rsi),%ymm11\nzd 12,14,6\nzd 5,15,8\nzd 5,14,4\n"
"vmovups 288(%rsi),%ymm14\nqc 16(%rax),%ymm5\nzd 12,15,7\nzd 0,2,9\n"
"zd 5,11,13\nzd 14,5,1\nqc 92(%rax),%ymm2\nqc 80(%rax),%ymm5\n"
"vbroadcastss -56(%rax),%ymm12\nqc -48(%rax),%ymm3\nqc 8(%rax),%ymm0\nzd 3,14,9\n"
"qc -112(%rax),%ymm15\nzd 15,11,4\nzd 15,14,8\nqf 160(%rsi),%ymm15\n"
"zd 3,11,10\nzd 5,14,7\nqf 128(%rsi),%ymm3\nqc 72(%rax),%ymm14\n"
"zd 15,0,1\nzd 5,11,6\nqc -120(%rax),%ymm11\nqc 28(%rax),%ymm5\n"
"zd 15,12,9\nzd 3,0,13\nzd 14,3,6\nzd 11,3,4\n"
"zd 14,15,7\nv3f 448(%rsi),%ymm14\nzd 14,5,13\nzd 11,15,8\n"
"qf 480(%rsi),%ymm11\nzd 11,5,1\nzd 14,2,6\nqf 0(%rsi),%ymm15\n"
"qc -100(%rax),%ymm0\nzd 3,12,10\nqc 64(%rax),%ymm12\nzd 0,14,4\n"
"zd 0,11,8\nqc -36(%rax),%ymm5\nzd 11,2,7\nzd 5,11,9\n"
"qf 32(%rsi),%ymm2\nqf 64(%rsi),%ymm0\nqc 0(%rax),%ymm11\nqc 4(%rax),%ymm3\n"
"zd 11,15,13\nzd 11,2,1\nzd 12,15,6\nzd 2,12,7\n"
"qc -64(%rax),%ymm11\nzd 11,15,10\nzd 11,2,9\nzd 5,14,10\n"
"qc -128(%rax),%ymm11\nzd 11,2,8\nqf 96(%rsi),%ymm12\nqf -64(%rcx),%ymm14\n"
"zd 11,15,4\nzd 12,3,1\nzd 3,0,13\nv3f %ymm1,160(%rdx)\n"
"qf %ymm13,128(%rdx)\nqc 24(%rcx),%ymm1\nza 1,14,13\nqf -96(%rcx),%ymm11\n"
"za 1,11,1\nlea  0x180(%rdi),%r8\nqc 68(%r8),%ymm5\nqc 68(%rax),%ymm3\n"
"zd 5,0,13\nzd 5,12,1\nzd 3,0,6\nzd 3,12,7\n"
"qc 8(%rcx),%ymm5\nza 5,11,3\nqf %ymm6,192(%rdx)\nqc -60(%r8),%ymm6\n"
"za 5,14,5\nzd 6,12,3\nzd 6,0,5\nqf %ymm7,224(%rdx)\n"
"qc 16(%rcx),%ymm7\nqc -60(%rax),%ymm6\nzd 6,0,10\nzd 6,12,9\n"
"qc 4(%r8),%ymm6\nqf %ymm9,96(%rdx)\nqf %ymm10,64(%rdx)\nza 7,14,9\n"
"za 7,11,7\nzd 6,0,9\nzd 6,12,7\nqc -124(%rax),%ymm10\n"
"zd 10,12,8\nzd 10,0,4\nv3f %ymm4,0(%rdx)\nqc -64(%r8),%ymm4\n"
"qc 0(%rcx),%ymm10\nza 10,14,14\nv3a %ymm10,%ymm11,%ymm10\nqc -124(%r8),%ymm11\n"
"zd 11,12,10\nzd 11,0,14\nqc 64(%r8),%ymm11\nzd 11,2,1\n"
"zd 11,15,13\nv3f %ymm8,32(%rdx)\nzd 4,15,5\nzd 4,2,3\n"
"qc 0(%r8),%ymm4\nzd 4,15,9\nzd 4,2,7\nqc 108(%r8),%ymm4\n"
"v3f 576(%rsi),%ymm11\nqf 608(%rsi),%ymm12\nqc -128(%r8),%ymm8\nzd 8,15,14\n"
"zd 8,2,10\nzi 12,4,15\nzi 11,4,4\nqf 736(%rsi),%ymm6\n"
"qc 100(%r8),%ymm2\nv3f 704(%rsi),%ymm0\nzi 0,2,8\nzj 8,4,13\n"
"qc 36(%r8),%ymm4\nzi 6,2,8\nzj 8,15,1\nvsubps %ymm0,%ymm4,%ymm2\n"
"qc 44(%r8),%ymm15\nv3i %ymm11,%ymm15,%ymm8\nzi 6,4,4\nv3i %ymm12,%ymm15,%ymm15\n"
"zj 2,8,9\nqc -28(%r8),%ymm8\nqc -20(%r8),%ymm2\nzj 4,15,7\n"
"zi 0,8,15\nzi 11,2,4\nzj 15,4,5\nqc -92(%r8),%ymm15\n"
"zi 6,8,8\nvbroadcastss -84(%r8),%ymm4\nzi 12,2,2\nzj 2,8,3\n"
"zi 12,4,12\nv3i %ymm0,%ymm15,%ymm8\nqc -56(%r8),%ymm2\nv3i %ymm11,%ymm4,%ymm4\n"
"zi 6,15,6\nqf 768(%rsi),%ymm11\nqc 72(%r8),%ymm15\nzj 6,12,10\n"
"zj 8,4,14\nv3f 160(%rsi),%ymm8\nv3f 128(%rsi),%ymm4\nqc 8(%r8),%ymm12\n"
"v3f 896(%rsi),%ymm0\nzd 15,4,13\nzd 8,2,3\nzd 15,8,1\n"
"zd 12,8,7\nqc 112(%r8),%ymm6\nqc -120(%r8),%ymm15\nzd 12,4,9\n"
"zd 4,2,5\nzd 15,8,10\nqc 120(%r8),%ymm2\nqf 928(%rsi),%ymm12\n"
"zd 15,4,14\nzi 11,2,4\nzi 12,6,15\nzi 0,6,6\n"
"qc 56(%r8),%ymm8\nzj 6,4,13\nqf 800(%rsi),%ymm4\nzi 4,2,2\n"
"zj 2,15,1\nzi 4,8,2\nqc 48(%r8),%ymm6\nv3i %ymm12,%ymm6,%ymm15\n"
"v3i %ymm11,%ymm8,%ymm8\nzj 15,2,7\nzi 0,6,2\nqc -8(%r8),%ymm6\n"
"zj 2,8,9\nqc -16(%r8),%ymm2\nzi 11,6,15\nv3i %ymm0,%ymm2,%ymm8\n"
"zj 15,8,5\nv3i %ymm4,%ymm6,%ymm6\nzi 12,2,15\nqc -80(%r8),%ymm8\n"
"qc -72(%r8),%ymm2\nzj 15,6,3\nzi 11,2,6\nzi 12,8,15\n"
"zi 0,8,11\nzi 4,2,8\nzj 11,6,14\nqc -40(%r8),%ymm12\n"
"qc 76(%r8),%ymm0\nqf 224(%rsi),%ymm11\nqf 192(%rsi),%ymm6\nzd 0,6,13\n"
"qc -52(%r8),%ymm4\nqf 832(%rsi),%ymm2\nzj 15,8,10\nqc -116(%r8),%ymm8\n"
"vbroadcastss 12(%r8),%ymm15\nzd 4,6,5\nzd 11,4,3\nqc 24(%r8),%ymm4\n"
"zd 0,11,1\nzd 15,11,7\nqf 416(%rsi),%ymm0\nzd 8,11,10\n"
"zd 15,6,9\nzd 8,6,14\nqc -104(%r8),%ymm11\nqc 88(%r8),%ymm15\n"
"vmovups 384(%rsi),%ymm8\nqf 960(%rsi),%ymm6\nzd 15,8,13\nzd 4,0,7\n"
"zd 15,0,1\nqf 864(%rsi),%ymm15\nzd 8,12,5\nzd 8,4,9\n"
"qc 124(%r8),%ymm4\nzd 11,8,14\nzd 11,0,10\nzi 2,4,8\n"
"zd 0,12,3\nv3f 992(%rsi),%ymm11\nqc 116(%r8),%ymm12\nzi 15,4,0\n"
"vsubps %ymm6,%ymm12,%ymm4\nzj 4,8,13\nqc 60(%r8),%ymm8\nzi 11,12,4\n"
"zj 0,4,1\nqc 52(%r8),%ymm4\nzi 15,8,12\nvsubps %ymm2,%ymm8,%ymm8\n"
"zi 6,4,0\nzi 11,4,4\nzj 12,4,7\nvbroadcastss -12(%r8),%ymm4\n"
"zi 11,4,12\nzj 8,0,9\nqc -4(%r8),%ymm8\nzi 2,8,0\n"
"zi 6,4,4\nzj 0,4,5\nv3f 544(%rsi),%ymm4\nqc -76(%r8),%ymm0\n"
"zi 11,0,11\nzi 15,8,8\nv3i %ymm6,%ymm0,%ymm6\nqc -68(%r8),%ymm0\n"
"zj 8,12,3\nzi 2,0,2\nzi 15,0,12\nqc 84(%r8),%ymm15\n"
"qf 320(%rsi),%ymm0\nv3f 352(%rsi),%ymm8\nzj 2,6,14\nqc 20(%r8),%ymm2\n"
"zd 15,8,1\nzd 15,0,13\nv3f 640(%rsi),%ymm15\nzj 12,11,10\n"
"zd 2,8,7\nqc -108(%r8),%ymm11\nvbroadcastss 96(%r8),%ymm12\nqc -44(%r8),%ymm6\n"
"zd 6,0,5\nzd 6,8,3\nzi 15,12,6\nzd 2,0,9\n"
"zd 11,0,14\nqc 104(%r8),%ymm2\nqf 512(%rsi),%ymm0\nzd 11,8,10\n"
"zi 0,2,8\nzj 8,6,13\nqf 672(%rsi),%ymm6\nv3i %ymm4,%ymm2,%ymm2\n"
"qc 40(%r8),%ymm11\nzi 6,12,8\nzj 2,8,1\nqc 32(%r8),%ymm2\n"
"zi 0,11,8\nzi 4,11,12\nzi 15,2,11\nzj 8,11,9\n"
"zi 6,2,2\nqc -32(%r8),%ymm8\nzj 12,2,7\nv3i %ymm15,%ymm8,%ymm2\n"
"qc -24(%r8),%ymm12\nv3i %ymm0,%ymm12,%ymm11\nv3i %ymm4,%ymm12,%ymm12\nv3i %ymm6,%ymm8,%ymm8\n"
"zj 11,2,5\nqc -96(%r8),%ymm2\nqc -88(%r8),%ymm11\nzj 12,8,3\n"
"v3i %ymm6,%ymm2,%ymm6\nzi 4,11,12\nqf 288(%rsi),%ymm8\nzi 0,11,11\n"
"zi 15,2,15\nzj 11,15,14\nzj 12,6,10\nqc 80(%r8),%ymm4\n"
"qf 256(%rsi),%ymm15\nqf 448(%rsi),%ymm11\nqc 16(%r8),%ymm0\nzd 4,15,13\n"
"zd 4,8,1\nqc -48(%r8),%ymm12\nzd 12,15,5\nzd 12,8,3\n"
"v3f -96(%rcx),%ymm2\nzd 0,8,7\nqc 92(%r8),%ymm12\nqc -112(%r8),%ymm4\n"
"zd 0,15,9\nzd 4,8,10\nzd 4,15,14\nv3f 480(%rsi),%ymm4\n"
"zd 4,12,1\nzd 12,11,13\nqf -64(%rcx),%ymm12\nqf %ymm13,448(%rdx)\n"
"qc -24(%rcx),%ymm13\nza 13,2,0\nqf %ymm1,480(%rdx)\nqc -36(%r8),%ymm1\n"
"lea  0x280(%rdi),%rax\nza 13,12,6\nqc -36(%rax),%ymm13\nzd 13,11,6\n"
"zd 13,4,0\nzd 1,4,3\nzd 1,11,5\nv3f %ymm5,320(%rdx)\n"
"qf %ymm3,352(%rdx)\nqc -32(%rcx),%ymm3\nv3a %ymm3,%ymm2,%ymm5\nza 3,12,13\n"
"qc -100(%rax),%ymm1\nzd 1,11,13\nzd 1,4,5\nvbroadcastss -16(%rcx),%ymm1\n"
"qc 28(%r8),%ymm3\nzd 3,11,9\nzd 3,4,7\nv3f %ymm7,416(%rdx)\n"
"v3f %ymm9,384(%rdx)\nqc 28(%rax),%ymm9\nza 1,12,3\nza 1,2,7\n"
"zd 9,11,3\nzd 9,4,7\nqc -100(%r8),%ymm9\nzd 9,11,14\n"
"zd 9,4,10\nv3f %ymm14,256(%rdx)\nqc -8(%rcx),%ymm9\nv3f %ymm10,288(%rdx)\n"
"qc -48(%rax),%ymm10\nza 9,12,14\nqc 92(%rax),%ymm12\nza 9,2,9\n"
"zd 12,11,14\nqc -112(%rax),%ymm1\nzd 12,4,9\nzd 10,8,0\n"
"zd 10,15,6\nzd 1,8,5\nzd 1,15,13\nqc -4(%rax),%ymm2\n"
"qc 16(%rax),%ymm11\nzd 11,8,7\nqf 832(%rsi),%ymm1\nqc 80(%rax),%ymm10\n"
"zd 11,15,3\nzd 10,15,14\nzd 10,8,9\nqf 864(%rsi),%ymm11\n"
"qc -12(%rax),%ymm12\nqf 992(%rsi),%ymm10\nqf 960(%rsi),%ymm8\nzi 1,2,15\n"
"zi 8,12,4\nzj 4,15,6\nzi 10,12,4\nzi 11,2,15\n"
"qc 52(%rax),%ymm2\nzi 8,2,12\nzj 4,15,0\nqc 60(%rax),%ymm4\n"
"v3i %ymm1,%ymm4,%ymm15\nzi 11,4,4\nzi 10,2,2\nzj 2,4,7\n"
"qc -76(%rax),%ymm4\nqc -68(%rax),%ymm2\nzj 12,15,3\nzi 8,4,15\n"
"zi 1,2,12\nzj 15,12,13\nqc 116(%rax),%ymm12\nzi 10,4,15\n"
"qc 124(%rax),%ymm4\nzi 11,2,2\nzj 15,2,5\nqc -104(%rax),%ymm2\n"
"zi 1,4,15\nzi 10,12,10\nzi 8,12,12\nzi 11,4,11\n"
"qf 512(%rsi),%ymm1\nqc -40(%rax),%ymm8\nzj 11,10,9\nzj 12,15,14\n"
"qf 416(%rsi),%ymm10\nvmovups 384(%rsi),%ymm4\nqc 88(%rax),%ymm15\nqc 24(%rax),%ymm11\n"
"zd 11,10,7\nzd 11,4,3\nzd 15,4,14\nzd 8,4,6\n"
"zd 8,10,0\nzd 10,2,5\nv3f 640(%rsi),%ymm8\nzd 4,2,13\n"
"qc -32(%rax),%ymm12\nqc -24(%rax),%ymm11\nv3f 672(%rsi),%ymm2\nzd 15,10,9\n"
"zi 8,12,10\nzi 2,12,15\nzi 1,11,12\nqc 40(%rax),%ymm4\n"
"zj 10,12,6\nqf 544(%rsi),%ymm10\nv3i %ymm10,%ymm11,%ymm11\nzj 11,15,0\n"
"zi 10,4,12\nqc 32(%rax),%ymm11\nzi 2,11,15\nzi 1,4,4\n"
"zj 15,12,7\nzi 8,11,11\nqc -88(%rax),%ymm12\nzj 4,11,3\n"
"qc -96(%rax),%ymm11\nzi 8,11,4\nv3i %ymm10,%ymm12,%ymm15\nzi 1,12,12\n"
"zi 2,11,11\nzj 11,15,5\nzj 4,12,13\nqc 96(%rax),%ymm11\n"
"vbroadcastss 104(%rax),%ymm12\nvsubps %ymm1,%ymm12,%ymm15\nzi 8,11,8\nv3i %ymm10,%ymm12,%ymm10\n"
"zj 8,15,14\nqc 0(%rax),%ymm15\nv3i %ymm2,%ymm11,%ymm11\nqc -56(%rax),%ymm8\n"
"v3f 128(%rsi),%ymm1\nqf 160(%rsi),%ymm12\nqf 32(%rsi),%ymm4\nvbroadcastss -120(%rax),%ymm2\n"
"zj 11,10,9\nzd 8,1,6\nqc 64(%rax),%ymm10\nzd 8,12,0\n"
"qc 72(%rax),%ymm11\nqc 8(%rax),%ymm8\nzd 2,12,5\nzd 2,1,13\n"
"zd 8,12,7\nqc -64(%rax),%ymm2\nzd 11,12,9\nzd 8,1,3\n"
"zd 11,1,14\nqf 576(%rsi),%ymm11\nqc -128(%rax),%ymm12\nqf 704(%rsi),%ymm1\n"
"qf 0(%rsi),%ymm8\nzd 8,2,6\nzd 2,4,0\nzd 8,15,3\n"
"zd 8,10,14\nzd 4,15,7\nqf 608(%rsi),%ymm2\nzd 12,8,13\n"
"zd 12,4,5\nqc -20(%rax),%ymm15\nzi 11,15,8\nzd 10,4,9\n"
"qf 736(%rsi),%ymm10\nzi 2,15,15\nqc -28(%rax),%ymm12\nzi 1,12,4\n"
"zj 4,8,6\nzi 10,12,4\nqc 44(%rax),%ymm12\nzj 15,4,0\n"
"qc 36(%rax),%ymm15\nzi 2,12,4\nzi 11,12,12\nzi 10,15,8\n"
"zi 1,15,15\nzj 4,8,7\nqc -92(%rax),%ymm8\nzi 10,8,4\n"
"zi 1,8,8\nzj 12,15,3\nqc -84(%rax),%ymm12\nzi 11,12,15\n"
"zj 15,8,13\nqc 100(%rax),%ymm8\nzi 2,12,15\nqc 20(%rax),%ymm12\n"
"zi 10,8,10\nzi 1,8,1\nzj 15,4,5\nqc 108(%rax),%ymm4\n"
"v3i %ymm11,%ymm4,%ymm8\nzi 2,4,2\nqf 320(%rsi),%ymm15\nqc -44(%rax),%ymm11\n"
"v3f 352(%rsi),%ymm4\nzj 8,1,14\nv3f 800(%rsi),%ymm1\nzd 11,4,0\n"
"zj 2,10,9\nzd 4,12,7\nzd 11,15,6\nqf 896(%rsi),%ymm10\n"
"qc -108(%rax),%ymm8\nqc -16(%rax),%ymm11\nzd 8,15,13\nzd 15,12,3\n"
"qc 84(%rax),%ymm2\nzd 2,15,14\nqc -8(%rax),%ymm12\nzi 10,11,15\n"
"zd 8,4,5\nqf 768(%rsi),%ymm8\nzd 2,4,9\nzi 8,12,4\n"
"qf 928(%rsi),%ymm2\nzj 4,15,6\nzi 1,12,4\nqc 56(%rax),%ymm12\n"
"zi 2,11,15\nzj 4,15,0\nzi 8,12,11\nzi 1,12,4\n"
"qc 48(%rax),%ymm12\nzi 10,12,15\nzj 11,15,3\nzi 2,12,15\n"
"qc -80(%rax),%ymm11\nzj 4,15,7\nzi 10,11,15\nqc -72(%rax),%ymm12\n"
"zi 8,12,4\nzj 4,15,13\nv3i %ymm2,%ymm11,%ymm15\nzi 1,12,4\n"
"qc 112(%rax),%ymm11\nzi 2,11,2\nzj 4,15,5\nvbroadcastss 120(%rax),%ymm12\n"
"zi 1,12,4\nv3i %ymm8,%ymm12,%ymm15\nzi 10,11,11\nqf 96(%rsi),%ymm10\n"
"zj 15,11,14\nzj 4,2,9\nqf 64(%rsi),%ymm2\nqc -60(%rax),%ymm15\n"
"qf 192(%rsi),%ymm8\nvbroadcastss 4(%rax),%ymm12\nzd 15,10,0\nqc -124(%rax),%ymm11\n"
"zd 12,10,7\nzd 11,2,13\nzd 11,10,5\nqf -64(%rcx),%ymm11\n"
"qc -52(%rax),%ymm1\nzd 12,2,3\nqc 68(%rax),%ymm12\nzd 12,10,9\n"
"zd 12,2,14\nqf 224(%rsi),%ymm12\nzd 12,1,0\nzd 1,8,6\n"
"qc 768(%rdx),%ymm4\nzd 15,2,6\nqf %ymm0,608(%rdx)\nv3f -96(%rcx),%ymm15\n"
"qc -116(%rax),%ymm0\nlea  0x380(%rdi),%r8\nqc -116(%r8),%ymm1\nv3f %ymm6,576(%rdx)\n"
"v3a %ymm4,%ymm11,%ymm6\nza 15,4,4\nzd 1,12,4\nzd 1,8,6\n"
"zd 0,12,5\nzd 0,8,13\nqf %ymm5,544(%rdx)\nqc 792(%rdx),%ymm5\n"
"vbroadcastss 76(%r8),%ymm1\nza 5,11,0\nvaddps %ymm5,%ymm15,%ymm5\nqf %ymm13,512(%rdx)\n"
"zd 1,8,0\nzd 1,12,5\nqc 784(%rdx),%ymm13\nqc 12(%rax),%ymm1\n"
"zd 1,12,7\nzd 1,8,3\nv3f %ymm3,640(%rdx)\nqf %ymm7,672(%rdx)\n"
"za 13,15,7\nqc 12(%r8),%ymm3\nza 13,11,13\nzd 3,8,13\n"
"zd 3,12,7\nqc 76(%rax),%ymm3\nzd 3,12,9\nzd 3,8,14\n"
"v3f %ymm14,704(%rdx)\nqc 776(%rdx),%ymm3\nqf %ymm9,736(%rdx)\nqc 4(%r8),%ymm9\n"
"v3a %ymm3,%ymm11,%ymm11\nzd 9,2,13\nzd 9,10,7\nqc -52(%r8),%ymm14\n"
"qc -124(%r8),%ymm9\nv3a %ymm3,%ymm15,%ymm15\nzd 14,12,15\nzd 14,8,11\n"
"zd 9,2,6\nzd 9,10,4\nqc 68(%r8),%ymm8\nv3f 640(%rsi),%ymm9\n"
"vbroadcastss -60(%r8),%ymm1\nzd 8,2,0\nzd 8,10,5\nqf 672(%rsi),%ymm12\n"
"qc -96(%r8),%ymm14\nzd 1,10,15\nzd 1,2,11\nqc -88(%r8),%ymm3\n"
"v3f 544(%rsi),%ymm10\nzi 9,14,2\nqf 512(%rsi),%ymm8\nzi 8,3,1\n"
"zj 1,2,6\nzi 12,14,14\nqc 40(%r8),%ymm2\nzi 10,3,1\n"
"qc 32(%r8),%ymm3\nzj 1,14,4\nv3i %ymm8,%ymm2,%ymm14\nzi 10,2,2\n"
"zi 12,3,1\nzi 9,3,3\nzj 2,1,7\nzj 3,14,13\n"
"qc 104(%r8),%ymm14\nqc 96(%r8),%ymm3\nzi 8,14,2\nzi 9,3,1\n"
"zj 2,1,0\nqc -24(%r8),%ymm2\nzi 10,14,14\nqc -32(%r8),%ymm1\n"
"zi 12,3,3\nzj 14,3,5\nzi 12,1,3\nqc 88(%r8),%ymm14\n"
"zi 10,2,12\nzi 8,2,10\nv3f 768(%rsi),%ymm8\nzi 9,1,9\n"
"qf 416(%rsi),%ymm2\nzj 12,3,15\nzj 10,9,11\nqc -104(%r8),%ymm9\n"
"qf 384(%rsi),%ymm3\nqc 24(%r8),%ymm10\nqf 896(%rsi),%ymm12\nzd 9,3,6\n"
"zd 10,3,13\nzd 9,2,4\nzd 10,2,7\nqc -40(%r8),%ymm1\n"
"qc -80(%r8),%ymm9\nzd 3,14,0\nzd 2,14,5\nzd 1,2,15\n"
"qc -72(%r8),%ymm2\nv3f 928(%rsi),%ymm14\nzd 1,3,11\nzi 8,2,10\n"
"v3i %ymm14,%ymm9,%ymm3\nzi 12,9,1\nqc 56(%r8),%ymm9\nzj 1,10,6\n"
"v3f 800(%rsi),%ymm10\nv3i %ymm10,%ymm2,%ymm2\nzj 2,3,4\nzi 10,9,2\n"
"qc 48(%r8),%ymm3\nzi 14,3,1\nzi 8,9,9\nzj 1,2,7\n"
"zi 12,3,1\nqc 120(%r8),%ymm3\nzj 1,9,13\nqc 112(%r8),%ymm2\n"
"zi 12,2,9\nzi 14,2,2\nzi 10,3,1\nzi 8,3,3\n"
"zj 9,3,0\nqc -16(%r8),%ymm3\nqc -8(%r8),%ymm9\nzj 2,1,5\n"
"zi 8,9,2\nzi 14,3,14\nzi 12,3,3\nv3i %ymm10,%ymm9,%ymm10\n"
"zj 3,2,11\nqc -100(%r8),%ymm3\nqf 448(%rsi),%ymm1\nqc 80(%r8),%ymm2\n"
"qf 480(%rsi),%ymm8\nzd 3,1,6\nqc 92(%r8),%ymm9\nqf 704(%rsi),%ymm12\n"
"zj 10,14,15\nqc 28(%r8),%ymm10\nzd 8,9,5\nzd 9,1,0\n"
"qf 288(%rsi),%ymm9\nqc -36(%r8),%ymm14\nzd 3,8,4\nzd 10,8,7\n"
"qc -112(%r8),%ymm3\nzd 14,8,15\nqc -48(%r8),%ymm8\nzd 14,1,11\n"
"zd 10,1,13\nqc 16(%r8),%ymm10\nv3f 256(%rsi),%ymm14\nzd 10,9,7\n"
"zd 3,9,4\nv3f 576(%rsi),%ymm1\nzd 14,3,6\nv3f 736(%rsi),%ymm3\n"
"zd 14,2,0\nzd 8,14,11\nzd 10,14,13\nzd 9,2,5\n"
"qc -92(%r8),%ymm10\nzi 12,10,2\nzd 8,9,15\nv3f 608(%rsi),%ymm8\n"
"qc -84(%r8),%ymm9\nvsubps %ymm3,%ymm10,%ymm10\nvsubps %ymm1,%ymm9,%ymm14\nzj 14,2,6\n"
"qc 36(%r8),%ymm2\nzi 8,9,9\nzj 10,9,4\n{disp32} vbroadcastss 44(%r8),%ymm14\n"
"zi 12,2,10\nzi 3,2,9\nzi 8,14,2\nzi 1,14,14\n"
"zj 9,2,7\nqc 108(%r8),%ymm9\nzi 8,9,2\nzj 10,14,13\n"
"qc 100(%r8),%ymm10\nv3i %ymm12,%ymm10,%ymm14\nvsubps %ymm1,%ymm9,%ymm9\nzj 14,9,0\n"
"qc -20(%r8),%ymm9\nzi 1,9,1\nvsubps %ymm3,%ymm10,%ymm14\nzj 14,2,5\n"
"qc 8(%r8),%ymm10\nqc -28(%r8),%ymm14\nzi 8,9,2\nqf 128(%rsi),%ymm9\n"
"qc -120(%r8),%ymm8\nzi 12,14,12\nzi 3,14,3\nvmovups 160(%rsi),%ymm14\n"
"zj 12,1,11\nqf 864(%rsi),%ymm1\nqf 960(%rsi),%ymm12\nzj 3,2,15\n"
"zd 8,14,4\nzd 8,9,6\nzd 14,10,7\nqc -56(%r8),%ymm3\n"
"qc -76(%r8),%ymm8\nqc 72(%r8),%ymm2\nzd 2,9,0\nzd 10,9,13\n"
"zi 12,8,10\nzd 2,14,5\nzd 3,9,11\nqc -68(%r8),%ymm9\n"
"qf 832(%rsi),%ymm2\nzd 3,14,15\nzi 2,9,14\nvsubps %ymm1,%ymm9,%ymm3\n"
"vmovups 992(%rsi),%ymm9\nzj 14,10,6\nqc 60(%r8),%ymm14\nzi 9,8,10\n"
"zj 3,10,4\nvsubps %ymm2,%ymm14,%ymm10\nvsubps %ymm1,%ymm14,%ymm14\nqc 52(%r8),%ymm8\n"
"zi 12,8,3\nzj 10,3,13\nzi 9,8,10\nqc 116(%r8),%ymm3\n"
"zj 14,10,7\nzi 12,3,10\nqc 124(%r8),%ymm8\nzi 9,3,14\n"
"zi 1,8,3\nzi 2,8,8\nzj 8,10,0\nqc -12(%r8),%ymm10\n"
"qc -4(%r8),%ymm8\nzj 3,14,5\nzi 1,8,3\nzi 9,10,14\n"
"v3i %ymm12,%ymm10,%ymm1\nqf 352(%rsi),%ymm9\nqc -108(%r8),%ymm12\nzi 2,8,8\n"
"qf 320(%rsi),%ymm2\nqc 20(%r8),%ymm10\nzj 8,1,11\nzj 3,14,15\n"
"zd 12,9,4\nzd 12,2,6\nqf .Lk(%rip),%ymm3\nvpaddd -96(%rcx),%ymm3,%ymm14\n"
"zd 10,2,13\nzd 9,10,7\nqc 84(%r8),%ymm10\n{vex3} vpaddd -64(%rcx),%ymm3,%ymm8\n"
"qc -44(%r8),%ymm1\nzd 10,2,0\nvpsubd -32(%rcx),%ymm8,%ymm3\nqf 32(%rsi),%ymm12\n"
"zd 1,2,11\nvpsubd 768(%rdx),%ymm14,%ymm8\nzd 1,9,15\nqc 64(%r8),%ymm1\n"
"qc -128(%r8),%ymm2\nvpsubd 0(%rcx),%ymm14,%ymm14\nzd 2,12,4\nzd 10,9,5\n"
"qf 0(%rsi),%ymm9\nv3f %ymm4,800(%rdx)\nvpor %ymm8,%ymm3,%ymm10\nvbroadcastss 0(%r8),%ymm4\n"
"vpor %ymm10,%ymm14,%ymm10\nzd 2,9,6\nzd 1,12,5\nzd 4,9,13\n"
"qf %ymm5,32(%rcx)\nvptest 32+.Lk(%rip),%ymm10\nqc -64(%r8),%ymm3\nzd 3,12,15\n"
"zd 3,9,11\nqf %ymm15,-96(%rcx)\nzd 9,1,0\nzd 4,12,7\n"
"qf %ymm11,-128(%rcx)\nqf %ymm0,0(%rcx)\nqf %ymm13,-64(%rcx)\nqf %ymm7,-32(%rcx)\n"
"qf %ymm6,768(%rdx)\njnz .Lrec\nvzeroupper\nret\n"
".Lrec: vzeroupper\n"
"jmp n16_recheck_fp64\n.p2align 6\n.Lk: .fill 8,4,0x8000000\n.fill 8,4,0x70000000\n.purgem qj\n.purgem qa\n.purgem qb\n.purgem qc\n.purgem qd\n.purgem qe\n.purgem qf\n.purgem qg\n"
".purgem qh\n.purgem qi\n.purgem v3f\n.purgem v3a\n.purgem v3i\n.purgem v3g\n.purgem v3c\n.purgem v3e\n.purgem v3h\n.purgem v3b\n.size challenge_gemm,.-challenge_gemm\n");
#include <immintrin.h>
static unsigned n16_max(const float *p)
{
    __m256i m = _mm256_setzero_si256();
    unsigned v[8], r = 0;
    for (int i = 0; i < 256; i += 8)
        m = _mm256_max_epu32(m, _mm256_and_si256(_mm256_set1_epi32(0x7fffffff), _mm256_loadu_si256((const __m256i *)(p + i))));
    _mm256_storeu_si256((__m256i *)v, m);
    for (int i = 0; i < 8; ++i) if (v[i] > r) r = v[i];
    return r;
}
__attribute__((used, noinline))
static void n16_recheck_fp64(const float *A, const float *B, float *C)
{
    unsigned x = n16_max(A), y = n16_max(B), lo = x < y ? x : y, hi = x < y ? y : x;
    if (!lo && hi < 0x7f800000u) {
        for (int i = 0; i < 256; i += 8) _mm256_storeu_ps(C + i, _mm256_setzero_ps());
        return;
    }
    if (lo >= 0x26901d7du && hi <= 0x58635fa9u && hi - lo <= 3u << 23) return;
    for (int i = 0; i < 16; i += 2, A += 32)
        for (int j = 0; j < 16; j += 8) {
            __m256d s = _mm256_setzero_pd(), t = s, u = s, v = s;
            for (int k = 0; k < 16; ++k) {
                __m256d p = _mm256_cvtps_pd(_mm_loadu_ps(B + 16 * k + j)), q = _mm256_cvtps_pd(_mm_loadu_ps(B + 16 * k + j + 4));
                __m256d a = _mm256_set1_pd(A[k]), b = _mm256_set1_pd(A[16 + k]);
                s = _mm256_fmadd_pd(a, p, s);
                t = _mm256_fmadd_pd(a, q, t);
                u = _mm256_fmadd_pd(b, p, u);
                v = _mm256_fmadd_pd(b, q, v);
            }
            float *c = C + 16 * i + j;
            _mm_storeu_ps(c, _mm256_cvtpd_ps(s));
            _mm_storeu_ps(c + 4, _mm256_cvtpd_ps(t));
            _mm_storeu_ps(c + 16, _mm256_cvtpd_ps(u));
            _mm_storeu_ps(c + 20, _mm256_cvtpd_ps(v));
        }
}

__attribute__((used, noinline, optimize("Os,no-unroll-loops")))
static void n16_fallback(const float *A, const float *B, float *C, int M, int N, int K)
#else
void challenge_gemm(const float *A, const float *B, float *C, int M, int N, int K)
#endif
{
    if (M <= 0 || N <= 0) return;
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float dot = 0.0f;
            for (int k = 0; k < K; ++k) dot += A[k] * B[(size_t)k * N + j];
            C[j] = dot;
        }
        C += N;
        if (K > 0) A += K;
    }
}
