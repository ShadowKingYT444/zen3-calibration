/* Terry-Ding, MIT. First four rows use 4 pairs, the rest use four.
 * Based on our #29840 and stream28 six-row handoff. The K pair graph
 * and phase convention are from SohaibAli9 #34156, also used by
 * Lexovian #39711. Earlier comments describe historical versions.
 * Compare all individual correction products on matched K pairs
 * before any cancellation. Check every result for nonfinite arithmetic.
 * Rejected and off-size calls use complete binary64 recomputation.
 */
/* Changes by kamenlevi, December 2026: scale guard for A and B of different magnitude, read from the correction sums the kernel keeps in C. Direct source: autoprize #28037 by tcb_dna, MIT; credits follow. */
/* Derived from autoprize entry #24234 by Lexovian (lex_n16_werr_v11b_pairlast_r910), MIT-licensed; kernels derived from it must keep this credit.
 * Changes by tcb_dna, 2026-12-23: the 16x16x16 path is new. All four row blocks, not only the last three, now use two paired (Winograd-style) steps, k = 4 with 6 and 5 with 7, which needs 456 multiply-type instructions instead of 471. The column sums also start the first products, and the row sums of the first block are added at its end. The order of the steps and of the instructions was searched in the public bench.c timing loop, over several places of the loop and the code, about 70 minutes in all; this file is a later stage of that search than paired-steps-in-all-four-blocks (tcb_dna). One vzeroupper before the return, so that a caller with SSE code does not slow the kernel down.
 * The paired steps and the row sums follow #14037 by saatvik-viniak, which was derived from #12600 by apullin (via tcb_dna #12980); the sources named below stay credited.
 * Change by tcb_dna, 2026-12-24: new instruction order; the same operations and the same order of the sums. The four rows inside each row block are calculated in another order than in rule-built-order-43 and -42 (tcb_dna).
 * Change by tcb_dna, 2026-12-24: code placed at a fixed offset in the page, as in entries #26742, #26879 and #27267 by Lexovian (MIT-licensed). */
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
/* Crest 16. Derived from #29525 with all notices retained.
 * The AVX2 final panel tests four upper-exponent comparisons with 64-bit integer operations.
 * Scale disparities fall back to a conventional dot product, avoiding
 * recursive scaling and global operand buffers. This is a sampling filter.
 * The AVX-512 implementation retains its independent full operand check.
 */
/* SPDX-License-Identifier: MIT
 * Spire16. Original schedule for 16x16 FP32 matrix multiplication.
 * Four paired terms reuse row and column corrections. Each pair uses
 * a*x + b*y = a*b + x*y - (y-a)*(x-b). Peak exponent comparisons
 * select the conventional path on imbalanced or extreme scales.
 * The AVX2 alternative uses two paired terms per output.
 * The x86-64 ELF path follows the System V AMD64 calling convention.
 * All matrix I/O is unaligned. The C fallback handles other sizes and ISAs.
 */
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
#include <stddef.h>
static inline float td16_narrow(double x){
    if(x>0x1.fffffep127) return 0x1.fffffep127f;
    if(x< -0x1.fffffep127) return -0x1.fffffep127f;
    if(__builtin_fabs(x)>=0x1p-126) return (float)x;
    double y=__builtin_fabs(x)*0x1p149;
    unsigned u=(unsigned)y;
    double r=y-u;
    if(r>.5 || (r==.5 && (u&1u))) ++u;
    if(x<0)u|=0x80000000u;
    float z;
    __builtin_memcpy(&z,&u,4);
    return z;
}

static inline double td16_widen(const float *p) {
    unsigned t;
    __builtin_memcpy(&t,p,4);
    unsigned m=t & 0x7fffffffu;
    if (m>=0x00800000u) return (double)*p;
    return (t>>31 ? -(double)m : (double)m)*0x1p-149;
}
#if defined(__x86_64__) && defined(__ELF__) && defined(__AVX2__) && defined(__FMA__) && !defined(__ILP32__)
#define TD16_ASM 1
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("no-associative-math")))
#endif
__attribute__((used,noinline,cold))
static void td16_wide(const float *A,const float *B,float *C,int M,int N,int K)
#else
void challenge_gemm(const float *A,const float *B,float *C,int M,int N,int K)
#endif
{
    for (int i=0; i<M; ++i)
        for (int j=0; j<N; ++j) {
            double s=0.0;
            for (int p=0; p<K; ++p)
                s+=td16_widen(A+(size_t)i*K+p)*td16_widen(B+(size_t)p*N+j);
            C[(size_t)i*N+j]=td16_narrow(s);
        }
}
#if defined(TD16_ASM)
__asm__(
".text\n.p2align 6\n.globl challenge_gemm\n.type challenge_gemm,@function\nchallenge_gemm:\ncmpl $16,%ecx\n"
"jne td16_wide\ncmpl $16,%r8d\njne td16_wide\ncmpl $16,%r9d\njne td16_wide\nvstmxcsr -4(%rsp)\n"
"testb $96,-3(%rsp)\njne td16_wide\nmovl %esi,%eax\nxorl %edi,%eax\ntestb $32,%al\njne .Lother16\n"
".macro run16 xa,xb\nvmovups 0^\\xa(%rdi),%ymm0\nvmovups 64^\\xa(%rdi),%ymm1\nvblendps $204,%ymm1,%ymm0,%ymm2\nvshufpd $5,%ymm1,%ymm0,%ymm0\nvmulps %ymm2,%ymm0,%ymm0\n"
"vmovups 128^\\xa(%rdi),%ymm1\nvmovups 192^\\xa(%rdi),%ymm2\nvblendps $204,%ymm2,%ymm1,%ymm3\nvshufpd $5,%ymm2,%ymm1,%ymm1\nvmulps %ymm3,%ymm1,%ymm1\nvpslld $1,%ymm0,%ymm2\n"
"vpslld $1,%ymm1,%ymm3\nvpmaxud %ymm2,%ymm3,%ymm2\nvblendps $240,%ymm1,%ymm0,%ymm3\nvperm2f128 $33,%ymm1,%ymm0,%ymm0\nvaddps %ymm3,%ymm0,%ymm0\nvmovshdup %ymm0,%ymm1\n"
"vaddps %ymm0,%ymm1,%ymm0\nvmovups %ymm0,768(%rdx)\nvmovups 0^\\xb(%rsi),%ymm0\nvmulps 128^\\xb(%rsi),%ymm0,%ymm0\nvmovups 32^\\xb(%rsi),%ymm1\nvmulps 160^\\xb(%rsi),%ymm1,%ymm1\n"
"vpslld $1,%ymm0,%ymm3\nvpslld $1,%ymm1,%ymm4\nvpmaxud %ymm3,%ymm4,%ymm3\nvmovups 256^\\xa(%rdi),%ymm4\nvmovups 320^\\xa(%rdi),%ymm5\nvblendps $204,%ymm5,%ymm4,%ymm6\n"
"vshufpd $5,%ymm5,%ymm4,%ymm4\nvmulps %ymm6,%ymm4,%ymm4\nvmovups 384^\\xa(%rdi),%ymm5\nvmovups 448^\\xa(%rdi),%ymm6\nvblendps $204,%ymm6,%ymm5,%ymm7\nvshufpd $5,%ymm6,%ymm5,%ymm5\n"
"vmulps %ymm7,%ymm5,%ymm5\nvpslld $1,%ymm4,%ymm6\nvpslld $1,%ymm5,%ymm7\nvpmaxud %ymm6,%ymm7,%ymm6\nvblendps $240,%ymm5,%ymm4,%ymm7\nvperm2f128 $33,%ymm5,%ymm4,%ymm4\n"
"vaddps %ymm7,%ymm4,%ymm4\nvmovshdup %ymm4,%ymm5\nvaddps %ymm4,%ymm5,%ymm4\nvmovups %ymm4,800(%rdx)\nvpmaxud %ymm6,%ymm2,%ymm2\nvmovups 64^\\xb(%rsi),%ymm4\n"
"vmulps 192^\\xb(%rsi),%ymm4,%ymm4\nvmovups 96^\\xb(%rsi),%ymm5\nvmulps 224^\\xb(%rsi),%ymm5,%ymm5\nvpslld $1,%ymm4,%ymm6\nvpslld $1,%ymm5,%ymm7\nvpmaxud %ymm6,%ymm7,%ymm6\n"
"vaddps %ymm0,%ymm4,%ymm0\nvaddps %ymm1,%ymm5,%ymm1\nvmovups 512^\\xa(%rdi),%ymm4\nvmovups 576^\\xa(%rdi),%ymm5\nvblendps $204,%ymm5,%ymm4,%ymm7\nvshufpd $5,%ymm5,%ymm4,%ymm4\n"
"vmulps %ymm7,%ymm4,%ymm4\nvmovups 640^\\xa(%rdi),%ymm5\nvmovups 704^\\xa(%rdi),%ymm7\nvblendps $204,%ymm7,%ymm5,%ymm8\nvshufpd $5,%ymm7,%ymm5,%ymm5\nvmulps %ymm8,%ymm5,%ymm5\n"
"vpslld $1,%ymm4,%ymm7\nvpslld $1,%ymm5,%ymm8\nvpmaxud %ymm7,%ymm8,%ymm7\nvblendps $240,%ymm5,%ymm4,%ymm8\nvperm2f128 $33,%ymm5,%ymm4,%ymm4\nvaddps %ymm8,%ymm4,%ymm4\n"
"vmovshdup %ymm4,%ymm5\nvaddps %ymm4,%ymm5,%ymm4\nvmovups %ymm4,832(%rdx)\nvpmaxud %ymm7,%ymm2,%ymm2\nvmovups 256^\\xb(%rsi),%ymm4\nvmulps 384^\\xb(%rsi),%ymm4,%ymm4\n"
"vmovups 288^\\xb(%rsi),%ymm5\nvmulps 416^\\xb(%rsi),%ymm5,%ymm5\nvpslld $1,%ymm4,%ymm7\nvpslld $1,%ymm5,%ymm8\nvpmaxud %ymm7,%ymm8,%ymm7\nvmovups 768^\\xa(%rdi),%ymm8\n"
"vmovups 832^\\xa(%rdi),%ymm9\nvblendps $204,%ymm9,%ymm8,%ymm10\nvshufpd $5,%ymm9,%ymm8,%ymm8\nvmulps %ymm10,%ymm8,%ymm8\nvmovups 896^\\xa(%rdi),%ymm9\nvmovups 960^\\xa(%rdi),%ymm10\n"
"vblendps $204,%ymm10,%ymm9,%ymm11\nvshufpd $5,%ymm10,%ymm9,%ymm9\nvmulps %ymm11,%ymm9,%ymm9\nvpslld $1,%ymm8,%ymm10\nvpslld $1,%ymm9,%ymm11\nvpmaxud %ymm10,%ymm11,%ymm10\n"
"vblendps $240,%ymm9,%ymm8,%ymm11\nvperm2f128 $33,%ymm9,%ymm8,%ymm8\nvaddps %ymm11,%ymm8,%ymm8\nvmovshdup %ymm8,%ymm9\nvaddps %ymm8,%ymm9,%ymm8\nvmovups %ymm8,864(%rdx)\n"
"vpmaxud %ymm10,%ymm2,%ymm2\nvmovups 320^\\xb(%rsi),%ymm8\nvmulps 448^\\xb(%rsi),%ymm8,%ymm8\nvmovups 352^\\xb(%rsi),%ymm9\nvmulps 480^\\xb(%rsi),%ymm9,%ymm9\nvpslld $1,%ymm8,%ymm10\n"
"vpslld $1,%ymm9,%ymm11\nvpmaxud %ymm10,%ymm11,%ymm10\nvaddps %ymm4,%ymm8,%ymm4\nvaddps %ymm5,%ymm9,%ymm5\nvaddps %ymm0,%ymm4,%ymm0\nvaddps %ymm1,%ymm5,%ymm1\n"
"vmovups %ymm0,960(%rdx)\nvmovups %ymm1,992(%rdx)\nvperm2f128 $32,%ymm7,%ymm3,%ymm4\nvperm2f128 $49,%ymm7,%ymm3,%ymm3\nvpmaxud %ymm4,%ymm3,%ymm3\nvperm2f128 $32,%ymm10,%ymm6,%ymm4\n"
"vperm2f128 $49,%ymm10,%ymm6,%ymm5\nvpmaxud %ymm4,%ymm5,%ymm4\nvpunpckldq %ymm4,%ymm3,%ymm5\nvpunpckhdq %ymm4,%ymm3,%ymm3\nvpmaxud %ymm5,%ymm3,%ymm3\nvpsrld $1,%ymm2,%ymm2\n"
"vpsrld $1,%ymm3,%ymm3\nvpsubd .Lone16(%rip),%ymm2,%ymm4\nvpabsd %ymm4,%ymm4\nvpsubd %ymm2,%ymm3,%ymm2\nvpabsd %ymm2,%ymm2\nvpcmpgtd .Lbound16(%rip),%ymm4,%ymm3\n"
"vpcmpgtd .Lratio16(%rip),%ymm2,%ymm2\nvpor %ymm3,%ymm2,%ymm2\nvptest %ymm2,%ymm2\njnz .Lwide16\nvbroadcastss 768(%rdx),%ymm2\nvaddps %ymm2,%ymm0,%ymm3\n"
"vaddps %ymm2,%ymm1,%ymm2\nvbroadcastss 776(%rdx),%ymm4\nvaddps %ymm4,%ymm0,%ymm5\nvaddps %ymm4,%ymm1,%ymm4\nvbroadcastss 784(%rdx),%ymm6\nvaddps %ymm6,%ymm0,%ymm7\n"
"vaddps %ymm6,%ymm1,%ymm6\nvbroadcastss 792(%rdx),%ymm8\nvaddps %ymm8,%ymm0,%ymm0\nvaddps %ymm8,%ymm1,%ymm1\nvmovups 0^\\xb(%rsi),%ymm8\nvmovups 32^\\xb(%rsi),%ymm9\n"
"vmovups 128^\\xb(%rsi),%ymm10\nvmovups 160^\\xb(%rsi),%ymm11\nvbroadcastss 0^\\xa(%rdi),%ymm12\nvbroadcastss 8^\\xa(%rdi),%ymm13\nvsubps %ymm10,%ymm12,%ymm14\nvsubps %ymm8,%ymm13,%ymm15\n"
"vfnmadd231ps %ymm14,%ymm15,%ymm3\nvsubps %ymm11,%ymm12,%ymm12\nvsubps %ymm9,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm2\nvbroadcastss 64^\\xa(%rdi),%ymm12\nvbroadcastss 72^\\xa(%rdi),%ymm13\n"
"vsubps %ymm10,%ymm12,%ymm14\nvsubps %ymm8,%ymm13,%ymm15\nvfnmadd231ps %ymm14,%ymm15,%ymm5\nvsubps %ymm11,%ymm12,%ymm12\nvsubps %ymm9,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm4\n"
"vbroadcastss 128^\\xa(%rdi),%ymm12\nvbroadcastss 136^\\xa(%rdi),%ymm13\nvsubps %ymm10,%ymm12,%ymm14\nvsubps %ymm8,%ymm13,%ymm15\nvfnmadd231ps %ymm14,%ymm15,%ymm7\nvsubps %ymm11,%ymm12,%ymm12\n"
"vsubps %ymm9,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm6\nvbroadcastss 192^\\xa(%rdi),%ymm12\nvbroadcastss 200^\\xa(%rdi),%ymm13\nvsubps %ymm10,%ymm12,%ymm10\nvsubps %ymm8,%ymm13,%ymm8\n"
"vfnmadd231ps %ymm10,%ymm8,%ymm0\nvsubps %ymm11,%ymm12,%ymm8\nvsubps %ymm9,%ymm13,%ymm9\nvfnmadd231ps %ymm8,%ymm9,%ymm1\nvmovups 64^\\xb(%rsi),%ymm8\nvmovups 96^\\xb(%rsi),%ymm9\n"
"vmovups 192^\\xb(%rsi),%ymm10\nvmovups 224^\\xb(%rsi),%ymm11\nvbroadcastss 4^\\xa(%rdi),%ymm12\nvbroadcastss 12^\\xa(%rdi),%ymm13\nvsubps %ymm10,%ymm12,%ymm14\nvsubps %ymm8,%ymm13,%ymm15\n"
"vfnmadd231ps %ymm14,%ymm15,%ymm3\nvsubps %ymm11,%ymm12,%ymm12\nvsubps %ymm9,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm2\nvbroadcastss 68^\\xa(%rdi),%ymm12\nvbroadcastss 76^\\xa(%rdi),%ymm13\n"
"vsubps %ymm10,%ymm12,%ymm14\nvsubps %ymm8,%ymm13,%ymm15\nvfnmadd231ps %ymm14,%ymm15,%ymm5\nvsubps %ymm11,%ymm12,%ymm12\nvsubps %ymm9,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm4\n"
"vbroadcastss 132^\\xa(%rdi),%ymm12\nvbroadcastss 140^\\xa(%rdi),%ymm13\nvsubps %ymm10,%ymm12,%ymm14\nvsubps %ymm8,%ymm13,%ymm15\nvfnmadd231ps %ymm14,%ymm15,%ymm7\nvsubps %ymm11,%ymm12,%ymm12\n"
"vsubps %ymm9,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm6\nvbroadcastss 196^\\xa(%rdi),%ymm12\nvbroadcastss 204^\\xa(%rdi),%ymm13\nvsubps %ymm10,%ymm12,%ymm10\nvsubps %ymm8,%ymm13,%ymm8\n"
"vfnmadd231ps %ymm10,%ymm8,%ymm0\nvsubps %ymm11,%ymm12,%ymm8\nvsubps %ymm9,%ymm13,%ymm9\nvfnmadd231ps %ymm8,%ymm9,%ymm1\nvmovups 256^\\xb(%rsi),%ymm8\nvmovups 288^\\xb(%rsi),%ymm9\n"
"vmovups 384^\\xb(%rsi),%ymm10\nvmovups 416^\\xb(%rsi),%ymm11\nvbroadcastss 16^\\xa(%rdi),%ymm12\nvbroadcastss 24^\\xa(%rdi),%ymm13\nvsubps %ymm10,%ymm12,%ymm14\nvsubps %ymm8,%ymm13,%ymm15\n"
"vfnmadd231ps %ymm14,%ymm15,%ymm3\nvsubps %ymm11,%ymm12,%ymm12\nvsubps %ymm9,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm2\nvbroadcastss 80^\\xa(%rdi),%ymm12\nvbroadcastss 88^\\xa(%rdi),%ymm13\n"
"vsubps %ymm10,%ymm12,%ymm14\nvsubps %ymm8,%ymm13,%ymm15\nvfnmadd231ps %ymm14,%ymm15,%ymm5\nvsubps %ymm11,%ymm12,%ymm12\nvsubps %ymm9,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm4\n"
"vbroadcastss 144^\\xa(%rdi),%ymm12\nvbroadcastss 152^\\xa(%rdi),%ymm13\nvsubps %ymm10,%ymm12,%ymm14\nvsubps %ymm8,%ymm13,%ymm15\nvfnmadd231ps %ymm14,%ymm15,%ymm7\nvsubps %ymm11,%ymm12,%ymm12\n"
"vsubps %ymm9,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm6\nvbroadcastss 208^\\xa(%rdi),%ymm12\nvbroadcastss 216^\\xa(%rdi),%ymm13\nvsubps %ymm10,%ymm12,%ymm10\nvsubps %ymm8,%ymm13,%ymm8\n"
"vfnmadd231ps %ymm10,%ymm8,%ymm0\nvsubps %ymm11,%ymm12,%ymm8\nvsubps %ymm9,%ymm13,%ymm9\nvfnmadd231ps %ymm8,%ymm9,%ymm1\nvmovups 320^\\xb(%rsi),%ymm8\nvmovups 352^\\xb(%rsi),%ymm9\n"
"vmovups 448^\\xb(%rsi),%ymm10\nvmovups 480^\\xb(%rsi),%ymm11\nvbroadcastss 20^\\xa(%rdi),%ymm12\nvbroadcastss 28^\\xa(%rdi),%ymm13\nvsubps %ymm10,%ymm12,%ymm14\nvsubps %ymm8,%ymm13,%ymm15\n"
"vfnmadd231ps %ymm14,%ymm15,%ymm3\nvsubps %ymm11,%ymm12,%ymm12\nvsubps %ymm9,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm2\nvbroadcastss 84^\\xa(%rdi),%ymm12\nvbroadcastss 92^\\xa(%rdi),%ymm13\n"
"vsubps %ymm10,%ymm12,%ymm14\nvsubps %ymm8,%ymm13,%ymm15\nvfnmadd231ps %ymm14,%ymm15,%ymm5\nvsubps %ymm11,%ymm12,%ymm12\nvsubps %ymm9,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm4\n"
"vbroadcastss 148^\\xa(%rdi),%ymm12\nvbroadcastss 156^\\xa(%rdi),%ymm13\nvsubps %ymm10,%ymm12,%ymm14\nvsubps %ymm8,%ymm13,%ymm15\nvfnmadd231ps %ymm14,%ymm15,%ymm7\nvsubps %ymm11,%ymm12,%ymm12\n"
"vsubps %ymm9,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm6\nvbroadcastss 212^\\xa(%rdi),%ymm12\nvbroadcastss 220^\\xa(%rdi),%ymm13\nvsubps %ymm10,%ymm12,%ymm10\nvsubps %ymm8,%ymm13,%ymm8\n"
"vfnmadd231ps %ymm10,%ymm8,%ymm0\nvsubps %ymm11,%ymm12,%ymm8\nvsubps %ymm9,%ymm13,%ymm9\nvfnmadd231ps %ymm8,%ymm9,%ymm1\nvmovups 960(%rdx),%ymm8\nvmovups 992(%rdx),%ymm9\n"
"vbroadcastss 800(%rdx),%ymm10\nvaddps %ymm10,%ymm8,%ymm11\nvaddps %ymm10,%ymm9,%ymm10\nvbroadcastss 808(%rdx),%ymm12\nvaddps %ymm12,%ymm8,%ymm8\nvaddps %ymm12,%ymm9,%ymm9\n"
"vmovups 512^\\xb(%rsi),%ymm12\nvmovups 544^\\xb(%rsi),%ymm13\nvbroadcastss 32^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm3\nvfmadd231ps %ymm14,%ymm13,%ymm2\nvbroadcastss 96^\\xa(%rdi),%ymm14\n"
"vfmadd231ps %ymm14,%ymm12,%ymm5\nvfmadd231ps %ymm14,%ymm13,%ymm4\nvbroadcastss 160^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm7\nvfmadd231ps %ymm14,%ymm13,%ymm6\nvbroadcastss 224^\\xa(%rdi),%ymm14\n"
"vfmadd231ps %ymm14,%ymm12,%ymm0\nvfmadd231ps %ymm14,%ymm13,%ymm1\nvbroadcastss 288^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm11\nvfmadd231ps %ymm14,%ymm13,%ymm10\nvbroadcastss 352^\\xa(%rdi),%ymm14\n"
"vfmadd231ps %ymm14,%ymm12,%ymm8\nvfmadd231ps %ymm14,%ymm13,%ymm9\nvmovups 576^\\xb(%rsi),%ymm12\nvmovups 608^\\xb(%rsi),%ymm13\nvbroadcastss 36^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm3\n"
"vfmadd231ps %ymm14,%ymm13,%ymm2\nvbroadcastss 100^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm5\nvfmadd231ps %ymm14,%ymm13,%ymm4\nvbroadcastss 164^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm7\n"
"vfmadd231ps %ymm14,%ymm13,%ymm6\nvbroadcastss 228^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm0\nvfmadd231ps %ymm14,%ymm13,%ymm1\nvbroadcastss 292^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm11\n"
"vfmadd231ps %ymm14,%ymm13,%ymm10\nvbroadcastss 356^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm8\nvfmadd231ps %ymm14,%ymm13,%ymm9\nvmovups 640^\\xb(%rsi),%ymm12\nvmovups 672^\\xb(%rsi),%ymm13\n"
"vbroadcastss 40^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm3\nvfmadd231ps %ymm14,%ymm13,%ymm2\nvbroadcastss 104^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm5\nvfmadd231ps %ymm14,%ymm13,%ymm4\n"
"vbroadcastss 168^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm7\nvfmadd231ps %ymm14,%ymm13,%ymm6\nvbroadcastss 232^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm0\nvfmadd231ps %ymm14,%ymm13,%ymm1\n"
"vbroadcastss 296^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm11\nvfmadd231ps %ymm14,%ymm13,%ymm10\nvbroadcastss 360^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm8\nvfmadd231ps %ymm14,%ymm13,%ymm9\n"
"vmovups 704^\\xb(%rsi),%ymm12\nvmovups 736^\\xb(%rsi),%ymm13\nvbroadcastss 44^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm3\nvfmadd231ps %ymm14,%ymm13,%ymm2\nvbroadcastss 108^\\xa(%rdi),%ymm14\n"
"vfmadd231ps %ymm14,%ymm12,%ymm5\nvfmadd231ps %ymm14,%ymm13,%ymm4\nvbroadcastss 172^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm7\nvfmadd231ps %ymm14,%ymm13,%ymm6\nvbroadcastss 236^\\xa(%rdi),%ymm14\n"
"vfmadd231ps %ymm14,%ymm12,%ymm0\nvfmadd231ps %ymm14,%ymm13,%ymm1\nvbroadcastss 300^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm11\nvfmadd231ps %ymm14,%ymm13,%ymm10\nvbroadcastss 364^\\xa(%rdi),%ymm14\n"
"vfmadd231ps %ymm14,%ymm12,%ymm8\nvfmadd231ps %ymm14,%ymm13,%ymm9\nvmovups 768^\\xb(%rsi),%ymm12\nvmovups 800^\\xb(%rsi),%ymm13\nvbroadcastss 48^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm3\n"
"vfmadd231ps %ymm14,%ymm13,%ymm2\nvbroadcastss 112^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm5\nvfmadd231ps %ymm14,%ymm13,%ymm4\nvbroadcastss 176^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm7\n"
"vfmadd231ps %ymm14,%ymm13,%ymm6\nvbroadcastss 240^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm0\nvfmadd231ps %ymm14,%ymm13,%ymm1\nvbroadcastss 304^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm11\n"
"vfmadd231ps %ymm14,%ymm13,%ymm10\nvbroadcastss 368^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm8\nvfmadd231ps %ymm14,%ymm13,%ymm9\nvmovups 832^\\xb(%rsi),%ymm12\nvmovups 864^\\xb(%rsi),%ymm13\n"
"vbroadcastss 52^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm3\nvfmadd231ps %ymm14,%ymm13,%ymm2\nvbroadcastss 116^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm5\nvfmadd231ps %ymm14,%ymm13,%ymm4\n"
"vbroadcastss 180^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm7\nvfmadd231ps %ymm14,%ymm13,%ymm6\nvbroadcastss 244^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm0\nvfmadd231ps %ymm14,%ymm13,%ymm1\n"
"vbroadcastss 308^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm11\nvfmadd231ps %ymm14,%ymm13,%ymm10\nvbroadcastss 372^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm8\nvfmadd231ps %ymm14,%ymm13,%ymm9\n"
"vmovups 896^\\xb(%rsi),%ymm12\nvmovups 928^\\xb(%rsi),%ymm13\nvbroadcastss 56^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm3\nvfmadd231ps %ymm14,%ymm13,%ymm2\nvbroadcastss 120^\\xa(%rdi),%ymm14\n"
"vfmadd231ps %ymm14,%ymm12,%ymm5\nvfmadd231ps %ymm14,%ymm13,%ymm4\nvbroadcastss 184^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm7\nvfmadd231ps %ymm14,%ymm13,%ymm6\nvbroadcastss 248^\\xa(%rdi),%ymm14\n"
"vfmadd231ps %ymm14,%ymm12,%ymm0\nvfmadd231ps %ymm14,%ymm13,%ymm1\nvbroadcastss 312^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm11\nvfmadd231ps %ymm14,%ymm13,%ymm10\nvbroadcastss 376^\\xa(%rdi),%ymm14\n"
"vfmadd231ps %ymm14,%ymm12,%ymm8\nvfmadd231ps %ymm14,%ymm13,%ymm9\nvmovups 960^\\xb(%rsi),%ymm12\nvmovups 992^\\xb(%rsi),%ymm13\nvbroadcastss 60^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm3\n"
"vfmadd231ps %ymm14,%ymm13,%ymm2\nvbroadcastss 124^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm5\nvfmadd231ps %ymm14,%ymm13,%ymm4\nvbroadcastss 188^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm7\n"
"vfmadd231ps %ymm14,%ymm13,%ymm6\nvbroadcastss 252^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm0\nvfmadd231ps %ymm14,%ymm13,%ymm1\nvbroadcastss 316^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm11\n"
"vfmadd231ps %ymm14,%ymm13,%ymm10\nvbroadcastss 380^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm8\nvfmadd231ps %ymm14,%ymm13,%ymm9\nvmovups %ymm3,0(%rdx)\nvmovups %ymm2,32(%rdx)\n"
"vmovups %ymm5,64(%rdx)\nvmovups %ymm4,96(%rdx)\nvmovups %ymm7,128(%rdx)\nvmovups %ymm6,160(%rdx)\nvmovups %ymm0,192(%rdx)\nvmovups %ymm1,224(%rdx)\n"
"vaddps %ymm3,%ymm2,%ymm2\nvaddps %ymm5,%ymm4,%ymm3\nvaddps %ymm7,%ymm6,%ymm4\nvaddps %ymm0,%ymm1,%ymm0\nvaddps %ymm2,%ymm3,%ymm1\nvaddps %ymm4,%ymm0,%ymm0\n"
"vaddps %ymm1,%ymm0,%ymm0\nvmovups %ymm0,-64(%rsp)\nvmovups 960(%rdx),%ymm0\nvmovups 992(%rdx),%ymm1\nvbroadcastss 816(%rdx),%ymm2\nvaddps %ymm2,%ymm0,%ymm3\n"
"vaddps %ymm2,%ymm1,%ymm2\nvbroadcastss 824(%rdx),%ymm4\nvaddps %ymm4,%ymm0,%ymm0\nvaddps %ymm4,%ymm1,%ymm1\nvmovups 0^\\xb(%rsi),%ymm4\nvmovups 32^\\xb(%rsi),%ymm5\n"
"vmovups 128^\\xb(%rsi),%ymm6\nvmovups 160^\\xb(%rsi),%ymm7\nvbroadcastss 256^\\xa(%rdi),%ymm12\nvbroadcastss 264^\\xa(%rdi),%ymm13\nvsubps %ymm6,%ymm12,%ymm14\nvsubps %ymm4,%ymm13,%ymm15\n"
"vfnmadd231ps %ymm14,%ymm15,%ymm11\nvsubps %ymm7,%ymm12,%ymm12\nvsubps %ymm5,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm10\nvbroadcastss 320^\\xa(%rdi),%ymm12\nvbroadcastss 328^\\xa(%rdi),%ymm13\n"
"vsubps %ymm6,%ymm12,%ymm14\nvsubps %ymm4,%ymm13,%ymm15\nvfnmadd231ps %ymm14,%ymm15,%ymm8\nvsubps %ymm7,%ymm12,%ymm12\nvsubps %ymm5,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm9\n"
"vbroadcastss 384^\\xa(%rdi),%ymm12\nvbroadcastss 392^\\xa(%rdi),%ymm13\nvsubps %ymm6,%ymm12,%ymm14\nvsubps %ymm4,%ymm13,%ymm15\nvfnmadd231ps %ymm14,%ymm15,%ymm3\nvsubps %ymm7,%ymm12,%ymm12\n"
"vsubps %ymm5,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm2\nvbroadcastss 448^\\xa(%rdi),%ymm12\nvbroadcastss 456^\\xa(%rdi),%ymm13\nvsubps %ymm6,%ymm12,%ymm6\nvsubps %ymm4,%ymm13,%ymm4\n"
"vfnmadd231ps %ymm6,%ymm4,%ymm0\nvsubps %ymm7,%ymm12,%ymm4\nvsubps %ymm5,%ymm13,%ymm5\nvfnmadd231ps %ymm4,%ymm5,%ymm1\nvmovups 64^\\xb(%rsi),%ymm4\nvmovups 96^\\xb(%rsi),%ymm5\n"
"vmovups 192^\\xb(%rsi),%ymm6\nvmovups 224^\\xb(%rsi),%ymm7\nvbroadcastss 260^\\xa(%rdi),%ymm12\nvbroadcastss 268^\\xa(%rdi),%ymm13\nvsubps %ymm6,%ymm12,%ymm14\nvsubps %ymm4,%ymm13,%ymm15\n"
"vfnmadd231ps %ymm14,%ymm15,%ymm11\nvsubps %ymm7,%ymm12,%ymm12\nvsubps %ymm5,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm10\nvbroadcastss 324^\\xa(%rdi),%ymm12\nvbroadcastss 332^\\xa(%rdi),%ymm13\n"
"vsubps %ymm6,%ymm12,%ymm14\nvsubps %ymm4,%ymm13,%ymm15\nvfnmadd231ps %ymm14,%ymm15,%ymm8\nvsubps %ymm7,%ymm12,%ymm12\nvsubps %ymm5,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm9\n"
"vbroadcastss 388^\\xa(%rdi),%ymm12\nvbroadcastss 396^\\xa(%rdi),%ymm13\nvsubps %ymm6,%ymm12,%ymm14\nvsubps %ymm4,%ymm13,%ymm15\nvfnmadd231ps %ymm14,%ymm15,%ymm3\nvsubps %ymm7,%ymm12,%ymm12\n"
"vsubps %ymm5,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm2\nvbroadcastss 452^\\xa(%rdi),%ymm12\nvbroadcastss 460^\\xa(%rdi),%ymm13\nvsubps %ymm6,%ymm12,%ymm6\nvsubps %ymm4,%ymm13,%ymm4\n"
"vfnmadd231ps %ymm6,%ymm4,%ymm0\nvsubps %ymm7,%ymm12,%ymm4\nvsubps %ymm5,%ymm13,%ymm5\nvfnmadd231ps %ymm4,%ymm5,%ymm1\nvmovups 256^\\xb(%rsi),%ymm4\nvmovups 288^\\xb(%rsi),%ymm5\n"
"vmovups 384^\\xb(%rsi),%ymm6\nvmovups 416^\\xb(%rsi),%ymm7\nvbroadcastss 272^\\xa(%rdi),%ymm12\nvbroadcastss 280^\\xa(%rdi),%ymm13\nvsubps %ymm6,%ymm12,%ymm14\nvsubps %ymm4,%ymm13,%ymm15\n"
"vfnmadd231ps %ymm14,%ymm15,%ymm11\nvsubps %ymm7,%ymm12,%ymm12\nvsubps %ymm5,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm10\nvbroadcastss 336^\\xa(%rdi),%ymm12\nvbroadcastss 344^\\xa(%rdi),%ymm13\n"
"vsubps %ymm6,%ymm12,%ymm14\nvsubps %ymm4,%ymm13,%ymm15\nvfnmadd231ps %ymm14,%ymm15,%ymm8\nvsubps %ymm7,%ymm12,%ymm12\nvsubps %ymm5,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm9\n"
"vbroadcastss 400^\\xa(%rdi),%ymm12\nvbroadcastss 408^\\xa(%rdi),%ymm13\nvsubps %ymm6,%ymm12,%ymm14\nvsubps %ymm4,%ymm13,%ymm15\nvfnmadd231ps %ymm14,%ymm15,%ymm3\nvsubps %ymm7,%ymm12,%ymm12\n"
"vsubps %ymm5,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm2\nvbroadcastss 464^\\xa(%rdi),%ymm12\nvbroadcastss 472^\\xa(%rdi),%ymm13\nvsubps %ymm6,%ymm12,%ymm6\nvsubps %ymm4,%ymm13,%ymm4\n"
"vfnmadd231ps %ymm6,%ymm4,%ymm0\nvsubps %ymm7,%ymm12,%ymm4\nvsubps %ymm5,%ymm13,%ymm5\nvfnmadd231ps %ymm4,%ymm5,%ymm1\nvmovups 320^\\xb(%rsi),%ymm4\nvmovups 352^\\xb(%rsi),%ymm5\n"
"vmovups 448^\\xb(%rsi),%ymm6\nvmovups 480^\\xb(%rsi),%ymm7\nvbroadcastss 276^\\xa(%rdi),%ymm12\nvbroadcastss 284^\\xa(%rdi),%ymm13\nvsubps %ymm6,%ymm12,%ymm14\nvsubps %ymm4,%ymm13,%ymm15\n"
"vfnmadd231ps %ymm14,%ymm15,%ymm11\nvsubps %ymm7,%ymm12,%ymm12\nvsubps %ymm5,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm10\nvbroadcastss 340^\\xa(%rdi),%ymm12\nvbroadcastss 348^\\xa(%rdi),%ymm13\n"
"vsubps %ymm6,%ymm12,%ymm14\nvsubps %ymm4,%ymm13,%ymm15\nvfnmadd231ps %ymm14,%ymm15,%ymm8\nvsubps %ymm7,%ymm12,%ymm12\nvsubps %ymm5,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm9\n"
"vbroadcastss 404^\\xa(%rdi),%ymm12\nvbroadcastss 412^\\xa(%rdi),%ymm13\nvsubps %ymm6,%ymm12,%ymm14\nvsubps %ymm4,%ymm13,%ymm15\nvfnmadd231ps %ymm14,%ymm15,%ymm3\nvsubps %ymm7,%ymm12,%ymm12\n"
"vsubps %ymm5,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm2\nvbroadcastss 468^\\xa(%rdi),%ymm12\nvbroadcastss 476^\\xa(%rdi),%ymm13\nvsubps %ymm6,%ymm12,%ymm6\nvsubps %ymm4,%ymm13,%ymm4\n"
"vfnmadd231ps %ymm6,%ymm4,%ymm0\nvsubps %ymm7,%ymm12,%ymm4\nvsubps %ymm5,%ymm13,%ymm5\nvfnmadd231ps %ymm4,%ymm5,%ymm1\nvmovups %ymm11,256(%rdx)\nvmovups %ymm10,288(%rdx)\n"
"vmovups %ymm8,320(%rdx)\nvmovups %ymm9,352(%rdx)\nvaddps %ymm11,%ymm10,%ymm4\nvaddps %ymm8,%ymm9,%ymm5\nvaddps %ymm4,%ymm5,%ymm4\nvaddps -64(%rsp),%ymm4,%ymm4\n"
"vmovups %ymm4,-64(%rsp)\nvmovups 960(%rdx),%ymm4\nvmovups 992(%rdx),%ymm5\nvbroadcastss 832(%rdx),%ymm6\nvaddps %ymm6,%ymm4,%ymm7\nvaddps %ymm6,%ymm5,%ymm6\n"
"vbroadcastss 840(%rdx),%ymm8\nvaddps %ymm8,%ymm4,%ymm9\nvaddps %ymm8,%ymm5,%ymm8\nvbroadcastss 848(%rdx),%ymm10\nvaddps %ymm10,%ymm4,%ymm11\nvaddps %ymm10,%ymm5,%ymm10\n"
"vbroadcastss 856(%rdx),%ymm12\nvaddps %ymm12,%ymm4,%ymm4\nvaddps %ymm12,%ymm5,%ymm5\nvmovups 512^\\xb(%rsi),%ymm12\nvmovups 544^\\xb(%rsi),%ymm13\nvbroadcastss 416^\\xa(%rdi),%ymm14\n"
"vfmadd231ps %ymm14,%ymm12,%ymm3\nvfmadd231ps %ymm14,%ymm13,%ymm2\nvbroadcastss 480^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm0\nvfmadd231ps %ymm14,%ymm13,%ymm1\nvbroadcastss 544^\\xa(%rdi),%ymm14\n"
"vfmadd231ps %ymm14,%ymm12,%ymm7\nvfmadd231ps %ymm14,%ymm13,%ymm6\nvbroadcastss 608^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm9\nvfmadd231ps %ymm14,%ymm13,%ymm8\nvbroadcastss 672^\\xa(%rdi),%ymm14\n"
"vfmadd231ps %ymm14,%ymm12,%ymm11\nvfmadd231ps %ymm14,%ymm13,%ymm10\nvbroadcastss 736^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm4\nvfmadd231ps %ymm14,%ymm13,%ymm5\nvmovups 576^\\xb(%rsi),%ymm12\n"
"vmovups 608^\\xb(%rsi),%ymm13\nvbroadcastss 420^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm3\nvfmadd231ps %ymm14,%ymm13,%ymm2\nvbroadcastss 484^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm0\n"
"vfmadd231ps %ymm14,%ymm13,%ymm1\nvbroadcastss 548^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm7\nvfmadd231ps %ymm14,%ymm13,%ymm6\nvbroadcastss 612^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm9\n"
"vfmadd231ps %ymm14,%ymm13,%ymm8\nvbroadcastss 676^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm11\nvfmadd231ps %ymm14,%ymm13,%ymm10\nvbroadcastss 740^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm4\n"
"vfmadd231ps %ymm14,%ymm13,%ymm5\nvmovups 640^\\xb(%rsi),%ymm12\nvmovups 672^\\xb(%rsi),%ymm13\nvbroadcastss 424^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm3\nvfmadd231ps %ymm14,%ymm13,%ymm2\n"
"vbroadcastss 488^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm0\nvfmadd231ps %ymm14,%ymm13,%ymm1\nvbroadcastss 552^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm7\nvfmadd231ps %ymm14,%ymm13,%ymm6\n"
"vbroadcastss 616^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm9\nvfmadd231ps %ymm14,%ymm13,%ymm8\nvbroadcastss 680^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm11\nvfmadd231ps %ymm14,%ymm13,%ymm10\n"
"vbroadcastss 744^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm4\nvfmadd231ps %ymm14,%ymm13,%ymm5\nvmovups 704^\\xb(%rsi),%ymm12\nvmovups 736^\\xb(%rsi),%ymm13\nvbroadcastss 428^\\xa(%rdi),%ymm14\n"
"vfmadd231ps %ymm14,%ymm12,%ymm3\nvfmadd231ps %ymm14,%ymm13,%ymm2\nvbroadcastss 492^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm0\nvfmadd231ps %ymm14,%ymm13,%ymm1\nvbroadcastss 556^\\xa(%rdi),%ymm14\n"
"vfmadd231ps %ymm14,%ymm12,%ymm7\nvfmadd231ps %ymm14,%ymm13,%ymm6\nvbroadcastss 620^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm9\nvfmadd231ps %ymm14,%ymm13,%ymm8\nvbroadcastss 684^\\xa(%rdi),%ymm14\n"
"vfmadd231ps %ymm14,%ymm12,%ymm11\nvfmadd231ps %ymm14,%ymm13,%ymm10\nvbroadcastss 748^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm4\nvfmadd231ps %ymm14,%ymm13,%ymm5\nvmovups 768^\\xb(%rsi),%ymm12\n"
"vmovups 800^\\xb(%rsi),%ymm13\nvbroadcastss 432^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm3\nvfmadd231ps %ymm14,%ymm13,%ymm2\nvbroadcastss 496^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm0\n"
"vfmadd231ps %ymm14,%ymm13,%ymm1\nvbroadcastss 560^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm7\nvfmadd231ps %ymm14,%ymm13,%ymm6\nvbroadcastss 624^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm9\n"
"vfmadd231ps %ymm14,%ymm13,%ymm8\nvbroadcastss 688^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm11\nvfmadd231ps %ymm14,%ymm13,%ymm10\nvbroadcastss 752^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm4\n"
"vfmadd231ps %ymm14,%ymm13,%ymm5\nvmovups 832^\\xb(%rsi),%ymm12\nvmovups 864^\\xb(%rsi),%ymm13\nvbroadcastss 436^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm3\nvfmadd231ps %ymm14,%ymm13,%ymm2\n"
"vbroadcastss 500^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm0\nvfmadd231ps %ymm14,%ymm13,%ymm1\nvbroadcastss 564^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm7\nvfmadd231ps %ymm14,%ymm13,%ymm6\n"
"vbroadcastss 628^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm9\nvfmadd231ps %ymm14,%ymm13,%ymm8\nvbroadcastss 692^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm11\nvfmadd231ps %ymm14,%ymm13,%ymm10\n"
"vbroadcastss 756^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm4\nvfmadd231ps %ymm14,%ymm13,%ymm5\nvmovups 896^\\xb(%rsi),%ymm12\nvmovups 928^\\xb(%rsi),%ymm13\nvbroadcastss 440^\\xa(%rdi),%ymm14\n"
"vfmadd231ps %ymm14,%ymm12,%ymm3\nvfmadd231ps %ymm14,%ymm13,%ymm2\nvbroadcastss 504^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm0\nvfmadd231ps %ymm14,%ymm13,%ymm1\nvbroadcastss 568^\\xa(%rdi),%ymm14\n"
"vfmadd231ps %ymm14,%ymm12,%ymm7\nvfmadd231ps %ymm14,%ymm13,%ymm6\nvbroadcastss 632^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm9\nvfmadd231ps %ymm14,%ymm13,%ymm8\nvbroadcastss 696^\\xa(%rdi),%ymm14\n"
"vfmadd231ps %ymm14,%ymm12,%ymm11\nvfmadd231ps %ymm14,%ymm13,%ymm10\nvbroadcastss 760^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm4\nvfmadd231ps %ymm14,%ymm13,%ymm5\nvmovups 960^\\xb(%rsi),%ymm12\n"
"vmovups 992^\\xb(%rsi),%ymm13\nvbroadcastss 444^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm3\nvfmadd231ps %ymm14,%ymm13,%ymm2\nvbroadcastss 508^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm0\n"
"vfmadd231ps %ymm14,%ymm13,%ymm1\nvbroadcastss 572^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm7\nvfmadd231ps %ymm14,%ymm13,%ymm6\nvbroadcastss 636^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm9\n"
"vfmadd231ps %ymm14,%ymm13,%ymm8\nvbroadcastss 700^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm11\nvfmadd231ps %ymm14,%ymm13,%ymm10\nvbroadcastss 764^\\xa(%rdi),%ymm14\nvfmadd231ps %ymm14,%ymm12,%ymm4\n"
"vfmadd231ps %ymm14,%ymm13,%ymm5\nvmovups %ymm3,384(%rdx)\nvmovups %ymm2,416(%rdx)\nvmovups %ymm0,448(%rdx)\nvmovups %ymm1,480(%rdx)\nvaddps %ymm3,%ymm2,%ymm2\n"
"vaddps %ymm0,%ymm1,%ymm0\nvaddps %ymm2,%ymm0,%ymm0\nvaddps -64(%rsp),%ymm0,%ymm0\nvmovups %ymm0,-64(%rsp)\nvmovups 0^\\xb(%rsi),%ymm0\nvmovups 32^\\xb(%rsi),%ymm1\n"
"vmovups 128^\\xb(%rsi),%ymm2\nvmovups 160^\\xb(%rsi),%ymm3\nvbroadcastss 512^\\xa(%rdi),%ymm12\nvbroadcastss 520^\\xa(%rdi),%ymm13\nvsubps %ymm2,%ymm12,%ymm14\nvsubps %ymm0,%ymm13,%ymm15\n"
"vfnmadd231ps %ymm14,%ymm15,%ymm7\nvsubps %ymm3,%ymm12,%ymm12\nvsubps %ymm1,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm6\nvbroadcastss 576^\\xa(%rdi),%ymm12\nvbroadcastss 584^\\xa(%rdi),%ymm13\n"
"vsubps %ymm2,%ymm12,%ymm14\nvsubps %ymm0,%ymm13,%ymm15\nvfnmadd231ps %ymm14,%ymm15,%ymm9\nvsubps %ymm3,%ymm12,%ymm12\nvsubps %ymm1,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm8\n"
"vbroadcastss 640^\\xa(%rdi),%ymm12\nvbroadcastss 648^\\xa(%rdi),%ymm13\nvsubps %ymm2,%ymm12,%ymm14\nvsubps %ymm0,%ymm13,%ymm15\nvfnmadd231ps %ymm14,%ymm15,%ymm11\nvsubps %ymm3,%ymm12,%ymm12\n"
"vsubps %ymm1,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm10\nvbroadcastss 704^\\xa(%rdi),%ymm12\nvbroadcastss 712^\\xa(%rdi),%ymm13\nvsubps %ymm2,%ymm12,%ymm2\nvsubps %ymm0,%ymm13,%ymm0\n"
"vfnmadd231ps %ymm2,%ymm0,%ymm4\nvsubps %ymm3,%ymm12,%ymm0\nvsubps %ymm1,%ymm13,%ymm1\nvfnmadd231ps %ymm0,%ymm1,%ymm5\nvmovups 64^\\xb(%rsi),%ymm0\nvmovups 96^\\xb(%rsi),%ymm1\n"
"vmovups 192^\\xb(%rsi),%ymm2\nvmovups 224^\\xb(%rsi),%ymm3\nvbroadcastss 516^\\xa(%rdi),%ymm12\nvbroadcastss 524^\\xa(%rdi),%ymm13\nvsubps %ymm2,%ymm12,%ymm14\nvsubps %ymm0,%ymm13,%ymm15\n"
"vfnmadd231ps %ymm14,%ymm15,%ymm7\nvsubps %ymm3,%ymm12,%ymm12\nvsubps %ymm1,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm6\nvbroadcastss 580^\\xa(%rdi),%ymm12\nvbroadcastss 588^\\xa(%rdi),%ymm13\n"
"vsubps %ymm2,%ymm12,%ymm14\nvsubps %ymm0,%ymm13,%ymm15\nvfnmadd231ps %ymm14,%ymm15,%ymm9\nvsubps %ymm3,%ymm12,%ymm12\nvsubps %ymm1,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm8\n"
"vbroadcastss 644^\\xa(%rdi),%ymm12\nvbroadcastss 652^\\xa(%rdi),%ymm13\nvsubps %ymm2,%ymm12,%ymm14\nvsubps %ymm0,%ymm13,%ymm15\nvfnmadd231ps %ymm14,%ymm15,%ymm11\nvsubps %ymm3,%ymm12,%ymm12\n"
"vsubps %ymm1,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm10\nvbroadcastss 708^\\xa(%rdi),%ymm12\nvbroadcastss 716^\\xa(%rdi),%ymm13\nvsubps %ymm2,%ymm12,%ymm2\nvsubps %ymm0,%ymm13,%ymm0\n"
"vfnmadd231ps %ymm2,%ymm0,%ymm4\nvsubps %ymm3,%ymm12,%ymm0\nvsubps %ymm1,%ymm13,%ymm1\nvfnmadd231ps %ymm0,%ymm1,%ymm5\nvmovups 256^\\xb(%rsi),%ymm0\nvmovups 288^\\xb(%rsi),%ymm1\n"
"vmovups 384^\\xb(%rsi),%ymm2\nvmovups 416^\\xb(%rsi),%ymm3\nvbroadcastss 528^\\xa(%rdi),%ymm12\nvbroadcastss 536^\\xa(%rdi),%ymm13\nvsubps %ymm2,%ymm12,%ymm14\nvsubps %ymm0,%ymm13,%ymm15\n"
"vfnmadd231ps %ymm14,%ymm15,%ymm7\nvsubps %ymm3,%ymm12,%ymm12\nvsubps %ymm1,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm6\nvbroadcastss 592^\\xa(%rdi),%ymm12\nvbroadcastss 600^\\xa(%rdi),%ymm13\n"
"vsubps %ymm2,%ymm12,%ymm14\nvsubps %ymm0,%ymm13,%ymm15\nvfnmadd231ps %ymm14,%ymm15,%ymm9\nvsubps %ymm3,%ymm12,%ymm12\nvsubps %ymm1,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm8\n"
"vbroadcastss 656^\\xa(%rdi),%ymm12\nvbroadcastss 664^\\xa(%rdi),%ymm13\nvsubps %ymm2,%ymm12,%ymm14\nvsubps %ymm0,%ymm13,%ymm15\nvfnmadd231ps %ymm14,%ymm15,%ymm11\nvsubps %ymm3,%ymm12,%ymm12\n"
"vsubps %ymm1,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm10\nvbroadcastss 720^\\xa(%rdi),%ymm12\nvbroadcastss 728^\\xa(%rdi),%ymm13\nvsubps %ymm2,%ymm12,%ymm2\nvsubps %ymm0,%ymm13,%ymm0\n"
"vfnmadd231ps %ymm2,%ymm0,%ymm4\nvsubps %ymm3,%ymm12,%ymm0\nvsubps %ymm1,%ymm13,%ymm1\nvfnmadd231ps %ymm0,%ymm1,%ymm5\nvmovups 320^\\xb(%rsi),%ymm0\nvmovups 352^\\xb(%rsi),%ymm1\n"
"vmovups 448^\\xb(%rsi),%ymm2\nvmovups 480^\\xb(%rsi),%ymm3\nvbroadcastss 532^\\xa(%rdi),%ymm12\nvbroadcastss 540^\\xa(%rdi),%ymm13\nvsubps %ymm2,%ymm12,%ymm14\nvsubps %ymm0,%ymm13,%ymm15\n"
"vfnmadd231ps %ymm14,%ymm15,%ymm7\nvsubps %ymm3,%ymm12,%ymm12\nvsubps %ymm1,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm6\nvbroadcastss 596^\\xa(%rdi),%ymm12\nvbroadcastss 604^\\xa(%rdi),%ymm13\n"
"vsubps %ymm2,%ymm12,%ymm14\nvsubps %ymm0,%ymm13,%ymm15\nvfnmadd231ps %ymm14,%ymm15,%ymm9\nvsubps %ymm3,%ymm12,%ymm12\nvsubps %ymm1,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm8\n"
"vbroadcastss 660^\\xa(%rdi),%ymm12\nvbroadcastss 668^\\xa(%rdi),%ymm13\nvsubps %ymm2,%ymm12,%ymm14\nvsubps %ymm0,%ymm13,%ymm15\nvfnmadd231ps %ymm14,%ymm15,%ymm11\nvsubps %ymm3,%ymm12,%ymm12\n"
"vsubps %ymm1,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm10\nvbroadcastss 724^\\xa(%rdi),%ymm12\nvbroadcastss 732^\\xa(%rdi),%ymm13\nvsubps %ymm2,%ymm12,%ymm2\nvsubps %ymm0,%ymm13,%ymm0\n"
"vfnmadd231ps %ymm2,%ymm0,%ymm4\nvsubps %ymm3,%ymm12,%ymm0\nvsubps %ymm1,%ymm13,%ymm1\nvfnmadd231ps %ymm0,%ymm1,%ymm5\nvmovups %ymm7,512(%rdx)\nvmovups %ymm6,544(%rdx)\n"
"vmovups %ymm9,576(%rdx)\nvmovups %ymm8,608(%rdx)\nvmovups %ymm11,640(%rdx)\nvmovups %ymm10,672(%rdx)\nvmovups %ymm4,704(%rdx)\nvmovups %ymm5,736(%rdx)\n"
"vaddps %ymm7,%ymm6,%ymm0\nvaddps %ymm9,%ymm8,%ymm1\nvaddps %ymm11,%ymm10,%ymm2\nvaddps %ymm4,%ymm5,%ymm3\nvaddps %ymm0,%ymm1,%ymm0\nvaddps %ymm2,%ymm3,%ymm1\n"
"vaddps %ymm0,%ymm1,%ymm0\nvaddps -64(%rsp),%ymm0,%ymm0\nvmovups %ymm0,-64(%rsp)\nvmovups 960(%rdx),%ymm0\nvmovups 992(%rdx),%ymm1\nvbroadcastss 864(%rdx),%ymm2\n"
"vaddps %ymm2,%ymm0,%ymm3\nvaddps %ymm2,%ymm1,%ymm2\nvbroadcastss 872(%rdx),%ymm4\nvaddps %ymm4,%ymm0,%ymm5\nvaddps %ymm4,%ymm1,%ymm4\nvbroadcastss 880(%rdx),%ymm6\n"
"vaddps %ymm6,%ymm0,%ymm7\nvaddps %ymm6,%ymm1,%ymm6\nvbroadcastss 888(%rdx),%ymm8\nvaddps %ymm8,%ymm0,%ymm0\nvaddps %ymm8,%ymm1,%ymm1\nvmovups 512^\\xb(%rsi),%ymm8\n"
"vmovups 544^\\xb(%rsi),%ymm9\nvbroadcastss 800^\\xa(%rdi),%ymm10\nvfmadd231ps %ymm10,%ymm8,%ymm3\nvfmadd231ps %ymm10,%ymm9,%ymm2\nvbroadcastss 864^\\xa(%rdi),%ymm10\nvfmadd231ps %ymm10,%ymm8,%ymm5\n"
"vfmadd231ps %ymm10,%ymm9,%ymm4\nvbroadcastss 928^\\xa(%rdi),%ymm10\nvfmadd231ps %ymm10,%ymm8,%ymm7\nvfmadd231ps %ymm10,%ymm9,%ymm6\nvbroadcastss 992^\\xa(%rdi),%ymm10\nvfmadd231ps %ymm10,%ymm8,%ymm0\n"
"vfmadd231ps %ymm10,%ymm9,%ymm1\nvmovups 576^\\xb(%rsi),%ymm8\nvmovups 608^\\xb(%rsi),%ymm9\nvbroadcastss 804^\\xa(%rdi),%ymm10\nvfmadd231ps %ymm10,%ymm8,%ymm3\nvfmadd231ps %ymm10,%ymm9,%ymm2\n"
"vbroadcastss 868^\\xa(%rdi),%ymm10\nvfmadd231ps %ymm10,%ymm8,%ymm5\nvfmadd231ps %ymm10,%ymm9,%ymm4\nvbroadcastss 932^\\xa(%rdi),%ymm10\nvfmadd231ps %ymm10,%ymm8,%ymm7\nvfmadd231ps %ymm10,%ymm9,%ymm6\n"
"vbroadcastss 996^\\xa(%rdi),%ymm10\nvfmadd231ps %ymm10,%ymm8,%ymm0\nvfmadd231ps %ymm10,%ymm9,%ymm1\nvmovups 640^\\xb(%rsi),%ymm8\nvmovups 672^\\xb(%rsi),%ymm9\nvbroadcastss 808^\\xa(%rdi),%ymm10\n"
"vfmadd231ps %ymm10,%ymm8,%ymm3\nvfmadd231ps %ymm10,%ymm9,%ymm2\nvbroadcastss 872^\\xa(%rdi),%ymm10\nvfmadd231ps %ymm10,%ymm8,%ymm5\nvfmadd231ps %ymm10,%ymm9,%ymm4\nvbroadcastss 936^\\xa(%rdi),%ymm10\n"
"vfmadd231ps %ymm10,%ymm8,%ymm7\nvfmadd231ps %ymm10,%ymm9,%ymm6\nvbroadcastss 1000^\\xa(%rdi),%ymm10\nvfmadd231ps %ymm10,%ymm8,%ymm0\nvfmadd231ps %ymm10,%ymm9,%ymm1\nvmovups 704^\\xb(%rsi),%ymm8\n"
"vmovups 736^\\xb(%rsi),%ymm9\nvbroadcastss 812^\\xa(%rdi),%ymm10\nvfmadd231ps %ymm10,%ymm8,%ymm3\nvfmadd231ps %ymm10,%ymm9,%ymm2\nvbroadcastss 876^\\xa(%rdi),%ymm10\nvfmadd231ps %ymm10,%ymm8,%ymm5\n"
"vfmadd231ps %ymm10,%ymm9,%ymm4\nvbroadcastss 940^\\xa(%rdi),%ymm10\nvfmadd231ps %ymm10,%ymm8,%ymm7\nvfmadd231ps %ymm10,%ymm9,%ymm6\nvbroadcastss 1004^\\xa(%rdi),%ymm10\nvfmadd231ps %ymm10,%ymm8,%ymm0\n"
"vfmadd231ps %ymm10,%ymm9,%ymm1\nvmovups 768^\\xb(%rsi),%ymm8\nvmovups 800^\\xb(%rsi),%ymm9\nvbroadcastss 816^\\xa(%rdi),%ymm10\nvfmadd231ps %ymm10,%ymm8,%ymm3\nvfmadd231ps %ymm10,%ymm9,%ymm2\n"
"vbroadcastss 880^\\xa(%rdi),%ymm10\nvfmadd231ps %ymm10,%ymm8,%ymm5\nvfmadd231ps %ymm10,%ymm9,%ymm4\nvbroadcastss 944^\\xa(%rdi),%ymm10\nvfmadd231ps %ymm10,%ymm8,%ymm7\nvfmadd231ps %ymm10,%ymm9,%ymm6\n"
"vbroadcastss 1008^\\xa(%rdi),%ymm10\nvfmadd231ps %ymm10,%ymm8,%ymm0\nvfmadd231ps %ymm10,%ymm9,%ymm1\nvmovups 832^\\xb(%rsi),%ymm8\nvmovups 864^\\xb(%rsi),%ymm9\nvbroadcastss 820^\\xa(%rdi),%ymm10\n"
"vfmadd231ps %ymm10,%ymm8,%ymm3\nvfmadd231ps %ymm10,%ymm9,%ymm2\nvbroadcastss 884^\\xa(%rdi),%ymm10\nvfmadd231ps %ymm10,%ymm8,%ymm5\nvfmadd231ps %ymm10,%ymm9,%ymm4\nvbroadcastss 948^\\xa(%rdi),%ymm10\n"
"vfmadd231ps %ymm10,%ymm8,%ymm7\nvfmadd231ps %ymm10,%ymm9,%ymm6\nvbroadcastss 1012^\\xa(%rdi),%ymm10\nvfmadd231ps %ymm10,%ymm8,%ymm0\nvfmadd231ps %ymm10,%ymm9,%ymm1\nvmovups 896^\\xb(%rsi),%ymm8\n"
"vmovups 928^\\xb(%rsi),%ymm9\nvbroadcastss 824^\\xa(%rdi),%ymm10\nvfmadd231ps %ymm10,%ymm8,%ymm3\nvfmadd231ps %ymm10,%ymm9,%ymm2\nvbroadcastss 888^\\xa(%rdi),%ymm10\nvfmadd231ps %ymm10,%ymm8,%ymm5\n"
"vfmadd231ps %ymm10,%ymm9,%ymm4\nvbroadcastss 952^\\xa(%rdi),%ymm10\nvfmadd231ps %ymm10,%ymm8,%ymm7\nvfmadd231ps %ymm10,%ymm9,%ymm6\nvbroadcastss 1016^\\xa(%rdi),%ymm10\nvfmadd231ps %ymm10,%ymm8,%ymm0\n"
"vfmadd231ps %ymm10,%ymm9,%ymm1\nvmovups 960^\\xb(%rsi),%ymm8\nvmovups 992^\\xb(%rsi),%ymm9\nvbroadcastss 828^\\xa(%rdi),%ymm10\nvfmadd231ps %ymm10,%ymm8,%ymm3\nvfmadd231ps %ymm10,%ymm9,%ymm2\n"
"vbroadcastss 892^\\xa(%rdi),%ymm10\nvfmadd231ps %ymm10,%ymm8,%ymm5\nvfmadd231ps %ymm10,%ymm9,%ymm4\nvbroadcastss 956^\\xa(%rdi),%ymm10\nvfmadd231ps %ymm10,%ymm8,%ymm7\nvfmadd231ps %ymm10,%ymm9,%ymm6\n"
"vbroadcastss 1020^\\xa(%rdi),%ymm10\nvfmadd231ps %ymm10,%ymm8,%ymm0\nvfmadd231ps %ymm10,%ymm9,%ymm1\nvmovups 0^\\xb(%rsi),%ymm8\nvmovups 32^\\xb(%rsi),%ymm9\nvmovups 128^\\xb(%rsi),%ymm10\n"
"vmovups 160^\\xb(%rsi),%ymm11\nvbroadcastss 768^\\xa(%rdi),%ymm12\nvbroadcastss 776^\\xa(%rdi),%ymm13\nvsubps %ymm10,%ymm12,%ymm14\nvsubps %ymm8,%ymm13,%ymm15\nvfnmadd231ps %ymm14,%ymm15,%ymm3\n"
"vsubps %ymm11,%ymm12,%ymm12\nvsubps %ymm9,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm2\nvbroadcastss 832^\\xa(%rdi),%ymm12\nvbroadcastss 840^\\xa(%rdi),%ymm13\nvsubps %ymm10,%ymm12,%ymm14\n"
"vsubps %ymm8,%ymm13,%ymm15\nvfnmadd231ps %ymm14,%ymm15,%ymm5\nvsubps %ymm11,%ymm12,%ymm12\nvsubps %ymm9,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm4\nvbroadcastss 896^\\xa(%rdi),%ymm12\n"
"vbroadcastss 904^\\xa(%rdi),%ymm13\nvsubps %ymm10,%ymm12,%ymm14\nvsubps %ymm8,%ymm13,%ymm15\nvfnmadd231ps %ymm14,%ymm15,%ymm7\nvsubps %ymm11,%ymm12,%ymm12\nvsubps %ymm9,%ymm13,%ymm13\n"
"vfnmadd231ps %ymm12,%ymm13,%ymm6\nvbroadcastss 960^\\xa(%rdi),%ymm12\nvbroadcastss 968^\\xa(%rdi),%ymm13\nvsubps %ymm10,%ymm12,%ymm10\nvsubps %ymm8,%ymm13,%ymm8\nvfnmadd231ps %ymm10,%ymm8,%ymm0\n"
"vsubps %ymm11,%ymm12,%ymm8\nvsubps %ymm9,%ymm13,%ymm9\nvfnmadd231ps %ymm8,%ymm9,%ymm1\nvmovups 64^\\xb(%rsi),%ymm8\nvmovups 96^\\xb(%rsi),%ymm9\nvmovups 192^\\xb(%rsi),%ymm10\n"
"vmovups 224^\\xb(%rsi),%ymm11\nvbroadcastss 772^\\xa(%rdi),%ymm12\nvbroadcastss 780^\\xa(%rdi),%ymm13\nvsubps %ymm10,%ymm12,%ymm14\nvsubps %ymm8,%ymm13,%ymm15\nvfnmadd231ps %ymm14,%ymm15,%ymm3\n"
"vsubps %ymm11,%ymm12,%ymm12\nvsubps %ymm9,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm2\nvbroadcastss 836^\\xa(%rdi),%ymm12\nvbroadcastss 844^\\xa(%rdi),%ymm13\nvsubps %ymm10,%ymm12,%ymm14\n"
"vsubps %ymm8,%ymm13,%ymm15\nvfnmadd231ps %ymm14,%ymm15,%ymm5\nvsubps %ymm11,%ymm12,%ymm12\nvsubps %ymm9,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm4\nvbroadcastss 900^\\xa(%rdi),%ymm12\n"
"vbroadcastss 908^\\xa(%rdi),%ymm13\nvsubps %ymm10,%ymm12,%ymm14\nvsubps %ymm8,%ymm13,%ymm15\nvfnmadd231ps %ymm14,%ymm15,%ymm7\nvsubps %ymm11,%ymm12,%ymm12\nvsubps %ymm9,%ymm13,%ymm13\n"
"vfnmadd231ps %ymm12,%ymm13,%ymm6\nvbroadcastss 964^\\xa(%rdi),%ymm12\nvbroadcastss 972^\\xa(%rdi),%ymm13\nvsubps %ymm10,%ymm12,%ymm10\nvsubps %ymm8,%ymm13,%ymm8\nvfnmadd231ps %ymm10,%ymm8,%ymm0\n"
"vsubps %ymm11,%ymm12,%ymm8\nvsubps %ymm9,%ymm13,%ymm9\nvfnmadd231ps %ymm8,%ymm9,%ymm1\nvmovups 256^\\xb(%rsi),%ymm8\nvmovups 288^\\xb(%rsi),%ymm9\nvmovups 384^\\xb(%rsi),%ymm10\n"
"vmovups 416^\\xb(%rsi),%ymm11\nvbroadcastss 784^\\xa(%rdi),%ymm12\nvbroadcastss 792^\\xa(%rdi),%ymm13\nvsubps %ymm10,%ymm12,%ymm14\nvsubps %ymm8,%ymm13,%ymm15\nvfnmadd231ps %ymm14,%ymm15,%ymm3\n"
"vsubps %ymm11,%ymm12,%ymm12\nvsubps %ymm9,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm2\nvbroadcastss 848^\\xa(%rdi),%ymm12\nvbroadcastss 856^\\xa(%rdi),%ymm13\nvsubps %ymm10,%ymm12,%ymm14\n"
"vsubps %ymm8,%ymm13,%ymm15\nvfnmadd231ps %ymm14,%ymm15,%ymm5\nvsubps %ymm11,%ymm12,%ymm12\nvsubps %ymm9,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm4\nvbroadcastss 912^\\xa(%rdi),%ymm12\n"
"vbroadcastss 920^\\xa(%rdi),%ymm13\nvsubps %ymm10,%ymm12,%ymm14\nvsubps %ymm8,%ymm13,%ymm15\nvfnmadd231ps %ymm14,%ymm15,%ymm7\nvsubps %ymm11,%ymm12,%ymm12\nvsubps %ymm9,%ymm13,%ymm13\n"
"vfnmadd231ps %ymm12,%ymm13,%ymm6\nvbroadcastss 976^\\xa(%rdi),%ymm12\nvbroadcastss 984^\\xa(%rdi),%ymm13\nvsubps %ymm10,%ymm12,%ymm10\nvsubps %ymm8,%ymm13,%ymm8\nvfnmadd231ps %ymm10,%ymm8,%ymm0\n"
"vsubps %ymm11,%ymm12,%ymm8\nvsubps %ymm9,%ymm13,%ymm9\nvfnmadd231ps %ymm8,%ymm9,%ymm1\nvmovups 320^\\xb(%rsi),%ymm8\nvmovups 352^\\xb(%rsi),%ymm9\nvmovups 448^\\xb(%rsi),%ymm10\n"
"vmovups 480^\\xb(%rsi),%ymm11\nvbroadcastss 788^\\xa(%rdi),%ymm12\nvbroadcastss 796^\\xa(%rdi),%ymm13\nvsubps %ymm10,%ymm12,%ymm14\nvsubps %ymm8,%ymm13,%ymm15\nvfnmadd231ps %ymm14,%ymm15,%ymm3\n"
"vsubps %ymm11,%ymm12,%ymm12\nvsubps %ymm9,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm2\nvbroadcastss 852^\\xa(%rdi),%ymm12\nvbroadcastss 860^\\xa(%rdi),%ymm13\nvsubps %ymm10,%ymm12,%ymm14\n"
"vsubps %ymm8,%ymm13,%ymm15\nvfnmadd231ps %ymm14,%ymm15,%ymm5\nvsubps %ymm11,%ymm12,%ymm12\nvsubps %ymm9,%ymm13,%ymm13\nvfnmadd231ps %ymm12,%ymm13,%ymm4\nvbroadcastss 916^\\xa(%rdi),%ymm12\n"
"vbroadcastss 924^\\xa(%rdi),%ymm13\nvsubps %ymm10,%ymm12,%ymm14\nvsubps %ymm8,%ymm13,%ymm15\nvfnmadd231ps %ymm14,%ymm15,%ymm7\nvsubps %ymm11,%ymm12,%ymm12\nvsubps %ymm9,%ymm13,%ymm13\n"
"vfnmadd231ps %ymm12,%ymm13,%ymm6\nvbroadcastss 980^\\xa(%rdi),%ymm12\nvbroadcastss 988^\\xa(%rdi),%ymm13\nvsubps %ymm10,%ymm12,%ymm10\nvsubps %ymm8,%ymm13,%ymm8\nvfnmadd231ps %ymm10,%ymm8,%ymm0\n"
"vsubps %ymm11,%ymm12,%ymm8\nvsubps %ymm9,%ymm13,%ymm9\nvfnmadd231ps %ymm8,%ymm9,%ymm1\nvmovups %ymm3,768(%rdx)\nvmovups %ymm2,800(%rdx)\nvmovups %ymm5,832(%rdx)\n"
"vmovups %ymm4,864(%rdx)\nvmovups %ymm7,896(%rdx)\nvmovups %ymm6,928(%rdx)\nvmovups %ymm0,960(%rdx)\nvmovups %ymm1,992(%rdx)\nvaddps %ymm3,%ymm2,%ymm2\n"
"vaddps %ymm5,%ymm4,%ymm3\nvaddps %ymm7,%ymm6,%ymm4\nvaddps %ymm0,%ymm1,%ymm0\nvaddps %ymm2,%ymm3,%ymm1\nvaddps %ymm4,%ymm0,%ymm0\nvaddps %ymm1,%ymm0,%ymm0\n"
"vaddps -64(%rsp),%ymm0,%ymm0\nvpslld $1,%ymm0,%ymm0\nvpsrld $1,%ymm0,%ymm0\nvpcmpgtd .Lfinite16(%rip),%ymm0,%ymm0\nvptest %ymm0,%ymm0\njnz .Lwide16\n"
"vzeroupper\nret\n.endm\nrun16 0,0\n.p2align 6\n.Lother16:\n"
"run16 32,512\n.purgem run16\n.Lwide16:\nvzeroupper\njmp td16_wide\n.size challenge_gemm,.-challenge_gemm\n"
".pushsection .rodata\n.p2align 5\n.Lone16: .fill 8,4,0x3f800000\n.Lbound16: .fill 8,4,0x1e000000\n.Lratio16: .fill 8,4,0x02000000\n.Lfinite16: .fill 8,4,0x7f7fffff\n"
".popsection\n"
);
#endif
