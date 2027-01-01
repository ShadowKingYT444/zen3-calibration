/* Terry-Ding, MIT. 415-product N16. New four-row opening.
 * Derived from Akemi #47096, Lexovian #39711, SohaibAli9 #34156.
 * Share the first two B pair corrections with all sixteen rows.
 * For the initial four rows, one packed product forms eight A self terms.
 * Keep all 56 A self terms and 64 B correction prefixes under a
 * scale-invariant 16-fold ratio check. The prefix idea follows
 * Amaraaa123 #62594. A late status check and finite scan catch
 * nonfinite arithmetic. Full binary64 recovery and general fallback.
 * Earlier comments below refer to their respective upstream versions.
 */
/* Akemi, MIT, 2026. Derived from the N=16 entry #39711 by Lexovian (itself built on the SohaibAli9 waves and every entry credited below).
 * Same arithmetic, guard and fallbacks. New: instruction order and register names of the hot blocks, searched on Zen 3 with paired timings
 * over random L1D way states and a sequential test, so only moves that win on average over those states are kept. All notices below are kept. */
/* WERR Zen 3 Milan N=16 v39c: M,K,N 3-uop macro-fused entry (ZERO 0x3020 op-cache boundary straddle, exact 0x3017..0x612b short-jump eb53 layout of SohaibAli9 #34156 124.894 GF WR) + cold zero-skip AVX2 FMA general fallback (MIT); original credits & MIT license follow. */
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
#define x_bax(o,r) "vbroadcastss " #o "(%rax),%ymm" #r "\n"
#define x_usi(o,r) "vmovups " #o "(%rsi),%ymm" #r "\n"
#define x_m(a,b,c) "vmulps %ymm" #a ",%ymm" #b ",%ymm" #c "\n"
#define x_f(a,b,c) "vfmadd231ps %ymm" #a ",%ymm" #b ",%ymm" #c "\n"
#define x_udi(o,r) "vmovups " #o "(%rdi),%ymm" #r "\n"
#define x_a(a,b,c) "vaddps %ymm" #a ",%ymm" #b ",%ymm" #c "\n"
#define x_wcx(r,o) "vmovups %ymm" #r "," #o "(%rcx)\n"
#define x_wdx(r,o) "vmovups %ymm" #r "," #o "(%rdx)\n"
#define x_ucx(o,r) "vmovups " #o "(%rcx),%ymm" #r "\n"
#define x_bcx(o,r) "vbroadcastss " #o "(%rcx),%ymm" #r "\n"
#define x_b8(o,r) "vbroadcastss " #o "(%r8),%ymm" #r "\n"
#define x_s(a,b,c) "vsubps %ymm" #a ",%ymm" #b ",%ymm" #c "\n"
#define x_g(a,b,c) "vfnmadd231ps %ymm" #a ",%ymm" #b ",%ymm" #c "\n"
#define x_bdx(o,r) "vbroadcastss " #o "(%rdx),%ymm" #r "\n"

/* A flag can predate this call. Only the just-computed C decides repair. */
__attribute__((used,noinline,cold))
static void td16_post(const float *A,const float *B,float *C){
    unsigned top=0;
    for(int i=0;i<256;i++){
        unsigned w;
        __builtin_memcpy(&w,C+i,4);
        w&=0x7fffffffu;
        if(w>top)top=w;
    }
    if(top>=0x7f800000u)td16_wide(A,B,C,16,16,16);
}
__asm__(
".text\n.p2align 12\n.Lslow:\njmp td16_wide\n.skip 18,0x90\n.globl challenge_gemm\n.type challenge_gemm,@function\nchallenge_gemm:\n"
"cmpl $16,%ecx\njne .Lslow\ncmpl $16,%r9d\njne .Lslow\ncmpl $16,%r8d\njne .Lslow\nnop\nnop\nnop\nmovl %esi,%eax\nxorl %edi,%eax\n"
"testb $32,%al\njne .Lodd\nleaq 128(%rdi),%rax\nleaq 960(%rdx),%rcx\n"x_udi(0,9)x_usi(0,12)x_usi(32,5)x_udi(64,0)x_usi(128,2)
x_usi(160,1)"vshufps $136,%ymm0,%ymm9,%ymm9\n"x_udi(128,0)x_m(2,12,12)x_udi(192,2)x_m(1,5,5)
"vshufps $136,%ymm2,%ymm0,%ymm0\nvpaddd %ymm12,%ymm12,%ymm2\nvpaddd %ymm5,%ymm5,%ymm1\nvpmaxud %ymm1,%ymm2,%ymm2\nvshufps $136,%ymm0,%ymm9,%ymm1\n"
"vshufps $221,%ymm0,%ymm9,%ymm9\n"x_usi(256,0)x_usi(288,3)x_usi(384,7)x_usi(416,6)x_m(1,9,9)x_f(7,0,12)x_f(6,3,5)
"vpaddd %ymm9,%ymm9,%ymm0\nvperm2f128 $1,%ymm9,%ymm9,%ymm1\nvpaddd %ymm12,%ymm12,%ymm3\nvpmaxud %ymm3,%ymm2,%ymm2\nvpaddd %ymm5,%ymm5,%ymm3\n"
"vpmaxud %ymm3,%ymm2,%ymm2\n"x_a(9,1,9)x_udi(256,1)x_udi(320,3)"vshufpd $5,%ymm3,%ymm1,%ymm7\nvblendps $204,%ymm3,%ymm1,%ymm1\n"
x_m(7,1,1)"vpaddd %ymm1,%ymm1,%ymm3\nvpmaxud %ymm3,%ymm0,%ymm0\n"x_udi(384,3)x_udi(448,7)
"vshufpd $5,%ymm7,%ymm3,%ymm6\nvblendps $204,%ymm7,%ymm3,%ymm3\n"x_m(6,3,3)
"vpaddd %ymm3,%ymm3,%ymm7\nvpmaxud %ymm7,%ymm0,%ymm0\nvblendps $240,%ymm3,%ymm1,%ymm7\nvperm2f128 $33,%ymm3,%ymm1,%ymm1\n"x_a(7,1,1)
"vmovshdup %ymm1,%ymm3\n"x_a(3,1,1)x_wcx(1,0)"vpermilps $170,%ymm9,%ymm1\n"x_a(1,12,3)x_a(1,5,1)"vpermilps $255,%ymm9,%ymm7\n"
x_a(7,12,6)x_a(7,5,7)"vpermilps $0,%ymm9,%ymm8\n"x_a(8,12,4)x_a(8,5,8)"vpermilps $85,%ymm9,%ymm9\n"x_a(9,12,10)x_a(9,5,9)x_usi(64,11)
x_usi(96,13)x_bax(4,14)x_f(14,11,3)x_f(14,13,1)x_bax(68,14)x_f(14,11,6)x_f(14,13,7)x_bax(-124,14)x_f(14,11,4)x_f(14,13,8)x_bax(-60,14)
x_f(14,11,10)x_f(14,13,9)x_usi(192,14)x_usi(224,15)x_f(14,11,12)"vpaddd %ymm12,%ymm12,%ymm11\nvpmaxud %ymm11,%ymm2,%ymm2\n"x_f(15,13,5)
"vpaddd %ymm5,%ymm5,%ymm11\nvpmaxud %ymm11,%ymm2,%ymm2\n"x_bax(-116,11)x_f(11,15,8)x_f(11,14,4)x_bax(12,11)x_f(11,15,1)x_f(11,14,3)
x_bax(-52,11)x_f(11,15,9)x_f(11,14,10)x_bax(76,11)x_f(11,15,7)x_f(11,14,6)x_udi(512,11)x_udi(576,13)
"vshufpd $5,%ymm13,%ymm11,%ymm14\nvblendps $204,%ymm13,%ymm11,%ymm11\n"x_m(14,11,11)
"vpaddd %ymm11,%ymm11,%ymm13\nvpmaxud %ymm13,%ymm0,%ymm0\n"x_udi(640,13)x_udi(704,14)
"vshufpd $5,%ymm14,%ymm13,%ymm15\nvblendps $204,%ymm14,%ymm13,%ymm13\n"x_m(15,13,13)
"vpaddd %ymm13,%ymm13,%ymm14\nvpmaxud %ymm14,%ymm0,%ymm0\nvblendps $240,%ymm13,%ymm11,%ymm14\nvperm2f128 $33,%ymm13,%ymm11,%ymm11\n"
x_a(14,11,11)"vmovshdup %ymm11,%ymm13\n"x_a(13,11,11)x_wcx(11,-32)x_usi(320,11)x_usi(352,13)x_bax(20,14)x_f(14,11,3)x_f(14,13,1)
x_bax(84,14)x_f(14,11,6)x_f(14,13,7)x_bax(-108,14)x_f(14,11,4)x_f(14,13,8)x_bax(-44,14)x_f(14,11,10)x_f(14,13,9)x_usi(448,14)
x_usi(480,15)x_f(14,11,12)"vpaddd %ymm12,%ymm12,%ymm11\nvpmaxud %ymm11,%ymm2,%ymm2\n"x_f(15,13,5)
"vpaddd %ymm5,%ymm5,%ymm11\nvpmaxud %ymm11,%ymm2,%ymm2\n"x_bax(-100,11)x_f(11,15,8)x_f(11,14,4)x_bax(28,11)x_f(11,15,1)x_f(11,14,3)
x_bax(-36,11)x_f(11,15,9)x_f(11,14,10)x_bax(92,11)x_f(11,15,7)x_f(11,14,6)x_wcx(12,-64)x_wcx(5,-96)x_udi(768,12)x_udi(832,5)
"vshufpd $5,%ymm5,%ymm12,%ymm11\nvblendps $204,%ymm5,%ymm12,%ymm12\n"x_m(11,12,12)
"vpaddd %ymm12,%ymm12,%ymm5\nvpmaxud %ymm5,%ymm0,%ymm5\n"x_udi(896,0)x_udi(960,11)
"vshufpd $5,%ymm11,%ymm0,%ymm13\nvblendps $204,%ymm11,%ymm0,%ymm0\n"x_m(13,0,0)
"vpaddd %ymm0,%ymm0,%ymm11\nvpmaxud %ymm11,%ymm5,%ymm5\nvblendps $240,%ymm0,%ymm12,%ymm11\nvperm2f128 $33,%ymm0,%ymm12,%ymm12\n"
x_a(11,12,12)"vmovshdup %ymm12,%ymm0\n"x_a(0,12,12)x_wdx(12,768)
"vpsubd %ymm2,%ymm5,%ymm12\nvpsubd .Lqzero(%rip),%ymm5,%ymm5\nvpaddd .Lqoffset(%rip),%ymm12,%ymm12\nvpand .Lqsign(%rip),%ymm5,%ymm5\n"
"vpor %ymm5,%ymm12,%ymm12\nvptest .Lqmask(%rip),%ymm12\njnz .Lwide16\n"x_usi(0,12)x_usi(32,5)x_usi(128,0)x_usi(160,2)x_bax(8,11)
x_bax(0,13)x_s(12,11,14)x_s(0,13,15)x_g(14,15,3)x_s(5,11,11)x_s(2,13,13)x_g(11,13,1)x_bax(-120,11)x_bax(-128,13)x_s(12,11,14)
x_s(0,13,15)x_g(14,15,4)x_s(5,11,11)x_s(2,13,13)x_g(11,13,8)x_bax(72,11)x_bax(64,13)x_s(12,11,14)x_s(0,13,15)x_g(14,15,6)x_s(5,11,11)
x_s(2,13,13)x_g(11,13,7)x_bax(-56,11)x_bax(-64,13)x_s(12,11,12)x_s(0,13,0)x_g(12,0,10)x_s(5,11,12)x_s(2,13,5)x_g(12,5,9)x_usi(256,12)
x_usi(288,5)x_usi(384,0)x_usi(416,2)x_bax(24,11)x_bax(16,13)x_s(12,11,14)x_s(0,13,15)x_g(14,15,3)x_s(5,11,11)x_s(2,13,13)x_g(11,13,1)
x_bax(-104,11)x_bax(-112,13)x_s(12,11,14)x_s(0,13,15)x_g(14,15,4)x_s(5,11,11)x_s(2,13,13)x_g(11,13,8)x_bax(88,11)x_bax(80,13)
x_s(12,11,14)x_s(0,13,15)x_g(14,15,6)x_s(5,11,11)x_s(2,13,13)x_g(11,13,7)x_bax(-40,11)x_bax(-48,13)x_s(12,11,12)x_s(0,13,0)x_g(12,0,10)
x_s(5,11,12)x_s(2,13,5)x_g(12,5,9)x_usi(896,12)x_usi(928,5)x_bax(56,0)x_f(0,5,1)x_f(0,12,3)x_bax(120,2)x_f(2,5,7)x_f(2,12,6)x_bax(-8,2)
x_bax(-76,0)x_bax(-72,11)x_f(2,12,10)x_f(2,5,9)x_f(11,12,4)x_usi(864,2)x_bax(-12,12)x_f(11,5,8)x_bax(116,5)x_usi(832,11)x_f(0,2,8)
x_bax(44,13)x_bax(52,14)x_f(14,2,1)x_f(14,11,3)x_f(5,11,6)x_usi(704,14)x_f(12,11,10)x_f(13,14,3)x_usi(736,15)x_f(5,2,7)x_f(0,11,4)
x_bax(-20,0)x_bax(-84,5)x_bax(108,11)x_f(0,15,9)x_f(13,15,1)x_f(0,14,10)x_usi(768,0)x_f(11,14,6)x_f(5,14,4)x_f(5,15,8)x_usi(800,5)
x_bax(48,13)x_f(11,15,7)x_f(12,2,9)x_f(13,0,3)x_f(13,5,1)x_bax(124,2)x_bax(112,11)x_bax(-24,12)x_bax(-16,13)x_bax(40,14)x_f(13,5,9)
x_bax(-80,15)x_f(15,0,4)x_f(15,5,8)x_usi(672,15)x_f(11,5,7)x_f(13,0,10)x_usi(640,5)x_bax(104,13)x_f(14,15,1)x_f(11,0,6)x_bax(-88,0)
x_f(12,15,9)x_f(0,5,4)x_f(14,5,3)x_f(13,5,6)x_bax(60,11)x_f(13,15,7)x_usi(960,13)x_f(11,13,3)x_f(0,15,8)x_usi(992,0)x_f(11,0,1)
x_f(2,13,6)x_f(2,0,7)x_usi(512,2)x_bax(-68,11)x_bax(96,14)x_f(11,0,8)x_bax(-4,15)x_f(12,5,10)x_f(15,0,9)x_usi(544,0)x_f(11,13,4)
x_usi(576,5)x_bax(32,11)x_bax(36,12)x_f(11,2,3)x_f(11,0,1)x_f(14,2,6)x_f(15,13,10)x_bax(-32,11)x_f(11,2,10)x_bax(-96,13)x_f(14,0,7)
x_f(11,0,9)x_f(13,2,4)x_f(13,0,8)x_usi(608,11)x_ucx(-64,13)x_f(12,11,1)x_f(12,5,3)x_wdx(1,160)x_wdx(3,128)x_bcx(24,1)x_a(1,13,3)
x_ucx(-96,12)x_a(1,12,1)"leaq 384(%rdi),%r8\n"x_b8(100,14)x_bax(100,15)x_f(14,5,3)x_f(14,11,1)x_f(15,5,6)x_f(15,11,7)x_wdx(6,192)
x_bcx(8,6)x_a(6,12,14)x_b8(-28,15)x_a(6,13,6)x_f(15,11,14)x_f(15,5,6)x_wdx(7,224)x_bcx(16,7)x_bax(-28,15)x_f(15,5,10)x_f(15,11,9)
x_b8(36,15)x_wdx(9,96)x_wdx(10,64)x_a(7,13,9)x_a(7,12,7)x_f(15,5,9)x_f(15,11,7)x_bax(-92,10)x_f(10,11,8)x_f(10,5,4)x_wdx(4,0)
x_b8(-32,4)x_bcx(0,10)x_a(10,13,13)x_a(10,12,10)x_b8(-92,15)x_f(15,11,10)x_f(15,5,13)x_b8(96,5)x_f(5,0,1)x_f(5,2,3)x_wdx(8,32)
x_f(4,2,6)x_f(4,0,14)x_b8(32,4)x_f(4,2,9)x_f(4,0,7)x_usi(64,4)x_usi(96,5)x_b8(-96,8)x_f(8,2,13)x_f(8,0,10)x_b8(76,0)x_s(5,0,2)
x_s(4,0,11)x_usi(224,0)x_b8(68,8)x_usi(192,12)x_s(12,8,15)x_g(15,11,3)x_b8(4,11)x_s(0,8,8)x_s(12,11,15)x_g(8,2,1)x_b8(12,2)x_s(4,2,8)
x_s(5,2,2)x_s(0,11,11)x_g(11,2,7)x_g(15,8,9)x_b8(-60,2)x_b8(-52,8)x_s(12,2,11)x_s(4,8,15)x_g(11,15,6)x_b8(-124,11)x_s(0,2,2)
x_b8(-116,15)x_s(5,8,8)x_g(2,8,14)x_s(5,15,2)x_s(12,11,5)x_b8(-24,8)x_s(4,15,4)x_s(0,11,0)x_usi(256,11)x_b8(104,12)x_g(0,2,10)
x_g(5,4,13)x_usi(672,0)x_usi(640,2)x_b8(40,4)x_usi(384,5)x_f(12,2,3)x_f(4,2,9)x_f(8,0,14)x_f(12,0,1)x_f(4,0,7)x_b8(80,15)x_b8(-88,4)
x_f(8,2,6)x_f(4,0,10)x_b8(88,0)x_usi(416,8)x_f(4,2,13)x_s(11,0,2)x_s(8,15,4)x_s(5,15,12)x_b8(24,15)x_g(12,2,3)x_usi(288,2)x_s(2,0,0)
x_g(4,0,1)x_s(2,15,0)x_b8(16,4)x_s(8,4,12)x_s(11,15,15)x_g(12,0,7)x_s(5,4,0)x_b8(-40,4)x_g(0,15,9)x_b8(-48,0)x_s(11,4,12)x_s(5,0,15)
x_g(15,12,6)x_s(2,4,4)x_s(8,0,0)x_b8(-112,12)x_b8(-104,15)x_g(0,4,14)x_s(11,15,0)x_s(8,12,4)x_s(5,12,5)x_s(2,15,2)x_g(5,0,13)x_b8(-8,0)
x_b8(108,5)x_usi(736,8)x_usi(704,11)x_f(5,11,3)x_b8(-20,12)x_usi(320,15)x_g(4,2,10)x_b8(-84,2)x_b8(44,4)x_f(12,8,14)x_f(12,11,6)
x_b8(56,12)x_f(5,8,1)x_f(4,8,7)x_usi(928,5)x_f(2,8,10)x_f(4,11,9)x_f(2,11,13)x_b8(-72,2)x_b8(120,4)x_usi(896,8)x_usi(448,11)x_f(4,8,3)
x_f(12,5,7)x_f(4,5,1)x_usi(352,4)x_f(0,8,6)x_f(12,8,9)x_b8(92,12)x_f(2,8,13)x_f(2,5,10)x_s(15,12,2)x_f(0,5,14)x_usi(480,0)x_b8(84,5)
x_s(4,12,8)x_s(11,5,12)x_g(2,12,3)x_b8(28,2)x_s(0,5,5)x_g(8,5,1)x_b8(20,5)x_s(4,2,8)x_s(15,2,2)x_s(11,5,12)x_s(0,5,5)x_g(8,5,7)
x_b8(-44,8)x_s(0,8,5)x_g(2,12,9)x_b8(-36,2)x_s(15,2,12)x_s(11,8,8)x_g(12,8,6)x_usi(32,8)x_b8(-108,12)x_s(0,12,0)x_s(4,2,2)x_s(11,12,11)
x_b8(-100,12)x_g(2,5,14)x_s(15,12,2)x_s(4,12,4)x_b8(116,5)x_usi(832,12)x_usi(864,15)x_g(2,11,13)x_b8(52,2)x_f(5,15,1)x_f(5,12,3)
x_usi(128,5)x_g(4,0,10)x_f(2,15,7)x_b8(-76,0)x_b8(64,4)x_b8(-12,11)x_f(11,12,6)x_f(11,15,14)x_s(5,4,11)x_f(2,12,9)x_f(0,12,13)
x_b8(72,2)x_usi(0,12)x_f(0,15,10)x_s(12,2,0)x_g(0,11,3)x_usi(160,0)x_s(0,4,4)x_b8(8,11)x_s(8,2,2)x_g(2,4,1)x_b8(0,2)x_s(12,11,4)
x_s(8,11,11)x_s(5,2,15)x_g(4,15,9)x_s(0,2,2)x_b8(-64,4)x_g(11,2,7)x_s(5,4,2)x_b8(-56,11)x_s(12,11,15)x_s(8,11,11)x_s(0,4,4)x_g(15,2,6)
x_b8(-128,2)x_b8(-120,15)x_g(11,4,14)x_usi(800,4)x_s(12,15,11)x_s(5,2,5)x_s(0,2,0)x_s(8,15,8)x_g(11,5,13)x_g(8,0,10)x_b8(112,0)
x_usi(768,2)x_usi(960,5)x_b8(48,8)x_f(0,2,3)x_f(0,4,1)x_b8(-16,0)x_f(0,2,6)x_f(0,4,14)x_ucx(-96,0)x_f(8,4,7)x_b8(124,11)x_b8(-80,12)
x_f(8,2,9)x_f(12,4,10)x_f(12,2,13)x_usi(992,8)x_f(11,8,1)x_f(11,5,3)x_ucx(-64,11)x_wdx(3,448)x_bcx(-24,3)x_a(3,0,12)x_wdx(1,480)
x_a(3,11,1)"leaq 640(%rdi),%rax\n"x_bax(-4,3)x_f(3,5,1)x_f(3,8,12)x_b8(-4,3)x_f(3,5,6)x_f(3,8,14)x_wdx(6,320)x_wdx(14,352)x_bcx(-32,6)
x_a(6,0,3)x_bax(-68,14)x_a(6,11,6)x_f(14,5,6)x_f(14,8,3)x_bcx(-16,14)x_b8(60,15)x_f(15,5,9)x_f(15,8,7)x_wdx(9,384)x_bax(60,9)
x_a(14,11,15)x_wdx(7,416)x_a(0,14,14)x_f(9,5,15)x_f(9,8,14)x_b8(-68,7)x_f(7,8,10)x_f(7,5,13)x_wdx(13,256)x_bcx(-8,7)x_wdx(10,288)
x_bax(-16,10)x_a(7,11,9)x_bax(124,11)x_a(7,0,0)x_f(11,5,9)x_f(11,8,0)x_bax(-80,5)x_f(10,4,12)x_f(10,2,1)x_f(5,4,3)x_f(5,2,6)
x_bax(-36,5)x_bax(48,7)x_f(7,4,14)x_usi(320,8)x_bax(112,10)x_f(7,2,15)x_f(10,2,9)x_f(10,4,0)x_usi(352,2)x_bax(-44,4)x_usi(480,10)
x_usi(448,11)x_s(8,5,7)x_s(11,4,13)x_g(13,7,1)x_s(2,5,5)x_bax(20,7)x_s(10,4,4)x_s(11,7,13)x_g(4,5,12)x_bax(28,4)x_s(8,4,5)x_s(2,4,4)
x_s(10,7,7)x_g(7,4,14)x_bax(-108,4)x_bax(-100,7)x_g(13,5,15)x_s(8,7,5)x_s(11,4,13)x_g(13,5,6)x_bax(84,5)x_s(10,4,4)x_bax(92,13)
x_s(2,7,7)x_g(4,7,3)x_bax(-72,4)x_s(8,13,8)x_s(10,5,10)x_s(11,5,5)x_usi(0,11)x_bax(-8,7)x_s(2,13,2)x_g(10,2,0)x_g(5,8,9)x_usi(928,2)
x_usi(896,5)x_bax(56,8)x_bax(120,10)x_f(8,2,14)x_f(8,5,15)x_f(4,5,6)x_f(10,5,9)x_f(7,5,1)x_f(7,2,12)x_f(4,2,3)x_usi(128,7)x_bax(-64,4)
x_bax(-56,5)x_s(11,5,8)x_usi(160,13)x_f(10,2,0)x_s(13,4,10)x_s(7,4,2)x_bax(8,4)x_g(2,8,1)x_usi(32,2)x_s(2,5,5)x_g(10,5,12)x_s(2,4,5)
x_bax(0,10)x_s(13,10,8)x_s(11,4,4)x_g(8,5,14)x_s(7,10,5)x_bax(-120,10)x_g(5,4,15)x_bax(-128,4)x_s(11,10,5)x_s(13,4,8)x_s(7,4,4)
x_s(2,10,10)x_g(8,10,3)x_g(4,5,6)x_bax(64,4)x_bax(72,10)x_s(11,10,11)x_s(2,10,5)x_s(7,4,7)x_g(7,11,9)x_bax(32,2)x_s(13,4,4)x_bax(-24,7)
x_usi(640,10)x_usi(672,11)x_bax(-88,8)x_g(4,5,0)x_f(7,10,1)x_usi(544,4)x_bax(96,5)x_f(7,11,12)x_bax(104,7)x_bax(40,13)x_f(8,11,3)
x_f(8,10,6)x_f(13,11,14)x_bax(-32,8)x_f(7,11,0)x_f(13,10,15)x_f(7,10,9)x_usi(64,7)x_bax(-96,10)x_usi(512,11)x_usi(192,13)x_f(8,11,1)
x_f(8,4,12)x_f(2,11,15)x_f(5,11,9)x_f(2,4,14)x_usi(96,2)x_f(10,11,6)x_f(10,4,3)x_bax(-52,8)x_s(7,8,10)x_f(5,4,0)x_usi(224,4)x_s(2,8,5)
x_bax(-60,8)x_s(13,8,11)x_g(10,11,1)x_bax(12,10)x_s(4,8,8)x_g(5,8,12)x_bax(4,5)x_s(4,5,8)x_s(2,10,11)x_s(7,10,10)x_s(13,5,5)
x_g(11,8,14)x_bax(-124,8)x_s(4,8,11)x_s(13,8,8)x_g(10,5,15)x_bax(-116,5)x_s(7,5,10)x_g(10,8,6)x_bax(68,8)x_s(2,5,5)x_bax(52,10)
x_s(4,8,4)x_s(13,8,8)x_g(5,11,3)x_bax(76,5)x_s(7,5,7)x_bax(-12,11)x_usi(832,13)x_s(2,5,2)x_usi(864,5)x_g(7,8,9)x_usi(288,7)x_f(11,5,12)
x_g(2,4,0)x_f(10,5,14)x_f(11,13,1)x_usi(384,2)x_bax(-76,4)x_bax(-48,8)x_f(4,13,6)x_f(10,13,15)x_bax(116,10)x_f(10,13,9)x_bax(-40,11)
x_s(2,8,13)x_f(4,5,3)x_usi(256,4)x_f(10,5,0)x_s(4,11,10)x_g(10,13,1)x_usi(416,10)x_bax(24,5)x_s(7,11,11)x_s(10,8,8)x_g(11,8,12)
x_s(4,5,8)x_s(7,5,5)x_bax(16,11)x_s(2,11,13)x_g(8,13,15)x_s(10,11,8)x_bax(-112,11)x_g(5,8,14)x_s(2,11,5)x_bax(-104,8)x_s(4,8,13)
x_g(13,5,6)x_s(10,11,5)x_s(7,8,8)x_bax(80,11)x_s(10,11,10)x_g(8,5,3)x_bax(88,5)x_s(7,5,7)x_s(4,5,4)x_s(2,11,5)x_usi(608,2)x_g(4,5,9)
x_g(7,10,0)x_usi(576,4)x_bax(-28,5)x_usi(704,7)x_bax(36,10)x_f(5,2,12)x_bax(-92,8)x_f(10,2,14)"leaq 896(%rdi),%r8\n"x_f(8,2,3)
x_ucx(-64,11)x_bax(-20,13)x_f(10,4,15)x_bax(100,10)x_f(10,2,0)x_f(10,4,9)x_usi(736,10)x_f(13,10,12)x_f(13,7,1)x_bdx(768,13)x_f(5,4,1)
x_wdx(12,608)x_ucx(-96,5)x_bax(-84,12)x_f(8,4,6)x_b8(-84,8)x_wdx(1,576)x_a(11,13,1)x_a(5,13,13)x_f(8,10,13)x_f(8,7,1)x_f(12,10,3)
x_f(12,7,6)x_wdx(3,544)x_bdx(792,3)x_b8(108,8)x_a(3,11,12)x_a(3,5,3)x_wdx(6,512)x_f(8,7,12)x_f(8,10,3)x_bdx(784,6)x_bax(44,8)
x_f(8,7,15)x_f(8,10,14)x_wdx(15,640)x_wdx(14,672)x_b8(44,8)x_a(6,11,14)x_a(6,5,6)x_f(8,7,14)x_f(8,10,6)x_bax(108,8)x_f(8,7,9)
x_f(8,10,0)x_wdx(9,704)x_bdx(776,9)x_wdx(0,736)x_a(11,9,0)x_b8(36,8)x_f(8,4,14)x_f(8,2,6)x_b8(-20,8)x_b8(-92,11)x_a(5,9,5)x_f(8,10,5)
x_f(8,7,0)x_f(11,4,1)x_f(11,2,13)x_b8(100,7)x_f(7,2,3)x_usi(128,8)x_b8(-28,9)x_f(7,4,12)x_usi(160,7)x_b8(-128,10)x_f(9,2,5)x_f(9,4,0)
x_b8(-120,2)x_usi(32,4)x_s(8,10,9)x_usi(0,11)x_s(11,2,15)x_g(15,9,1)x_s(7,10,9)x_b8(8,10)x_s(4,2,2)x_b8(0,15)x_g(2,9,13)x_s(4,10,2)
x_s(11,10,9)x_s(7,15,10)x_s(8,15,15)x_g(2,10,6)x_g(9,15,14)x_b8(72,2)x_b8(64,9)x_s(8,9,10)x_s(11,2,15)x_g(15,10,12)x_b8(-56,10)
x_s(4,2,2)x_b8(-64,15)x_s(7,9,9)x_g(2,9,3)x_s(7,15,2)x_b8(120,7)x_s(4,10,4)x_s(11,10,9)x_usi(256,10)x_s(8,15,8)x_usi(928,11)x_g(4,2,5)
x_g(9,8,0)x_b8(-72,2)x_usi(896,4)x_b8(56,8)x_usi(384,9)x_f(2,4,1)x_f(8,4,14)x_f(2,11,13)x_f(7,11,3)x_b8(-8,2)x_b8(-112,15)x_f(8,11,6)
x_f(7,4,12)x_f(2,11,5)x_b8(-104,7)x_usi(416,8)x_f(2,4,0)x_s(10,7,2)x_s(8,15,4)x_s(9,15,11)x_b8(24,15)x_g(11,2,1)x_usi(288,2)x_s(2,7,7)
x_g(4,7,13)x_s(2,15,4)x_b8(16,7)x_s(8,7,11)x_s(10,15,15)x_g(11,4,6)x_s(9,7,4)x_b8(88,7)x_g(4,15,14)x_b8(80,4)x_s(10,7,11)x_s(9,4,15)
x_s(8,4,4)x_s(2,7,7)x_g(15,11,12)x_b8(-48,11)x_b8(-40,15)x_g(4,7,3)x_s(10,15,4)x_s(8,11,7)x_s(9,11,8)x_s(2,15,2)x_g(8,4,0)x_usi(960,10)
x_b8(-68,4)x_b8(112,8)x_usi(992,9)x_f(4,10,1)x_b8(124,11)x_usi(192,15)x_g(7,2,5)x_b8(60,2)x_f(11,10,12)x_f(11,9,3)x_usi(800,7)
x_b8(-4,11)x_f(4,9,13)x_f(2,9,6)x_b8(-80,4)x_f(11,9,5)x_b8(-16,9)x_f(11,10,0)x_f(2,10,14)x_b8(48,2)x_usi(768,10)x_usi(64,11)x_f(4,10,1)
x_f(2,7,6)x_f(4,7,13)x_usi(224,4)x_f(8,10,12)x_f(2,10,14)x_f(8,7,3)x_f(9,10,0)x_b8(-124,2)x_s(15,2,8)x_f(9,7,5)x_usi(96,7)x_b8(-116,9)
x_s(4,2,2)x_s(11,9,10)x_g(8,10,1)x_b8(4,8)x_s(7,9,9)x_g(2,9,13)x_b8(12,2)x_s(4,8,9)x_s(15,8,8)x_s(7,2,10)x_g(9,10,6)x_b8(76,9)
x_s(11,9,10)x_s(7,9,9)x_s(11,2,2)x_g(8,2,14)x_b8(68,2)x_s(15,2,8)x_g(8,10,12)x_b8(-52,8)x_s(4,2,2)x_s(11,8,10)x_g(2,9,3)x_b8(40,2)
x_b8(-60,9)x_s(7,8,8)x_usi(640,7)x_b8(-88,11)x_s(15,9,15)x_s(4,9,4)x_usi(672,9)x_g(15,10,0)x_usi(352,10)x_usi(448,15)x_g(4,8,5)
x_f(11,9,13)x_f(11,7,1)x_f(2,9,6)x_b8(-24,4)x_b8(-108,8)x_b8(104,11)x_f(11,7,12)x_f(2,7,14)x_s(15,8,2)x_f(11,9,3)x_f(4,7,0)x_b8(-100,7)
x_usi(320,11)x_f(4,9,5)x_s(11,7,4)x_s(10,7,7)x_usi(480,9)x_g(4,2,1)x_b8(28,2)x_s(9,8,4)x_g(7,4,13)x_s(11,2,7)x_s(10,2,8)x_b8(20,2)
x_s(15,2,4)x_g(7,4,14)x_s(9,2,7)x_b8(84,2)x_g(8,7,6)x_s(15,2,7)x_b8(92,8)x_s(9,2,2)x_s(10,8,4)x_s(11,8,8)x_g(8,7,12)x_b8(-44,7)
x_b8(-36,8)x_g(4,2,3)x_s(10,8,2)x_s(9,7,4)x_s(11,8,8)x_s(15,7,7)x_usi(864,9)x_b8(-76,10)x_usi(832,11)x_b8(52,15)x_g(8,7,0)x_g(2,4,5)
x_f(10,9,13)x_f(10,11,1)x_f(15,11,14)x_f(15,9,6)x_b8(116,7)x_b8(-12,4)x_f(7,11,12)x_usi(544,8)x_f(4,9,5)x_f(4,11,0)x_b8(96,4)
x_b8(-96,10)x_f(10,8,13)x_f(7,9,3)x_usi(512,7)x_b8(32,9)x_wdx(13,800)x_f(4,8,3)x_f(9,7,14)x_f(10,7,1)x_b8(-32,2)x_f(2,8,5)x_f(2,7,0)
x_wcx(5,-96)x_f(4,7,12)x_f(9,8,6)x_wcx(0,-128)x_wcx(12,0)x_wcx(14,-64)x_wdx(1,768)x_wcx(3,32)x_wcx(6,-32)
"vstmxcsr -4(%rsp)\ntestl $0x6009,-4(%rsp)\njnz .Lpost16\nvzeroupper\nretq\n.p2align 6\n.Lodd:\nleaq 128(%rdi),%rax\nleaq 960(%rdx),%rcx\n"
x_udi(32,9)x_usi(512,12)x_usi(544,0)x_udi(96,2)x_usi(640,5)x_usi(672,1)"vshufps $136,%ymm2,%ymm9,%ymm9\n"x_udi(160,2)x_m(5,12,12)
x_udi(224,5)x_m(1,0,0)
"vshufps $136,%ymm5,%ymm2,%ymm2\nvpaddd %ymm12,%ymm12,%ymm5\nvpaddd %ymm0,%ymm0,%ymm1\nvpmaxud %ymm1,%ymm5,%ymm5\nvshufps $136,%ymm2,%ymm9,%ymm1\n"
"vshufps $221,%ymm2,%ymm9,%ymm9\n"x_usi(768,2)x_usi(800,3)x_usi(896,7)x_usi(928,6)x_m(1,9,9)x_f(7,2,12)x_f(6,3,0)
"vpaddd %ymm9,%ymm9,%ymm2\nvperm2f128 $1,%ymm9,%ymm9,%ymm1\nvpaddd %ymm12,%ymm12,%ymm3\nvpmaxud %ymm3,%ymm5,%ymm5\nvpaddd %ymm0,%ymm0,%ymm3\n"
"vpmaxud %ymm3,%ymm5,%ymm5\n"x_a(9,1,9)x_udi(288,1)x_udi(352,3)"vshufpd $5,%ymm3,%ymm1,%ymm7\nvblendps $204,%ymm3,%ymm1,%ymm1\n"
x_m(7,1,1)"vpaddd %ymm1,%ymm1,%ymm3\nvpmaxud %ymm3,%ymm2,%ymm2\n"x_udi(416,3)x_udi(480,7)
"vshufpd $5,%ymm7,%ymm3,%ymm6\nvblendps $204,%ymm7,%ymm3,%ymm3\n"x_m(6,3,3)
"vpaddd %ymm3,%ymm3,%ymm7\nvpmaxud %ymm7,%ymm2,%ymm2\nvblendps $240,%ymm3,%ymm1,%ymm7\nvperm2f128 $33,%ymm3,%ymm1,%ymm1\n"x_a(7,1,1)
"vmovshdup %ymm1,%ymm3\n"x_a(3,1,1)x_wcx(1,0)"vpermilps $170,%ymm9,%ymm1\n"x_a(1,12,3)x_a(1,0,1)"vpermilps $255,%ymm9,%ymm7\n"
x_a(7,12,6)x_a(7,0,7)"vpermilps $0,%ymm9,%ymm8\n"x_a(8,12,4)x_a(8,0,8)"vpermilps $85,%ymm9,%ymm9\n"x_a(9,12,10)x_a(9,0,9)x_usi(576,11)
x_usi(608,13)x_bax(36,14)x_f(14,11,3)x_f(14,13,1)x_bax(100,14)x_f(14,11,6)x_f(14,13,7)x_bax(-92,14)x_f(14,11,4)x_f(14,13,8)
x_bax(-28,14)x_f(14,11,10)x_f(14,13,9)x_usi(704,14)x_usi(736,15)x_f(14,11,12)
"vpaddd %ymm12,%ymm12,%ymm11\nvpmaxud %ymm11,%ymm5,%ymm5\n"x_f(15,13,0)"vpaddd %ymm0,%ymm0,%ymm11\nvpmaxud %ymm11,%ymm5,%ymm5\n"
x_bax(-84,11)x_f(11,15,8)x_f(11,14,4)x_bax(44,11)x_f(11,15,1)x_f(11,14,3)x_bax(-20,11)x_f(11,15,9)x_f(11,14,10)x_bax(108,11)
x_f(11,15,7)x_f(11,14,6)x_udi(544,11)x_udi(608,13)"vshufpd $5,%ymm13,%ymm11,%ymm14\nvblendps $204,%ymm13,%ymm11,%ymm11\n"x_m(14,11,11)
"vpaddd %ymm11,%ymm11,%ymm13\nvpmaxud %ymm13,%ymm2,%ymm2\n"x_udi(672,13)x_udi(736,14)
"vshufpd $5,%ymm14,%ymm13,%ymm15\nvblendps $204,%ymm14,%ymm13,%ymm13\n"x_m(15,13,13)
"vpaddd %ymm13,%ymm13,%ymm14\nvpmaxud %ymm14,%ymm2,%ymm2\nvblendps $240,%ymm13,%ymm11,%ymm14\nvperm2f128 $33,%ymm13,%ymm11,%ymm11\n"
x_a(14,11,11)"vmovshdup %ymm11,%ymm13\n"x_a(13,11,11)x_wcx(11,-32)x_usi(832,11)x_usi(864,13)x_bax(52,14)x_f(14,11,3)x_f(14,13,1)
x_bax(116,14)x_f(14,11,6)x_f(14,13,7)x_bax(-76,14)x_f(14,11,4)x_f(14,13,8)x_bax(-12,14)x_f(14,11,10)x_f(14,13,9)x_usi(960,14)
x_usi(992,15)x_f(14,11,12)"vpaddd %ymm12,%ymm12,%ymm11\nvpmaxud %ymm11,%ymm5,%ymm5\n"x_f(15,13,0)
"vpaddd %ymm0,%ymm0,%ymm11\nvpmaxud %ymm11,%ymm5,%ymm5\n"x_bax(-68,11)x_f(11,15,8)x_f(11,14,4)x_bax(60,11)x_f(11,15,1)x_f(11,14,3)
x_bax(-4,11)x_f(11,15,9)x_f(11,14,10)x_bax(124,11)x_f(11,15,7)x_f(11,14,6)x_wcx(12,-64)x_wcx(0,-96)x_udi(800,12)x_udi(864,0)
"vshufpd $5,%ymm0,%ymm12,%ymm11\nvblendps $204,%ymm0,%ymm12,%ymm12\n"x_m(11,12,12)
"vpaddd %ymm12,%ymm12,%ymm0\nvpmaxud %ymm0,%ymm2,%ymm0\n"x_udi(928,2)x_udi(992,11)
"vshufpd $5,%ymm11,%ymm2,%ymm13\nvblendps $204,%ymm11,%ymm2,%ymm2\n"x_m(13,2,2)
"vpaddd %ymm2,%ymm2,%ymm11\nvpmaxud %ymm11,%ymm0,%ymm0\nvblendps $240,%ymm2,%ymm12,%ymm11\nvperm2f128 $33,%ymm2,%ymm12,%ymm12\n"
x_a(11,12,12)"vmovshdup %ymm12,%ymm2\n"x_a(2,12,12)x_wdx(12,768)
"vpsubd %ymm5,%ymm0,%ymm12\nvpsubd .Lqzero(%rip),%ymm0,%ymm0\nvpaddd .Lqoffset(%rip),%ymm12,%ymm12\nvpand .Lqsign(%rip),%ymm0,%ymm0\n"
"vpor %ymm0,%ymm12,%ymm12\nvptest .Lqmask(%rip),%ymm12\njnz .Lwide16\n"x_usi(512,12)x_usi(544,0)x_usi(640,2)x_usi(672,5)x_bax(40,11)
x_bax(32,13)x_s(12,11,14)x_s(2,13,15)x_g(14,15,3)x_s(0,11,11)x_s(5,13,13)x_g(11,13,1)x_bax(-88,11)x_bax(-96,13)x_s(12,11,14)
x_s(2,13,15)x_g(14,15,4)x_s(0,11,11)x_s(5,13,13)x_g(11,13,8)x_bax(104,11)x_bax(96,13)x_s(12,11,14)x_s(2,13,15)x_g(14,15,6)x_s(0,11,11)
x_s(5,13,13)x_g(11,13,7)x_bax(-24,11)x_bax(-32,13)x_s(12,11,12)x_s(2,13,2)x_g(12,2,10)x_s(0,11,12)x_s(5,13,0)x_g(12,0,9)x_usi(768,12)
x_usi(800,0)x_usi(896,2)x_usi(928,5)x_bax(56,11)x_bax(48,13)x_s(12,11,14)x_s(2,13,15)x_g(14,15,3)x_s(0,11,11)x_s(5,13,13)x_g(11,13,1)
x_bax(-72,11)x_bax(-80,13)x_s(12,11,14)x_s(2,13,15)x_g(14,15,4)x_s(0,11,11)x_s(5,13,13)x_g(11,13,8)x_bax(120,11)x_bax(112,13)
x_s(12,11,14)x_s(2,13,15)x_g(14,15,6)x_s(0,11,11)x_s(5,13,13)x_g(11,13,7)x_bax(-8,11)x_bax(-16,13)x_s(12,11,12)x_s(2,13,2)x_g(12,2,10)
x_s(0,11,12)x_s(5,13,0)x_g(12,0,9)x_usi(384,12)x_usi(416,0)x_bax(24,2)x_f(2,0,1)x_f(2,12,3)x_bax(88,2)x_f(2,0,7)x_f(2,12,6)x_bax(-40,2)
x_bax(-108,5)x_bax(-104,11)x_f(2,12,10)x_f(2,0,9)x_f(11,12,4)x_usi(352,2)x_bax(-44,12)x_f(11,0,8)x_bax(84,0)x_usi(320,11)x_f(5,2,8)
x_bax(12,13)x_bax(20,14)x_f(14,2,1)x_f(14,11,3)x_f(0,11,6)x_usi(192,14)x_f(12,11,10)x_f(13,14,3)x_usi(224,15)x_f(0,2,7)x_f(5,11,4)
x_bax(-52,0)x_bax(-116,5)x_bax(76,11)x_f(0,15,9)x_f(13,15,1)x_f(0,14,10)x_usi(256,0)x_f(11,14,6)x_f(5,14,4)x_f(5,15,8)x_usi(288,5)
x_bax(16,13)x_f(11,15,7)x_f(13,5,1)x_f(12,2,9)x_f(13,0,3)x_bax(92,2)x_bax(80,11)x_bax(-56,12)x_bax(-48,13)x_bax(8,14)x_f(13,5,9)
x_bax(-112,15)x_f(15,0,4)x_f(15,5,8)x_usi(160,15)x_f(11,5,7)x_f(13,0,10)x_usi(128,5)x_bax(72,13)x_f(14,15,1)x_f(11,0,6)x_bax(-120,0)
x_f(12,15,9)x_f(14,5,3)x_f(13,5,6)x_f(0,5,4)x_bax(28,11)x_f(13,15,7)x_usi(448,13)x_f(11,13,3)x_f(0,15,8)x_usi(480,0)x_f(11,0,1)
x_f(2,13,6)x_f(12,5,10)x_usi(0,5)x_bax(-100,11)x_bax(64,12)x_f(11,0,8)x_bax(-36,14)x_f(2,0,7)x_f(14,0,9)x_usi(32,0)x_f(11,13,4)
x_usi(64,2)x_bax(0,11)x_bax(4,15)x_f(11,5,3)x_f(11,0,1)x_f(12,5,6)x_f(12,0,7)x_bax(-64,11)x_f(11,5,10)x_f(11,0,9)x_f(14,13,10)
x_bax(-128,11)x_f(11,5,4)x_f(11,0,8)x_usi(96,11)x_ucx(-64,12)x_f(15,11,1)x_f(15,2,3)x_wdx(1,160)x_wdx(3,128)x_bcx(24,1)x_a(1,12,3)
x_ucx(-96,13)x_a(1,13,1)"leaq 384(%rdi),%r8\n"x_b8(68,14)x_bax(68,15)x_f(14,2,3)x_f(14,11,1)x_f(15,2,6)x_f(15,11,7)x_wdx(6,192)
x_bcx(8,6)x_a(6,13,14)x_b8(-60,15)x_a(6,12,6)x_f(15,11,14)x_f(15,2,6)x_wdx(7,224)x_bcx(16,7)x_bax(-60,15)x_f(15,2,10)x_f(15,11,9)
x_b8(4,15)x_wdx(9,96)x_wdx(10,64)x_a(7,12,9)x_a(7,13,7)x_f(15,2,9)x_f(15,11,7)x_bax(-124,10)x_f(10,11,8)x_f(10,2,4)x_wdx(4,0)
x_b8(-64,4)x_bcx(0,10)x_a(10,12,12)x_a(10,13,10)x_b8(-124,15)x_f(15,11,10)x_f(15,2,12)x_b8(64,2)x_f(2,0,1)x_f(2,5,3)x_wdx(8,32)
x_f(4,5,6)x_f(4,0,14)x_b8(0,4)x_f(4,5,9)x_f(4,0,7)x_usi(576,4)x_usi(608,2)x_b8(-128,8)x_f(8,5,12)x_f(8,0,10)x_b8(108,0)x_s(2,0,5)
x_s(4,0,11)x_usi(736,0)x_b8(100,8)x_usi(704,13)x_s(13,8,15)x_g(15,11,3)x_b8(36,11)x_s(0,8,8)x_s(13,11,15)x_g(8,5,1)x_b8(44,5)x_s(4,5,8)
x_s(2,5,5)x_s(0,11,11)x_g(11,5,7)x_g(15,8,9)x_b8(-28,5)x_b8(-20,8)x_s(13,5,11)x_s(4,8,15)x_g(11,15,6)x_b8(-92,11)x_s(0,5,5)x_b8(-84,15)
x_s(2,8,8)x_g(5,8,14)x_s(2,15,2)x_s(13,11,5)x_b8(-56,8)x_s(4,15,4)x_s(0,11,0)x_usi(768,11)x_b8(72,13)x_g(0,2,10)x_g(5,4,12)x_usi(160,0)
x_usi(128,2)x_b8(8,4)x_usi(896,5)x_f(13,2,3)x_f(4,2,9)x_f(8,0,14)x_f(13,0,1)x_f(4,0,7)x_b8(112,15)x_b8(-120,13)x_f(8,2,6)x_f(13,0,10)
x_b8(120,0)x_usi(928,4)x_f(13,2,12)x_s(11,0,2)x_s(4,15,8)x_s(5,15,13)x_b8(56,15)x_g(13,2,3)x_usi(800,2)x_s(2,0,0)x_g(8,0,1)x_s(2,15,0)
x_b8(48,8)x_s(4,8,13)x_s(11,15,15)x_g(13,0,7)x_s(5,8,0)x_b8(-8,8)x_g(0,15,9)x_b8(-16,0)x_s(11,8,13)x_s(5,0,15)x_g(15,13,6)x_s(2,8,8)
x_s(4,0,0)x_b8(-80,13)x_b8(-72,15)x_g(0,8,14)x_s(11,15,0)x_s(4,13,4)x_s(5,13,5)x_s(2,15,2)x_g(5,0,12)x_b8(-40,0)x_b8(76,5)x_usi(224,8)
x_usi(192,11)x_f(5,11,3)x_b8(-52,13)x_usi(832,15)x_g(4,2,10)x_b8(-116,2)x_b8(12,4)x_f(13,8,14)x_f(13,11,6)x_b8(24,13)x_f(5,8,1)
x_f(4,8,7)x_usi(416,5)x_f(2,8,10)x_f(4,11,9)x_f(2,11,12)x_b8(-104,2)x_b8(88,4)x_usi(384,8)x_usi(960,11)x_f(4,8,3)x_f(13,5,7)x_f(4,5,1)
x_usi(864,4)x_f(0,8,6)x_f(13,8,9)x_b8(124,13)x_f(2,8,12)x_f(2,5,10)x_s(15,13,2)x_f(0,5,14)x_usi(992,0)x_b8(116,5)x_s(4,13,8)
x_s(11,5,13)x_g(2,13,3)x_b8(60,2)x_s(0,5,5)x_g(8,5,1)x_b8(52,5)x_s(4,2,8)x_s(15,2,2)x_s(11,5,13)x_s(0,5,5)x_g(8,5,7)x_b8(-12,8)
x_s(0,8,5)x_g(2,13,9)x_b8(-4,2)x_s(15,2,13)x_s(11,8,8)x_g(13,8,6)x_usi(544,13)x_b8(-76,8)x_s(0,8,0)x_s(4,2,2)x_s(11,8,8)x_b8(-68,11)
x_g(2,5,14)x_s(15,11,2)x_s(4,11,4)x_b8(84,5)x_usi(320,11)x_usi(352,15)x_g(2,8,12)x_b8(20,2)x_f(5,15,1)x_f(5,11,3)x_usi(640,5)
x_g(4,0,10)x_f(2,15,7)x_b8(-108,0)x_b8(96,4)x_b8(-44,8)x_f(8,11,6)x_f(8,15,14)x_s(5,4,8)x_f(2,11,9)x_f(0,11,12)x_b8(104,2)x_usi(512,11)
x_f(0,15,10)x_s(11,2,0)x_g(0,8,3)x_usi(672,0)x_s(0,4,4)x_b8(40,8)x_s(13,2,2)x_g(2,4,1)x_b8(32,2)x_s(11,8,4)x_s(13,8,8)x_s(5,2,15)
x_g(4,15,9)x_s(0,2,2)x_b8(-32,4)x_g(8,2,7)x_s(5,4,2)x_b8(-24,8)x_s(11,8,15)x_s(13,8,8)x_s(0,4,4)x_g(15,2,6)x_b8(-96,2)x_b8(-88,15)
x_g(8,4,14)x_s(0,2,0)x_s(13,15,8)x_usi(288,4)x_s(11,15,11)x_s(5,2,2)x_g(11,2,12)x_g(8,0,10)x_b8(80,0)x_usi(256,2)x_usi(448,5)x_b8(16,8)
x_f(0,2,3)x_f(0,4,1)x_b8(-48,0)x_f(0,2,6)x_f(0,4,14)x_ucx(-96,0)x_f(8,4,7)x_b8(92,11)x_b8(-112,13)x_f(8,2,9)x_f(13,4,10)x_f(13,2,12)
x_usi(480,8)x_f(11,8,1)x_f(11,5,3)x_ucx(-64,11)x_wdx(3,448)x_bcx(-24,3)x_a(3,0,13)x_wdx(1,480)x_a(3,11,1)"leaq 640(%rdi),%rax\n"
x_bax(-36,3)x_f(3,5,1)x_f(3,8,13)x_b8(-36,3)x_f(3,5,6)x_f(3,8,14)x_wdx(6,320)x_wdx(14,352)x_bcx(-32,6)x_a(6,0,3)x_bax(-100,14)
x_a(6,11,6)x_f(14,5,6)x_f(14,8,3)x_bcx(-16,14)x_b8(28,15)x_f(15,5,9)x_f(15,8,7)x_wdx(9,384)x_bax(28,9)x_a(14,11,15)x_wdx(7,416)
x_a(0,14,14)x_f(9,5,15)x_f(9,8,14)x_b8(-100,7)x_f(7,5,12)x_f(7,8,10)x_wdx(12,256)x_bcx(-8,7)x_wdx(10,288)x_bax(-48,10)x_a(7,11,9)
x_bax(92,12)x_a(7,0,0)x_f(12,5,9)x_f(12,8,0)x_bax(-112,5)x_f(10,4,13)x_f(10,2,1)x_f(5,4,3)x_f(5,2,6)x_bax(-4,5)x_bax(16,7)x_f(7,4,14)
x_usi(832,8)x_bax(80,10)x_f(7,2,15)x_f(10,2,9)x_f(10,4,0)x_usi(864,2)x_bax(-12,4)x_usi(992,10)x_usi(960,11)x_s(8,5,12)x_s(11,4,7)
x_g(7,12,1)x_s(2,5,5)x_bax(52,12)x_s(10,4,4)x_s(11,12,7)x_g(4,5,13)x_bax(60,4)x_s(8,4,5)x_s(2,4,4)x_s(10,12,12)x_g(12,4,14)x_bax(-76,4)
x_bax(-68,12)x_g(7,5,15)x_s(8,12,5)x_s(11,4,7)x_g(7,5,6)x_bax(116,5)x_s(10,4,4)x_bax(124,7)x_s(2,12,12)x_g(4,12,3)x_bax(-104,4)
x_s(8,7,8)x_s(10,5,10)x_s(11,5,5)x_usi(512,11)x_bax(-40,12)x_s(2,7,2)x_g(10,2,0)x_g(5,8,9)x_usi(416,2)x_usi(384,5)x_bax(24,7)
x_bax(88,10)x_f(7,2,14)x_f(7,5,15)x_f(4,5,6)x_f(10,5,9)x_f(12,5,1)x_f(12,2,13)x_f(4,2,3)x_usi(640,7)x_bax(-32,12)x_bax(-24,4)
x_s(11,4,5)x_usi(672,8)x_f(10,2,0)x_s(8,12,10)x_s(7,12,12)x_bax(40,2)x_g(12,5,1)x_usi(544,5)x_s(5,4,4)x_g(10,4,13)x_s(5,2,4)
x_bax(32,10)x_s(8,10,12)x_s(11,2,2)x_g(12,4,14)x_s(7,10,4)x_bax(-88,10)x_g(4,2,15)x_bax(-96,2)x_s(11,10,4)x_s(8,2,12)x_s(7,2,2)
x_s(5,10,10)x_g(12,10,3)x_g(2,4,6)x_bax(96,2)x_bax(104,10)x_s(11,10,11)x_s(5,10,5)x_s(7,2,7)x_g(7,11,9)x_bax(0,4)x_s(8,2,2)x_bax(-56,7)
x_usi(128,10)x_usi(160,11)x_bax(-120,12)x_g(2,5,0)x_f(7,10,1)x_usi(32,2)x_bax(64,5)x_f(7,11,13)x_bax(72,7)x_bax(8,8)x_f(12,11,3)
x_f(12,10,6)x_f(8,11,14)x_bax(-64,12)x_f(7,11,0)x_f(8,10,15)x_f(7,10,9)x_usi(576,7)x_bax(-128,8)x_usi(0,10)x_usi(704,11)x_f(12,10,1)
x_f(12,2,13)x_f(4,10,15)x_f(5,10,9)x_f(4,2,14)x_usi(608,4)x_f(8,10,6)x_f(8,2,3)x_bax(-20,8)x_s(7,8,10)x_f(5,2,0)x_usi(736,2)x_s(4,8,5)
x_bax(-28,12)x_s(11,12,8)x_g(10,8,1)x_bax(44,8)x_s(2,12,12)x_g(5,12,13)x_bax(36,5)x_s(2,5,12)x_s(4,8,10)x_s(7,8,8)x_s(11,5,5)
x_g(10,12,14)x_bax(-92,12)x_s(2,12,10)x_s(11,12,12)x_g(8,5,15)x_bax(-84,5)x_s(7,5,8)x_g(8,12,6)x_bax(100,8)x_s(4,5,5)x_bax(20,12)
x_s(2,8,2)x_s(11,8,8)x_g(5,10,3)x_bax(108,5)x_s(7,5,7)x_bax(-44,10)x_usi(320,11)x_s(4,5,4)x_usi(352,5)x_g(7,8,9)x_usi(800,7)
x_f(10,5,13)x_g(4,2,0)x_f(12,5,14)x_f(10,11,1)x_usi(896,2)x_bax(-108,4)x_bax(-16,8)x_f(4,11,6)x_f(12,11,15)x_bax(84,10)x_f(10,11,9)
x_bax(-8,11)x_s(2,8,12)x_f(4,5,3)x_usi(768,4)x_f(10,5,0)x_s(4,11,10)x_g(10,12,1)x_usi(928,10)x_bax(56,12)x_s(7,11,5)x_s(10,8,8)
x_g(5,8,13)x_s(4,12,5)x_s(7,12,8)x_bax(48,12)x_s(2,12,11)x_g(5,11,15)x_s(10,12,5)x_bax(-80,12)x_g(8,5,14)x_s(2,12,5)x_bax(-72,8)
x_s(4,8,11)x_g(11,5,6)x_s(10,12,5)x_s(7,8,8)x_bax(112,12)x_s(10,12,10)x_g(8,5,3)x_bax(120,5)x_s(7,5,7)x_s(4,5,4)x_s(2,12,5)x_usi(96,2)
x_g(4,5,9)x_g(7,10,0)x_usi(64,4)x_bax(-60,5)x_usi(192,7)x_bax(4,10)x_f(5,2,13)x_bax(-124,8)x_f(10,2,14)x_f(8,4,6)x_f(8,2,3)x_ucx(-64,8)
x_bax(-52,11)x_f(10,4,15)x_bax(68,10)x_f(10,2,0)x_f(10,4,9)x_usi(224,10)x_f(11,10,13)x_f(11,7,1)x_bdx(768,11)x_f(5,4,1)x_wdx(13,608)
x_ucx(-96,5)x_bax(-116,12)"leaq 896(%rdi),%r8\n"x_b8(-116,13)x_wdx(1,576)x_a(8,11,1)x_a(5,11,11)x_f(13,10,11)x_f(13,7,1)x_f(12,10,3)
x_f(12,7,6)x_wdx(3,544)x_bdx(792,3)x_b8(76,13)x_a(3,8,12)x_a(3,5,3)x_wdx(6,512)x_f(13,7,12)x_f(13,10,3)x_bdx(784,6)x_bax(12,13)
x_f(13,7,15)x_f(13,10,14)x_wdx(15,640)x_wdx(14,672)x_b8(12,13)x_a(6,8,14)x_a(6,5,6)x_f(13,7,14)x_f(13,10,6)x_bax(76,13)x_f(13,7,9)
x_f(13,10,0)x_wdx(9,704)x_bdx(776,9)x_wdx(0,736)x_a(8,9,0)x_b8(4,8)x_f(8,4,14)x_f(8,2,6)x_b8(-52,13)x_b8(-124,8)x_a(5,9,5)x_f(13,10,5)
x_f(13,7,0)x_f(8,4,1)x_f(8,2,11)x_b8(68,7)x_f(7,2,3)x_usi(640,8)x_b8(-60,9)x_f(7,4,12)x_usi(672,7)x_b8(-96,10)x_f(9,2,5)x_f(9,4,0)
x_b8(-88,2)x_usi(544,4)x_s(8,10,9)x_usi(512,13)x_s(13,2,15)x_g(15,9,1)x_s(7,10,9)x_b8(40,10)x_s(4,2,2)x_b8(32,15)x_g(2,9,11)x_s(4,10,2)
x_s(13,10,9)x_s(7,15,10)x_s(8,15,15)x_g(2,10,6)x_g(9,15,14)x_b8(104,2)x_b8(96,9)x_s(8,9,10)x_s(13,2,15)x_g(15,10,12)x_b8(-24,10)
x_s(4,2,2)x_b8(-32,15)x_s(7,9,9)x_g(2,9,3)x_s(7,15,2)x_b8(88,7)x_s(4,10,4)x_s(13,10,9)x_usi(768,10)x_s(8,15,8)x_usi(416,13)x_g(4,2,5)
x_g(9,8,0)x_b8(-104,2)x_usi(384,4)x_b8(24,8)x_usi(896,9)x_f(2,4,1)x_f(8,4,14)x_f(2,13,11)x_f(7,13,3)x_b8(-40,2)x_b8(-80,15)x_f(8,13,6)
x_f(7,4,12)x_f(2,13,5)x_b8(-72,7)x_usi(928,8)x_f(2,4,0)x_s(10,7,2)x_s(8,15,4)x_s(9,15,13)x_b8(56,15)x_g(13,2,1)x_usi(800,2)x_s(2,7,7)
x_g(4,7,11)x_s(2,15,4)x_b8(48,7)x_s(8,7,13)x_s(10,15,15)x_g(13,4,6)x_s(9,7,4)x_b8(120,7)x_g(4,15,14)x_b8(112,4)x_s(10,7,13)x_s(9,4,15)
x_s(8,4,4)x_s(2,7,7)x_g(15,13,12)x_b8(-16,13)x_b8(-8,15)x_g(4,7,3)x_s(10,15,4)x_s(8,13,7)x_s(9,13,8)x_s(2,15,2)x_g(8,4,0)x_usi(448,10)
x_b8(-100,4)x_b8(80,8)x_usi(480,9)x_f(4,10,1)x_b8(92,13)x_usi(704,15)x_g(7,2,5)x_b8(28,2)x_f(13,10,12)x_f(13,9,3)x_usi(288,13)
x_b8(-36,7)x_f(4,9,11)x_f(2,9,6)x_b8(-112,4)x_f(7,9,5)x_b8(-48,9)x_f(7,10,0)x_f(2,10,14)x_b8(16,2)x_usi(256,7)x_usi(576,10)x_f(4,7,1)
x_f(2,13,6)x_f(4,13,11)x_usi(736,4)x_f(8,7,12)x_f(2,7,14)x_f(8,13,3)x_f(9,7,0)x_b8(-92,2)x_s(15,2,7)x_f(9,13,5)x_usi(608,8)x_b8(-84,9)
x_s(4,2,2)x_s(10,9,13)x_g(7,13,1)x_b8(36,7)x_s(8,9,9)x_g(2,9,11)x_b8(44,2)x_s(4,7,9)x_s(15,7,7)x_s(8,2,13)x_g(9,13,6)x_b8(108,9)
x_s(10,9,13)x_s(8,9,9)x_s(10,2,2)x_g(7,2,14)x_b8(100,2)x_s(15,2,7)x_g(7,13,12)x_b8(-20,13)x_s(4,2,2)x_s(10,13,10)x_g(2,9,3)x_b8(8,2)
x_b8(-28,7)x_s(8,13,8)x_usi(128,9)x_b8(-120,13)x_s(15,7,15)x_s(4,7,4)x_usi(160,7)x_g(15,10,0)x_usi(864,10)x_usi(960,15)x_g(4,8,5)
x_f(13,7,11)x_f(13,9,1)x_f(2,7,6)x_b8(-56,4)x_b8(-76,8)x_b8(72,13)x_f(13,9,12)x_f(2,9,14)x_s(15,8,2)x_f(13,7,3)x_f(4,9,0)x_b8(-68,9)
x_usi(832,13)x_f(4,7,5)x_s(13,9,4)x_s(10,9,7)x_usi(992,9)x_g(4,2,1)x_b8(60,2)x_s(9,8,4)x_g(7,4,11)x_s(13,2,7)x_s(10,2,8)x_b8(52,2)
x_s(15,2,4)x_g(7,4,14)x_s(9,2,7)x_b8(116,2)x_g(8,7,6)x_s(15,2,7)x_b8(124,8)x_s(9,2,2)x_s(10,8,4)x_s(13,8,8)x_g(8,7,12)x_b8(-12,7)
x_b8(-4,8)x_g(4,2,3)x_s(10,8,2)x_s(9,7,4)x_s(13,8,8)x_s(15,7,7)x_usi(352,9)x_b8(-108,10)x_usi(320,13)x_b8(20,15)x_g(8,7,0)x_g(2,4,5)
x_f(10,9,11)x_f(10,13,1)x_f(15,13,14)x_f(15,9,6)x_b8(84,7)x_b8(-44,4)x_f(7,13,12)x_usi(32,8)x_f(4,13,0)x_f(4,9,5)x_b8(64,4)
x_b8(-128,10)x_f(10,8,11)x_f(7,9,3)x_usi(0,7)x_b8(0,9)x_f(10,7,1)x_f(4,8,3)x_wdx(11,800)x_f(9,7,14)x_b8(-64,2)x_f(2,8,5)x_f(2,7,0)
x_wcx(5,-96)x_f(4,7,12)x_f(9,8,6)x_wcx(0,-128)x_wcx(12,0)x_wcx(14,-64)x_wdx(1,768)x_wcx(3,32)x_wcx(6,-32)
"vstmxcsr -4(%rsp)\ntestl $0x6009,-4(%rsp)\njnz .Lpost16\nvzeroupper\nretq\n.Lpost16:\ntestb $96,-3(%rsp)\njnz .Lwide16\n"
"vzeroupper\njmp td16_post\n.Lwide16:\nmovl $16,%ecx\nmovl $16,%r8d\nmovl $16,%r9d\nvzeroupper\njmp td16_wide\n.size challenge_gemm,.-challenge_gemm\n"
".pushsection .rodata\n.p2align 5\n.Lqzero: .fill 8,4,0x40000000\n.Lqoffset: .fill 8,4,0x04000000\n.Lqmask: .fill 8,4,0xf8000000\n"
".Lqsign: .fill 8,4,0x80000000\n.popsection\n"
);
#endif
