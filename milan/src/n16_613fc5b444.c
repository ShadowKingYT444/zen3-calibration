/* Terry-Ding, MIT. N16 four-depth panel handoff.
 * Keep all eight vectors of a four-depth B block across the change
 * of panels. Finish the last two incoming rows with T=Y+a3*B and
 * T+(a2-a3)*B before adding the two row corrections. This algebraic
 * step uses the B register as the final FMA destination.
 * The row-difference idea also appears in Atreides N32 #62724.
 * Preserve the paired-product and nonfinite protections described below.
 */
/* Terry-Ding, MIT. N16 prefix magnitude certificate.
 * Built from Akemi #47096 via Lexovian #39711 and SohaibAli9 #34156.
 * The idea of measuring A products and all B prefixes comes from
 * Amaraaa123 #62594. Different numerical bounds, reduction and recovery.
 * Replace the old fixed-band test with all 48 individual A products
 * and all 64 B prefix values. Eight lanes independently check a
 * 16-fold ratio at any ordinary scale. Precise general fallback.
 * An overflow or invalid flag causes an integer scan of all C.
 * The older comments below describe their respective upstream versions.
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
"testb $32,%al\njne .Lodd\nleaq 128(%rdi),%rax\n"x_bax(-116,0)x_bax(4,1)x_usi(64,2)x_usi(96,5)x_m(1,2,3)x_m(1,5,1)x_bax(-124,4)
x_bax(68,6)x_m(4,5,8)x_m(6,5,7)x_m(6,2,6)x_bax(-60,9)x_m(2,9,10)x_m(5,9,9)x_m(4,2,4)x_usi(192,11)x_usi(224,12)x_bax(76,13)x_f(0,12,8)
x_bax(12,15)x_f(15,11,3)x_f(0,11,4)x_bax(-52,0)x_f(13,11,6)x_f(0,12,9)x_f(0,11,10)x_f(13,12,7)x_m(2,11,2)"vpaddd %ymm2,%ymm2,%ymm14\n"
x_udi(320,13)x_f(15,12,1)x_m(5,12,5)"vpaddd %ymm5,%ymm5,%ymm15\nvpmaxud %ymm15,%ymm14,%ymm0\n"x_udi(256,14)x_bax(16,15)
"vshufpd $5,%ymm13,%ymm14,%ymm12\nvblendps $204,%ymm13,%ymm14,%ymm13\n"x_udi(448,14)x_udi(384,11)x_m(13,12,13)
"vshufpd $5,%ymm14,%ymm11,%ymm12\nvblendps $204,%ymm14,%ymm11,%ymm14\nvpaddd %ymm13,%ymm13,%ymm11\n"x_m(12,14,12)
"vpaddd %ymm12,%ymm12,%ymm14\nvpmaxud %ymm14,%ymm11,%ymm14\nvblendps $240,%ymm12,%ymm13,%ymm11\nvperm2f128 $33,%ymm12,%ymm13,%ymm13\n"
x_usi(288,12)x_a(13,11,13)"vmovshdup %ymm13,%ymm11\n"x_a(13,11,11)x_bax(80,13)x_f(13,12,7)"leaq 960(%rdx),%rcx\n"x_wcx(11,0)
x_usi(256,11)x_f(13,11,6)x_bax(-112,13)x_f(13,12,8)x_f(13,11,4)x_usi(416,13)x_f(15,12,1)x_f(15,11,3)x_bax(-48,15)x_f(15,12,9)
x_f(15,11,10)x_usi(384,15)x_f(15,11,2)"vpaddd %ymm2,%ymm2,%ymm11\nvpmaxud %ymm11,%ymm0,%ymm0\n"x_bax(-40,11)x_f(13,12,5)
"vpaddd %ymm5,%ymm5,%ymm12\nvpmaxud %ymm12,%ymm0,%ymm0\n"x_f(11,13,9)x_bax(88,12)x_f(11,15,10)x_bax(24,11)x_f(12,13,7)x_f(12,15,6)
x_f(11,15,3)x_bax(-104,12)x_f(12,15,4)x_udi(512,15)x_f(11,13,1)x_udi(576,11)x_f(12,13,8)
"vshufpd $5,%ymm11,%ymm15,%ymm13\nvblendps $204,%ymm11,%ymm15,%ymm15\n"x_udi(640,12)x_m(15,13,13)
"vpaddd %ymm13,%ymm13,%ymm15\nvpmaxud %ymm15,%ymm14,%ymm11\n"x_udi(704,15)
"vshufpd $5,%ymm15,%ymm12,%ymm14\nvblendps $204,%ymm15,%ymm12,%ymm15\n"x_bax(20,12)x_m(15,14,15)
"vpaddd %ymm15,%ymm15,%ymm14\nvpmaxud %ymm14,%ymm11,%ymm11\nvblendps $240,%ymm15,%ymm13,%ymm14\nvperm2f128 $33,%ymm15,%ymm13,%ymm15\n"
x_usi(320,13)x_a(15,14,15)"vmovshdup %ymm15,%ymm14\n"x_a(15,14,15)x_usi(352,14)x_f(12,13,3)x_f(12,14,1)x_bax(-108,12)x_wcx(15,-32)
x_bax(28,15)x_f(12,13,4)x_f(12,14,8)x_bax(84,12)x_f(12,13,6)x_f(12,14,7)x_bax(-44,12)x_f(12,14,9)x_f(12,13,10)x_usi(448,12)x_f(12,13,2)
"vpaddd %ymm2,%ymm2,%ymm13\nvpmaxud %ymm13,%ymm0,%ymm13\n"x_usi(480,0)x_f(15,0,1)x_f(15,12,3)x_bax(-36,15)x_f(15,12,10)x_f(15,0,9)
x_bax(92,15)x_f(15,12,6)x_f(15,0,7)x_bax(-100,15)x_f(15,12,4)x_udi(768,12)x_f(15,0,8)x_udi(960,15)x_f(0,14,5)
"vpaddd %ymm5,%ymm5,%ymm14\nvpmaxud %ymm14,%ymm13,%ymm0\n"x_udi(832,13)
"vshufpd $5,%ymm13,%ymm12,%ymm14\nvblendps $204,%ymm13,%ymm12,%ymm13\n"x_udi(896,12)x_m(14,13,13)
"vpaddd %ymm13,%ymm13,%ymm14\nvpmaxud %ymm14,%ymm11,%ymm11\nvshufpd $5,%ymm15,%ymm12,%ymm14\nvblendps $204,%ymm15,%ymm12,%ymm15\n"
x_usi(128,12)x_m(15,14,14)
"vpaddd %ymm14,%ymm14,%ymm15\nvpmaxud %ymm15,%ymm11,%ymm15\nvblendps $240,%ymm14,%ymm13,%ymm11\nvperm2f128 $33,%ymm14,%ymm13,%ymm14\n"
x_usi(0,13)x_a(14,11,14)"vmovshdup %ymm14,%ymm11\n"x_a(14,11,11)x_bax(-64,14)x_wdx(11,768)x_usi(32,11)x_f(14,13,10)x_f(14,11,9)
x_bax(0,14)x_f(14,13,3)x_f(14,11,1)x_bax(64,14)x_f(14,13,6)x_f(14,11,7)x_bax(-128,14)x_f(14,13,4)x_f(14,11,8)x_usi(160,14)x_f(12,13,2)
x_bax(8,13)x_f(13,14,1)x_f(13,12,3)x_bax(72,13)x_f(13,12,6)x_f(13,14,7)"vpaddd %ymm2,%ymm2,%ymm13\nvpmaxud %ymm13,%ymm0,%ymm13\n"
x_bax(-56,0)x_f(0,12,10)x_f(0,14,9)x_bax(-120,0)x_f(0,12,4)x_usi(896,12)x_f(0,14,8)x_bax(56,0)x_f(14,11,5)
"vpaddd %ymm5,%ymm5,%ymm14\nvpmaxud %ymm14,%ymm13,%ymm14\n"x_wcx(5,-96)x_usi(928,5)x_wcx(2,-64)
"vpsubd %ymm14,%ymm15,%ymm14\nvpsubd .Lqzero(%rip),%ymm15,%ymm15\nvpaddd .Lqoffset(%rip),%ymm14,%ymm14\nvpand .Lqsign(%rip),%ymm15,%ymm15\n"
"vpor %ymm15,%ymm14,%ymm14\nvptest .Lqmask(%rip),%ymm14\njnz .Lwide16\n"x_f(0,5,1)x_f(0,12,3)x_bax(120,2)x_f(2,5,7)x_f(2,12,6)
x_bax(-8,2)x_bax(-76,0)x_bax(-72,11)x_f(2,12,10)x_f(2,5,9)x_f(11,12,4)x_usi(864,2)x_bax(-12,12)x_f(11,5,8)x_bax(116,5)x_usi(832,11)
x_f(0,2,8)x_bax(52,14)x_f(14,2,1)x_f(14,11,3)x_f(5,11,6)x_f(12,11,10)x_f(5,2,7)x_f(0,11,4)x_usi(768,0)x_usi(800,5)x_bax(48,13)
x_f(12,2,9)x_f(13,0,3)x_f(13,5,1)x_bax(124,2)x_bax(112,11)x_bax(-16,13)x_f(13,5,9)x_bax(-80,15)x_f(15,0,4)x_f(15,5,8)x_f(11,5,7)
x_f(13,0,10)x_f(11,0,6)x_bax(60,11)x_usi(960,13)x_f(11,13,3)x_usi(992,0)x_f(11,0,1)x_f(2,13,6)x_f(2,0,7)x_bax(-68,11)x_f(11,0,8)
x_bax(-4,15)x_f(15,0,9)x_f(11,13,4)x_f(15,13,10)"leaq 384(%rdi),%r8\n"x_usi(640,5)x_usi(672,15)x_bax(40,14)x_bax(104,13)x_usi(704,0)
x_usi(736,2)x_bax(-24,12)x_bax(-88,11)x_f(14,5,3)x_f(14,15,1)x_bax(44,14)x_f(13,5,6)x_f(13,15,7)x_bax(108,13)x_f(12,5,10)x_f(12,15,9)
x_bax(-20,12)x_f(11,5,4)x_f(11,15,8)x_bax(-84,11)x_f(14,0,3)x_f(14,2,1)x_f(13,0,6)x_f(13,2,7)x_usi(512,13)x_usi(544,14)x_f(12,0,10)
x_f(12,2,9)x_bax(32,12)x_f(11,0,4)x_f(11,2,8)x_bax(96,11)x_f(12,13,3)x_f(12,14,1)x_bax(-32,12)x_f(11,13,6)x_f(11,14,7)x_bax(-96,11)
x_f(12,13,10)x_f(12,14,9)x_bax(36,12)x_f(11,13,4)x_f(11,14,8)x_usi(576,11)x_f(12,11,3)x_wdx(3,128)x_usi(608,3)x_f(12,3,1)x_wdx(1,160)
x_bax(100,1)x_bax(-28,12)x_f(1,11,6)x_f(1,3,7)x_wdx(6,192)x_wdx(7,224)x_bax(-92,1)x_ucx(-64,6)x_ucx(-96,7)x_f(12,11,10)x_f(12,3,9)
x_wdx(10,64)x_wdx(9,96)x_bcx(24,9)x_a(9,6,10)x_a(9,7,9)x_b8(100,12)x_f(1,11,4)x_f(1,3,8)x_wdx(4,0)x_wdx(8,32)x_bcx(8,1)x_a(1,6,4)
x_a(1,7,1)x_b8(-28,8)x_f(12,11,10)x_f(12,3,9)x_f(8,11,4)x_f(8,3,1)x_b8(36,8)x_b8(-92,12)x_s(12,8,8)x_f(12,11,6)x_f(12,3,7)
"vfmadd213ps %ymm6,%ymm8,%ymm11\nvfmadd213ps %ymm7,%ymm8,%ymm3\n"x_bcx(16,8)x_bcx(0,12)x_a(8,11,11)x_a(8,3,3)x_a(12,6,6)x_a(12,7,7)
x_b8(96,8)x_b8(-32,12)x_f(8,13,10)x_f(8,14,9)x_b8(32,8)x_f(12,13,4)x_f(12,14,1)x_b8(-96,12)x_f(8,13,11)x_f(8,14,3)x_b8(108,8)
x_f(12,13,6)x_f(12,14,7)x_b8(-20,12)x_b8(44,13)x_b8(-84,14)x_f(8,0,10)x_f(8,2,9)x_b8(104,8)x_f(12,0,4)x_f(12,2,1)x_b8(-24,12)
x_f(13,0,11)x_f(13,2,3)x_b8(40,13)x_f(14,0,6)x_f(14,2,7)x_b8(-88,0)x_f(8,5,10)x_f(8,15,9)x_f(12,5,4)x_f(12,15,1)x_f(13,5,11)
x_f(13,15,3)x_f(0,5,6)x_f(0,15,7)x_usi(64,0)x_usi(96,5)x_b8(76,2)x_s(5,2,8)x_s(0,2,2)x_usi(224,12)x_b8(68,13)x_usi(192,14)x_s(14,13,15)
x_g(15,2,10)x_b8(4,2)x_s(12,13,13)x_s(14,2,15)x_g(13,8,9)x_b8(12,8)x_s(0,8,13)x_s(5,8,8)x_s(12,2,2)x_g(2,8,3)x_g(15,13,11)x_b8(-60,2)
x_b8(-52,8)x_s(14,2,13)x_s(0,8,15)x_g(13,15,4)x_b8(-124,13)x_s(12,2,2)x_b8(-116,15)x_s(5,8,8)x_g(2,8,1)x_s(5,15,2)x_s(14,13,5)
x_s(0,15,0)x_s(12,13,8)x_usi(256,12)x_g(8,2,7)x_g(5,0,6)x_usi(384,5)x_b8(80,15)x_b8(88,0)x_usi(416,8)x_s(12,0,2)x_s(8,15,13)
x_s(5,15,14)x_b8(24,15)x_g(14,2,10)x_usi(288,2)x_s(2,0,0)x_g(13,0,9)x_s(2,15,0)x_b8(16,13)x_s(8,13,14)x_s(12,15,15)x_g(14,0,3)
x_s(5,13,0)x_b8(-40,13)x_g(0,15,11)x_b8(-48,0)x_s(12,13,14)x_s(5,0,15)x_g(15,14,4)x_s(2,13,13)x_s(8,0,0)x_b8(-112,14)x_b8(-104,15)
x_g(0,13,1)x_s(12,15,0)x_s(8,14,8)x_s(5,14,5)x_s(2,15,2)x_g(5,0,6)x_usi(320,15)x_g(8,2,7)x_usi(448,0)x_usi(352,2)x_b8(92,12)
x_s(15,12,5)x_usi(480,8)x_b8(84,13)x_s(2,12,12)x_s(0,13,14)x_g(5,14,10)x_b8(28,5)x_s(8,13,13)x_g(12,13,9)x_b8(20,12)x_s(2,5,13)
x_s(15,5,5)x_s(0,12,14)x_s(8,12,12)x_g(13,12,3)x_b8(-44,12)x_s(8,12,13)x_g(5,14,11)x_b8(-36,5)x_s(15,5,14)x_s(0,12,12)x_g(14,12,4)
x_usi(32,12)x_b8(-108,14)x_s(8,14,8)x_s(2,5,5)x_s(0,14,0)x_b8(-100,14)x_g(5,13,1)x_s(15,14,5)x_s(2,14,2)x_g(5,0,6)x_usi(128,5)
x_g(2,8,7)x_b8(64,0)x_s(5,0,2)x_b8(72,8)x_usi(0,13)x_s(13,8,14)x_g(14,2,10)x_usi(160,2)x_s(2,0,0)x_b8(8,14)x_s(12,8,8)x_g(8,0,9)
x_b8(0,0)x_s(13,14,8)x_s(12,14,14)x_s(5,0,15)x_g(8,15,11)x_s(2,0,0)x_b8(-64,8)x_g(14,0,3)x_s(5,8,0)x_b8(-56,14)x_s(13,14,15)
x_s(12,14,14)x_s(2,8,8)x_g(15,0,4)x_b8(-128,0)x_b8(-120,15)x_g(14,8,1)x_s(13,15,8)x_s(5,0,5)x_s(2,0,0)x_s(12,15,2)x_g(8,5,6)x_g(2,0,7)
"leaq 640(%rdi),%rax\n"x_usi(832,12)x_usi(864,15)x_b8(116,5)x_b8(-12,0)x_usi(896,8)x_usi(928,2)x_b8(52,13)x_b8(-76,14)x_f(5,12,10)
x_f(5,15,9)x_b8(120,5)x_f(0,12,4)x_f(0,15,1)x_b8(-8,0)x_f(13,12,11)x_f(13,15,3)x_b8(56,13)x_f(14,12,6)x_f(14,15,7)x_b8(-72,14)
x_f(5,8,10)x_f(5,2,9)x_f(0,8,4)x_f(0,2,1)x_usi(768,0)x_usi(800,5)x_f(13,8,11)x_f(13,2,3)x_b8(112,13)x_f(14,8,6)x_f(14,2,7)x_b8(-16,14)
x_f(13,0,10)x_f(13,5,9)x_b8(48,13)x_f(14,0,4)x_f(14,5,1)x_b8(-80,14)x_f(13,0,11)x_f(13,5,3)x_b8(124,13)x_f(14,0,6)x_f(14,5,7)
x_usi(960,14)x_f(13,14,10)x_wdx(10,448)x_usi(992,10)x_f(13,10,9)x_wdx(9,480)x_b8(-4,9)x_b8(60,13)x_f(9,14,4)x_f(9,10,1)x_wdx(4,320)
x_wdx(1,352)x_b8(-68,1)x_ucx(-64,4)x_ucx(-96,9)x_f(13,14,11)x_f(13,10,3)x_wdx(11,384)x_wdx(3,416)x_bcx(-24,3)x_a(3,4,11)x_a(3,9,3)
x_bax(-4,13)x_f(1,14,6)x_f(1,10,7)x_wdx(6,256)x_wdx(7,288)x_bcx(-32,6)x_a(6,4,1)x_a(6,9,6)x_bax(-68,7)x_f(13,14,11)x_f(13,10,3)
x_f(7,14,1)x_f(7,10,6)x_bax(60,7)x_bax(124,13)x_s(13,7,7)x_f(13,14,4)x_f(13,10,9)
"vfmadd213ps %ymm4,%ymm7,%ymm14\nvfmadd213ps %ymm9,%ymm7,%ymm10\n"x_bcx(-16,7)x_bcx(-8,13)x_a(7,14,14)x_a(7,10,7)x_a(13,4,4)x_a(13,9,9)
x_bax(-16,10)x_bax(-80,13)x_f(10,0,11)x_f(10,5,3)x_bax(48,10)x_f(13,0,1)x_f(13,5,6)x_bax(112,13)x_f(10,0,14)x_f(10,5,7)x_bax(-8,10)
x_f(13,0,4)x_f(13,5,9)x_bax(-72,0)x_bax(56,5)x_bax(120,13)x_f(10,8,11)x_f(10,2,3)x_bax(-12,10)x_f(0,8,1)x_f(0,2,6)x_bax(-76,0)
x_f(5,8,14)x_f(5,2,7)x_bax(52,5)x_f(13,8,4)x_f(13,2,9)x_bax(116,2)x_f(10,12,11)x_f(10,15,3)x_f(0,12,1)x_f(0,15,6)x_f(5,12,14)
x_f(5,15,7)x_f(2,12,4)x_f(2,15,9)x_bax(-36,5)x_usi(320,8)x_usi(352,2)x_bax(-44,0)x_usi(480,10)x_usi(448,12)x_s(8,5,13)x_s(12,0,15)
x_g(15,13,11)x_s(2,5,5)x_bax(20,13)x_s(10,0,0)x_s(12,13,15)x_g(0,5,3)x_bax(28,0)x_s(8,0,5)x_s(2,0,0)x_s(10,13,13)x_g(13,0,7)
x_bax(-108,0)x_bax(-100,13)x_g(15,5,14)x_s(8,13,5)x_s(12,0,15)x_g(15,5,1)x_bax(84,5)x_s(10,0,0)x_bax(92,15)x_s(2,13,13)x_g(0,13,6)
x_s(8,15,8)x_s(10,5,10)x_s(12,5,5)x_usi(0,0)x_s(2,15,2)x_g(10,2,9)x_g(5,8,4)x_usi(128,2)x_bax(-64,5)x_bax(-56,8)x_s(0,8,10)
x_usi(160,13)x_s(13,5,12)x_s(2,5,5)x_bax(8,15)x_g(5,10,11)x_usi(32,5)x_s(5,8,8)x_g(12,8,3)x_s(5,15,8)x_bax(0,10)x_s(13,10,12)
x_s(0,15,15)x_g(12,8,7)x_s(2,10,8)x_bax(-120,10)x_g(8,15,14)x_bax(-128,8)x_s(0,10,12)x_s(13,8,15)x_s(2,8,8)x_s(5,10,10)x_g(15,10,6)
x_g(8,12,1)x_bax(64,8)x_bax(72,10)x_s(0,10,0)x_s(5,10,5)x_s(2,8,2)x_g(2,0,4)x_s(13,8,0)x_g(0,5,9)x_usi(64,0)x_usi(192,13)x_usi(96,2)
x_bax(-52,8)x_s(0,8,10)x_usi(224,5)x_s(2,8,8)x_bax(-60,12)x_s(13,12,15)x_g(10,15,11)x_bax(12,10)x_s(5,12,12)x_g(8,12,3)x_bax(4,8)
x_s(5,8,12)x_s(2,10,15)x_s(0,10,10)x_s(13,8,8)x_g(15,12,7)x_bax(-124,12)x_s(5,12,15)x_s(13,12,12)x_g(10,8,14)x_bax(-116,8)x_s(0,8,10)
x_g(10,12,1)x_bax(68,10)x_s(2,8,8)x_s(5,10,5)x_s(13,10,10)x_g(8,15,6)x_bax(76,8)x_s(0,8,0)x_s(2,8,2)x_g(0,10,4)x_usi(288,0)x_g(2,5,9)
x_usi(384,2)x_bax(-48,8)x_bax(-40,5)x_s(2,8,13)x_usi(256,10)x_s(10,5,12)x_g(12,13,11)x_usi(416,12)x_bax(24,13)x_s(0,5,5)x_s(12,8,8)
x_g(5,8,3)x_s(10,13,8)x_s(0,13,5)x_bax(16,13)x_s(2,13,15)x_g(8,15,14)x_s(12,13,8)x_bax(-112,13)x_g(5,8,7)x_s(2,13,5)x_bax(-104,8)
x_s(10,8,15)x_g(15,5,1)x_s(12,13,5)x_s(0,8,8)x_bax(80,13)x_s(12,13,12)x_g(8,5,6)x_bax(88,5)x_s(0,5,0)x_s(10,5,5)x_s(2,13,2)x_g(5,2,4)
x_g(0,12,9)"leaq 896(%rdi),%r8\n"x_usi(512,0)x_usi(544,2)x_bax(-32,8)x_bax(-96,10)x_usi(640,5)x_usi(672,12)x_bax(32,13)x_bax(96,15)
x_f(8,0,11)x_f(8,2,3)x_bax(-24,8)x_f(10,0,1)x_f(10,2,6)x_bax(-88,10)x_f(13,0,14)x_f(13,2,7)x_bax(40,13)x_f(15,0,4)x_f(15,2,9)
x_bax(104,15)x_f(8,5,11)x_f(8,12,3)x_f(10,5,1)x_f(10,12,6)x_usi(576,8)x_usi(608,10)x_f(13,5,14)x_f(13,12,7)x_bax(-28,13)x_f(15,5,4)
x_f(15,12,9)x_bax(-92,15)x_f(13,8,11)x_f(13,10,3)x_bax(36,13)x_f(15,8,1)x_f(15,10,6)x_bax(100,15)x_f(13,8,14)x_f(13,10,7)x_bax(-20,13)
x_f(15,8,4)x_f(15,10,9)x_usi(704,15)x_f(13,15,11)x_wdx(11,576)x_usi(736,11)x_f(13,11,3)x_wdx(3,608)x_bax(-84,3)x_bax(44,13)x_f(3,15,1)
x_f(3,11,6)x_wdx(1,512)x_wdx(6,544)x_bax(108,1)x_ucx(-64,3)x_ucx(-96,6)x_f(13,15,14)x_f(13,11,7)x_wdx(14,640)x_wdx(7,672)x_bdx(768,13)
x_a(3,13,7)x_a(6,13,13)x_b8(-84,14)x_f(1,15,4)x_f(1,11,9)x_wdx(4,704)x_wdx(9,736)x_bdx(792,1)x_a(1,3,4)x_a(1,6,1)x_b8(108,9)
x_f(14,15,7)x_f(14,11,13)x_f(9,15,4)x_f(9,11,1)x_b8(44,9)x_b8(-20,14)x_s(14,9,9)x_f(14,15,3)x_f(14,11,6)
"vfmadd213ps %ymm3,%ymm9,%ymm15\nvfmadd213ps %ymm6,%ymm9,%ymm11\n"x_bdx(784,9)x_bdx(776,14)x_a(9,15,15)x_a(9,11,9)x_a(14,3,3)
x_a(14,6,6)x_b8(-92,11)x_b8(100,14)x_f(11,8,7)x_f(11,10,13)x_b8(36,11)x_f(14,8,4)x_f(14,10,1)x_b8(-28,14)x_f(11,8,15)x_f(11,10,9)
x_b8(-88,11)x_f(14,8,3)x_f(14,10,6)x_b8(104,8)x_b8(40,10)x_b8(-24,14)x_f(11,5,7)x_f(11,12,13)x_b8(-96,11)x_f(8,5,4)x_f(8,12,1)
x_b8(96,8)x_f(10,5,15)x_f(10,12,9)x_b8(32,10)x_f(14,5,3)x_f(14,12,6)x_b8(-32,5)x_f(11,0,7)x_f(11,2,13)x_f(8,0,4)x_f(8,2,1)x_f(10,0,15)
x_f(10,2,9)x_f(5,0,3)x_f(5,2,6)x_usi(128,8)x_usi(160,0)x_b8(-128,10)x_b8(-120,2)x_usi(32,5)x_s(8,10,11)x_usi(0,12)x_s(12,2,14)
x_g(14,11,7)x_s(0,10,10)x_b8(8,11)x_s(5,2,2)x_b8(0,14)x_g(2,10,13)x_s(5,11,2)x_s(12,11,10)x_s(0,14,11)x_s(8,14,14)x_g(2,11,9)
x_g(10,14,15)x_b8(72,2)x_b8(64,10)x_s(8,10,11)x_s(12,2,14)x_g(14,11,4)x_b8(-56,11)x_s(5,2,2)x_b8(-64,14)x_s(0,10,10)x_g(2,10,1)
x_s(0,14,2)x_b8(120,0)x_s(5,11,5)x_s(12,11,10)x_usi(256,11)x_s(8,14,8)x_usi(928,12)x_g(5,2,6)x_g(10,8,3)x_b8(-72,2)x_usi(896,5)
x_b8(56,8)x_usi(384,10)x_f(2,5,7)x_f(8,5,15)x_f(2,12,13)x_f(0,12,1)x_b8(-8,2)x_b8(-112,14)x_f(8,12,9)x_f(0,5,4)x_f(2,12,6)x_b8(-104,0)
x_usi(416,8)x_f(2,5,3)x_s(11,0,2)x_s(8,14,5)x_s(10,14,12)x_b8(24,14)x_g(12,2,7)x_usi(288,2)x_s(2,0,0)x_g(5,0,13)x_s(2,14,0)x_b8(16,5)
x_s(8,5,12)x_s(11,14,14)x_g(12,0,9)x_s(10,5,0)x_b8(88,5)x_g(0,14,15)x_b8(80,0)x_s(11,5,12)x_s(10,0,14)x_s(8,0,0)x_s(2,5,5)x_g(14,12,4)
x_b8(-48,12)x_b8(-40,14)x_g(0,5,1)x_s(11,14,0)x_s(8,12,5)x_s(10,12,8)x_s(2,14,2)x_g(8,0,3)x_usi(960,10)x_b8(-68,0)x_b8(112,8)
x_usi(992,11)x_f(0,10,7)x_b8(124,12)x_usi(192,14)x_g(5,2,6)x_b8(60,2)x_f(12,10,4)x_f(12,11,1)x_usi(800,5)x_b8(-4,12)x_f(0,11,13)
x_f(2,11,9)x_b8(-80,0)x_f(12,11,6)x_b8(-16,11)x_f(12,10,3)x_f(2,10,15)x_b8(48,2)x_usi(768,10)x_usi(64,12)x_f(0,10,7)x_f(2,5,9)
x_f(0,5,13)x_usi(224,0)x_f(8,10,4)x_f(2,10,15)x_f(8,5,1)x_f(11,10,3)x_b8(-124,2)x_s(14,2,8)x_f(11,5,6)x_usi(96,5)x_b8(-116,10)
x_s(0,2,2)x_s(12,10,11)x_g(8,11,7)x_b8(4,8)x_s(5,10,10)x_g(2,10,13)x_b8(12,2)x_s(0,8,10)x_s(14,8,8)x_s(5,2,11)x_g(10,11,9)x_b8(76,10)
x_s(12,10,11)x_s(5,10,10)x_s(12,2,2)x_g(8,2,15)x_b8(68,2)x_s(14,2,8)x_g(8,11,4)x_b8(-52,8)x_s(0,2,2)x_s(12,8,11)x_g(2,10,1)x_b8(-60,2)
x_s(5,8,8)x_s(14,2,5)x_s(0,2,0)x_g(5,11,3)x_usi(352,10)x_usi(448,2)x_g(0,8,6)x_b8(-108,8)x_s(2,8,0)x_b8(-100,5)x_usi(320,11)
x_s(11,5,12)x_s(10,5,5)x_usi(480,14)x_g(12,0,7)x_b8(28,0)x_s(14,8,8)x_g(5,8,13)x_s(11,0,5)x_s(10,0,8)x_b8(20,0)x_s(2,0,12)x_g(5,12,15)
x_s(14,0,0)x_b8(84,5)x_g(8,0,9)x_s(2,5,0)x_b8(92,8)x_s(14,5,5)x_s(10,8,12)x_s(11,8,8)x_g(8,0,4)x_b8(-44,0)x_b8(-36,8)x_g(12,5,1)
x_s(10,8,5)x_s(14,0,10)x_s(11,8,8)x_s(2,0,0)x_usi(864,2)x_b8(-76,11)x_usi(832,12)x_b8(52,14)x_g(8,0,3)x_g(5,10,6)x_f(11,2,13)
x_f(11,12,7)x_f(14,12,15)x_f(14,2,9)x_b8(116,0)x_b8(-12,5)x_f(0,12,4)x_f(5,2,6)x_f(5,12,3)x_f(0,2,1)x_wdx(13,800)x_wcx(6,-96)
x_wcx(3,-128)x_wcx(4,0)x_wcx(15,-64)x_wdx(7,768)x_wcx(1,32)x_wcx(9,-32)
"vstmxcsr -4(%rsp)\ntestl $0x6009,-4(%rsp)\njnz .Lpost16\nvzeroupper\nretq\n.p2align 6\n.Lodd:\nleaq 128(%rdi),%rax\n"x_bax(-84,0)
x_bax(36,1)x_usi(576,2)x_m(1,2,3)x_bax(-92,4)x_usi(608,5)x_m(1,5,1)x_bax(100,6)x_m(4,5,8)x_m(6,5,7)x_m(6,2,6)x_bax(-28,9)x_m(2,9,10)
x_m(5,9,9)x_m(4,2,4)x_usi(704,11)x_usi(736,12)x_bax(108,13)x_f(0,12,8)x_bax(44,14)x_f(14,11,3)x_f(0,11,4)x_bax(-20,0)x_f(13,11,6)
x_f(0,12,9)x_f(0,11,10)x_f(13,12,7)x_m(2,11,0)"vpaddd %ymm0,%ymm0,%ymm11\n"x_udi(352,13)x_m(5,12,5)
"vpaddd %ymm5,%ymm5,%ymm15\nvpmaxud %ymm15,%ymm11,%ymm2\n"x_f(14,12,1)x_udi(288,15)
"vblendps $204,%ymm13,%ymm15,%ymm11\nvshufpd $5,%ymm13,%ymm15,%ymm15\n"x_m(15,11,13)"vpaddd %ymm13,%ymm13,%ymm11\n"x_udi(416,12)
x_udi(480,15)"vblendps $204,%ymm15,%ymm12,%ymm14\nvshufpd $5,%ymm15,%ymm12,%ymm12\n"x_bax(48,15)x_m(12,14,14)
"vpaddd %ymm14,%ymm14,%ymm12\nvpmaxud %ymm12,%ymm11,%ymm11\nvblendps $240,%ymm14,%ymm13,%ymm12\nvperm2f128 $33,%ymm14,%ymm13,%ymm14\n"
x_usi(800,13)x_a(14,12,14)"vmovshdup %ymm14,%ymm12\n"x_a(14,12,12)x_bax(112,14)x_f(14,13,7)"leaq 960(%rdx),%rcx\n"x_wcx(12,0)
x_usi(768,12)x_f(14,12,6)x_bax(-80,14)x_f(14,13,8)x_f(14,12,4)x_usi(928,14)x_f(15,13,1)x_f(15,12,3)x_bax(-16,15)x_f(15,13,9)
x_f(14,13,5)"vpaddd %ymm5,%ymm5,%ymm13\nvpmaxud %ymm13,%ymm2,%ymm13\n"x_usi(896,2)x_f(2,12,0)x_f(15,12,10)
"vpaddd %ymm0,%ymm0,%ymm15\nvpmaxud %ymm15,%ymm13,%ymm13\n"x_bax(-8,15)x_f(15,14,9)x_bax(120,12)x_f(15,2,10)x_bax(56,15)x_f(12,14,7)
x_f(12,2,6)x_f(15,2,3)x_bax(-72,12)x_f(12,2,4)x_udi(544,2)x_f(15,14,1)x_udi(608,15)x_f(12,14,8)"vblendps $204,%ymm15,%ymm2,%ymm14\n"
x_udi(672,12)"vshufpd $5,%ymm15,%ymm2,%ymm15\n"x_m(15,14,14)"vpaddd %ymm14,%ymm14,%ymm15\nvpmaxud %ymm15,%ymm11,%ymm2\n"x_udi(736,15)
"vshufpd $5,%ymm15,%ymm12,%ymm11\nvblendps $204,%ymm15,%ymm12,%ymm15\n"x_bax(52,12)x_m(15,11,15)
"vpaddd %ymm15,%ymm15,%ymm11\nvpmaxud %ymm11,%ymm2,%ymm11\nvblendps $240,%ymm15,%ymm14,%ymm2\nvperm2f128 $33,%ymm15,%ymm14,%ymm15\n"
x_usi(832,14)x_a(15,2,15)"vmovshdup %ymm15,%ymm2\n"x_a(15,2,15)x_usi(864,2)x_f(12,14,3)x_f(12,2,1)x_bax(-76,12)x_wcx(15,-32)
x_bax(60,15)x_f(12,14,4)x_f(12,2,8)x_bax(116,12)x_f(12,14,6)x_f(12,2,7)x_bax(-12,12)x_f(12,2,9)x_f(12,14,10)x_usi(960,12)x_f(12,14,0)
"vpaddd %ymm0,%ymm0,%ymm14\nvpmaxud %ymm14,%ymm13,%ymm13\n"x_usi(992,14)x_f(15,14,1)x_f(15,12,3)x_bax(-4,15)x_f(15,12,10)x_f(15,14,9)
x_bax(124,15)x_f(15,12,6)x_f(15,14,7)x_bax(-68,15)x_f(15,12,4)x_udi(800,12)x_f(15,14,8)x_udi(992,15)x_f(14,2,5)
"vpaddd %ymm5,%ymm5,%ymm14\nvpmaxud %ymm14,%ymm13,%ymm2\n"x_udi(864,13)
"vshufpd $5,%ymm13,%ymm12,%ymm14\nvblendps $204,%ymm13,%ymm12,%ymm13\n"x_udi(928,12)x_m(14,13,13)
"vpaddd %ymm13,%ymm13,%ymm14\nvpmaxud %ymm14,%ymm11,%ymm11\nvshufpd $5,%ymm15,%ymm12,%ymm14\nvblendps $204,%ymm15,%ymm12,%ymm15\n"
x_usi(640,12)x_m(15,14,14)
"vpaddd %ymm14,%ymm14,%ymm15\nvpmaxud %ymm15,%ymm11,%ymm15\nvblendps $240,%ymm14,%ymm13,%ymm11\nvperm2f128 $33,%ymm14,%ymm13,%ymm14\n"
x_usi(512,13)x_a(14,11,14)"vmovshdup %ymm14,%ymm11\n"x_a(14,11,11)x_bax(-32,14)x_wdx(11,768)x_usi(544,11)x_f(14,13,10)x_f(14,11,9)
x_bax(32,14)x_f(14,13,3)x_f(14,11,1)x_bax(96,14)x_f(14,13,6)x_f(14,11,7)x_bax(-96,14)x_f(14,13,4)x_f(14,11,8)x_usi(672,14)x_f(12,13,0)
x_bax(40,13)x_f(13,14,1)x_f(13,12,3)x_bax(104,13)x_f(13,12,6)x_f(13,14,7)"vpaddd %ymm0,%ymm0,%ymm13\nvpmaxud %ymm13,%ymm2,%ymm13\n"
x_bax(-24,2)x_f(2,12,10)x_f(2,14,9)x_bax(-88,2)x_f(2,12,4)x_usi(384,12)x_wcx(0,-64)x_f(2,14,8)x_f(14,11,5)
"vpaddd %ymm5,%ymm5,%ymm14\nvpmaxud %ymm14,%ymm13,%ymm14\n"x_wcx(5,-96)x_usi(416,0)x_bax(24,2)
"vpsubd %ymm14,%ymm15,%ymm14\nvpsubd .Lqzero(%rip),%ymm15,%ymm15\nvpaddd .Lqoffset(%rip),%ymm14,%ymm14\nvpand .Lqsign(%rip),%ymm15,%ymm15\n"
"vpor %ymm15,%ymm14,%ymm14\nvptest .Lqmask(%rip),%ymm14\njnz .Lwide16\n"x_f(2,0,1)x_f(2,12,3)x_bax(88,2)x_f(2,0,7)x_f(2,12,6)
x_bax(-40,2)x_bax(-108,5)x_bax(-104,11)x_f(2,12,10)x_f(2,0,9)x_f(11,12,4)x_usi(352,2)x_bax(-44,12)x_f(11,0,8)x_bax(84,0)x_usi(320,11)
x_f(5,2,8)x_bax(20,14)x_f(14,2,1)x_f(14,11,3)x_f(0,11,6)x_f(12,11,10)x_f(0,2,7)x_f(5,11,4)x_usi(256,0)x_usi(288,5)x_bax(16,13)
x_f(13,5,1)x_f(12,2,9)x_f(13,0,3)x_bax(92,2)x_bax(80,11)x_bax(-48,13)x_f(13,5,9)x_bax(-112,15)x_f(15,0,4)x_f(15,5,8)x_f(11,5,7)
x_f(13,0,10)x_f(11,0,6)x_bax(28,11)x_usi(448,13)x_f(11,13,3)x_usi(480,0)x_f(11,0,1)x_f(2,13,6)x_bax(-100,11)x_f(11,0,8)x_bax(-36,14)
x_f(2,0,7)x_f(14,0,9)x_f(11,13,4)x_f(14,13,10)"leaq 384(%rdi),%r8\n"x_usi(128,5)x_usi(160,15)x_bax(8,14)x_bax(72,13)x_usi(192,0)
x_usi(224,2)x_bax(-56,12)x_bax(-120,11)x_f(14,5,3)x_f(14,15,1)x_bax(12,14)x_f(13,5,6)x_f(13,15,7)x_bax(76,13)x_f(12,5,10)x_f(12,15,9)
x_bax(-52,12)x_f(11,5,4)x_f(11,15,8)x_bax(-116,11)x_f(14,0,3)x_f(14,2,1)x_f(13,0,6)x_f(13,2,7)x_usi(0,13)x_usi(32,14)x_f(12,0,10)
x_f(12,2,9)x_bax(0,12)x_f(11,0,4)x_f(11,2,8)x_bax(64,11)x_f(12,13,3)x_f(12,14,1)x_bax(-64,12)x_f(11,13,6)x_f(11,14,7)x_bax(-128,11)
x_f(12,13,10)x_f(12,14,9)x_bax(4,12)x_f(11,13,4)x_f(11,14,8)x_usi(64,11)x_f(12,11,3)x_wdx(3,128)x_usi(96,3)x_f(12,3,1)x_wdx(1,160)
x_bax(68,1)x_bax(-60,12)x_f(1,11,6)x_f(1,3,7)x_wdx(6,192)x_wdx(7,224)x_bax(-124,1)x_ucx(-64,6)x_ucx(-96,7)x_f(12,11,10)x_f(12,3,9)
x_wdx(10,64)x_wdx(9,96)x_bcx(24,9)x_a(9,6,10)x_a(9,7,9)x_b8(68,12)x_f(1,11,4)x_f(1,3,8)x_wdx(4,0)x_wdx(8,32)x_bcx(8,1)x_a(1,6,4)
x_a(1,7,1)x_b8(-60,8)x_f(12,11,10)x_f(12,3,9)x_f(8,11,4)x_f(8,3,1)x_b8(4,8)x_b8(-124,12)x_s(12,8,8)x_f(12,11,6)x_f(12,3,7)
"vfmadd213ps %ymm6,%ymm8,%ymm11\nvfmadd213ps %ymm7,%ymm8,%ymm3\n"x_bcx(16,8)x_bcx(0,12)x_a(8,11,11)x_a(8,3,3)x_a(12,6,6)x_a(12,7,7)
x_b8(64,8)x_b8(-64,12)x_f(8,13,10)x_f(8,14,9)x_b8(0,8)x_f(12,13,4)x_f(12,14,1)x_b8(-128,12)x_f(8,13,11)x_f(8,14,3)x_b8(76,8)
x_f(12,13,6)x_f(12,14,7)x_b8(-52,13)x_b8(12,12)x_b8(-116,14)x_f(8,0,10)x_f(8,2,9)x_b8(72,8)x_f(13,0,4)x_f(13,2,1)x_b8(-56,13)
x_f(12,0,11)x_f(12,2,3)x_b8(8,12)x_f(14,0,6)x_f(14,2,7)x_b8(-120,0)x_f(8,5,10)x_f(8,15,9)x_f(13,5,4)x_f(13,15,1)x_f(12,5,11)
x_f(12,15,3)x_f(0,5,6)x_f(0,15,7)x_usi(576,0)x_usi(608,2)x_b8(108,5)x_s(2,5,8)x_s(0,5,5)x_usi(736,12)x_b8(100,13)x_usi(704,14)
x_s(14,13,15)x_g(15,5,10)x_b8(36,5)x_s(12,13,13)x_s(14,5,15)x_g(13,8,9)x_b8(44,8)x_s(0,8,13)x_s(2,8,8)x_s(12,5,5)x_g(5,8,3)
x_g(15,13,11)x_b8(-28,5)x_b8(-20,8)x_s(14,5,13)x_s(0,8,15)x_g(13,15,4)x_b8(-92,13)x_s(12,5,5)x_b8(-84,15)x_s(2,8,8)x_g(5,8,1)
x_s(2,15,2)x_s(14,13,5)x_s(0,15,0)x_s(12,13,8)x_usi(768,12)x_g(8,2,7)x_g(5,0,6)x_usi(896,5)x_b8(112,15)x_b8(120,0)x_usi(928,2)
x_s(12,0,8)x_s(2,15,13)x_s(5,15,14)x_b8(56,15)x_g(14,8,10)x_usi(800,8)x_s(8,0,0)x_g(13,0,9)x_s(8,15,0)x_b8(48,13)x_s(2,13,14)
x_s(12,15,15)x_g(14,0,3)x_s(5,13,0)x_b8(-8,13)x_g(0,15,11)x_b8(-16,0)x_s(12,13,14)x_s(5,0,15)x_g(15,14,4)x_s(8,13,13)x_s(2,0,0)
x_b8(-80,14)x_b8(-72,15)x_g(0,13,1)x_s(12,15,0)x_s(2,14,2)x_s(5,14,5)x_s(8,15,8)x_g(5,0,6)x_usi(832,15)x_g(2,8,7)x_usi(960,0)
x_usi(864,2)x_b8(124,13)x_s(15,13,5)x_usi(992,8)x_b8(116,12)x_s(2,13,13)x_s(0,12,14)x_g(5,14,10)x_b8(60,5)x_s(8,12,12)x_g(13,12,9)
x_b8(52,12)x_s(2,5,13)x_s(15,5,5)x_s(0,12,14)x_s(8,12,12)x_g(13,12,3)x_b8(-12,12)x_s(8,12,13)x_g(5,14,11)x_b8(-4,5)x_s(15,5,14)
x_s(0,12,12)x_g(14,12,4)x_usi(544,12)x_b8(-76,14)x_s(8,14,8)x_s(2,5,5)x_s(0,14,0)x_b8(-68,14)x_g(5,13,1)x_s(15,14,5)x_s(2,14,2)
x_g(5,0,6)x_usi(640,5)x_g(2,8,7)x_b8(96,0)x_s(5,0,8)x_b8(104,2)x_usi(512,13)x_s(13,2,14)x_g(14,8,10)x_usi(672,8)x_s(8,0,0)x_b8(40,14)
x_s(12,2,2)x_g(2,0,9)x_b8(32,2)x_s(13,14,0)x_s(12,14,14)x_s(5,2,15)x_g(0,15,11)x_s(8,2,2)x_b8(-32,0)x_g(14,2,3)x_s(5,0,2)x_b8(-24,14)
x_s(13,14,15)x_s(12,14,14)x_s(8,0,0)x_g(15,2,4)x_b8(-96,2)x_b8(-88,15)x_g(14,0,1)x_s(8,2,0)x_s(12,15,8)x_s(13,15,12)x_s(5,2,2)
x_g(12,2,6)x_g(8,0,7)"leaq 640(%rdi),%rax\n"x_usi(320,0)x_usi(352,15)x_b8(84,5)x_b8(-44,8)x_usi(384,2)x_usi(416,12)x_b8(20,13)
x_b8(-108,14)x_f(5,0,10)x_f(5,15,9)x_b8(88,5)x_f(8,0,4)x_f(8,15,1)x_b8(-40,8)x_f(13,0,11)x_f(13,15,3)x_b8(24,13)x_f(14,0,6)x_f(14,15,7)
x_b8(-104,14)x_f(5,2,10)x_f(5,12,9)x_f(8,2,4)x_f(8,12,1)x_usi(256,5)x_usi(288,8)x_f(13,2,11)x_f(13,12,3)x_b8(80,13)x_f(14,2,6)
x_f(14,12,7)x_b8(-48,14)x_f(13,5,10)x_f(13,8,9)x_b8(16,13)x_f(14,5,4)x_f(14,8,1)x_b8(-112,14)x_f(13,5,11)x_f(13,8,3)x_b8(92,13)
x_f(14,5,6)x_f(14,8,7)x_usi(448,14)x_f(13,14,10)x_wdx(10,448)x_usi(480,10)x_f(13,10,9)x_wdx(9,480)x_b8(-36,9)x_b8(28,13)x_f(9,14,4)
x_f(9,10,1)x_wdx(4,320)x_wdx(1,352)x_b8(-100,1)x_ucx(-64,4)x_ucx(-96,9)x_f(13,14,11)x_f(13,10,3)x_wdx(11,384)x_wdx(3,416)x_bcx(-24,3)
x_a(3,4,11)x_a(3,9,13)x_bax(-36,3)x_f(1,14,6)x_f(1,10,7)x_wdx(6,256)x_wdx(7,288)x_bcx(-32,6)x_a(6,4,1)x_a(6,9,6)x_bax(-100,7)
x_f(3,14,11)x_f(3,10,13)x_f(7,14,1)x_f(7,10,6)x_bax(28,3)x_bax(92,7)x_s(7,3,3)x_f(7,14,4)x_f(7,10,9)
"vfmadd213ps %ymm4,%ymm3,%ymm14\nvfmadd213ps %ymm9,%ymm3,%ymm10\n"x_bcx(-16,3)x_bcx(-8,7)x_a(3,14,14)x_a(3,10,3)x_a(7,4,4)x_a(7,9,7)
x_bax(-48,10)x_bax(-112,9)x_f(10,5,11)x_f(10,8,13)x_bax(16,10)x_f(9,5,1)x_f(9,8,6)x_bax(80,9)x_f(10,5,14)x_f(10,8,3)x_bax(-40,10)
x_f(9,5,4)x_f(9,8,7)x_bax(-104,5)x_bax(24,8)x_bax(88,9)x_f(10,2,11)x_f(10,12,13)x_bax(-44,10)x_f(5,2,1)x_f(5,12,6)x_bax(-108,5)
x_f(8,2,14)x_f(8,12,3)x_bax(20,8)x_f(9,2,4)x_f(9,12,7)x_bax(84,2)x_f(10,0,11)x_f(10,15,13)x_f(5,0,1)x_f(5,15,6)x_f(8,0,14)x_f(8,15,3)
x_f(2,0,4)x_f(2,15,7)x_bax(-4,5)x_usi(832,8)x_usi(864,2)x_bax(-12,0)x_usi(992,10)x_usi(960,9)x_s(8,5,12)x_s(9,0,15)x_g(15,12,11)
x_s(2,5,5)x_bax(52,12)x_s(10,0,0)x_s(9,12,15)x_g(0,5,13)x_bax(60,0)x_s(8,0,5)x_s(2,0,0)x_s(10,12,12)x_g(12,0,3)x_bax(-76,0)
x_bax(-68,12)x_g(15,5,14)x_s(8,12,5)x_s(9,0,15)x_g(15,5,1)x_bax(116,5)x_s(10,0,0)x_bax(124,15)x_s(2,12,12)x_g(0,12,6)x_s(8,15,8)
x_s(10,5,10)x_s(9,5,5)x_usi(512,0)x_s(2,15,2)x_g(10,2,7)x_g(5,8,4)x_usi(640,2)x_bax(-32,12)x_bax(-24,5)x_s(0,5,8)x_usi(672,9)
x_s(9,12,10)x_s(2,12,12)x_bax(40,15)x_g(12,8,11)x_usi(544,8)x_s(8,5,5)x_g(10,5,13)x_s(8,15,5)x_bax(32,10)x_s(9,10,12)x_s(0,15,15)
x_g(12,5,3)x_s(2,10,5)x_bax(-88,10)x_g(5,15,14)x_bax(-96,5)x_s(0,10,12)x_s(9,5,15)x_s(2,5,5)x_s(8,10,10)x_g(15,10,6)x_g(5,12,1)
x_bax(96,5)x_bax(104,10)x_s(0,10,0)x_s(8,10,8)x_s(2,5,2)x_g(2,0,4)x_s(9,5,2)x_g(2,8,7)x_usi(576,0)x_usi(704,2)x_usi(608,5)x_bax(-20,8)
x_s(0,8,10)x_usi(736,9)x_s(5,8,8)x_bax(-28,12)x_s(2,12,15)x_g(10,15,11)x_bax(44,10)x_s(9,12,12)x_g(8,12,13)x_bax(36,8)x_s(9,8,12)
x_s(5,10,15)x_s(0,10,10)x_s(2,8,8)x_g(15,12,3)x_bax(-92,12)x_s(9,12,15)x_s(2,12,12)x_g(10,8,14)x_bax(-84,8)x_s(0,8,10)x_g(10,12,1)
x_bax(100,10)x_s(5,8,8)x_s(9,10,9)x_s(2,10,2)x_g(8,15,6)x_bax(108,8)x_s(0,8,0)x_s(5,8,5)x_g(0,2,4)x_usi(800,0)x_g(5,9,7)x_usi(896,2)
x_bax(-16,8)x_bax(-8,5)x_s(2,8,12)x_usi(768,9)x_s(9,5,10)x_g(10,12,11)x_usi(928,10)x_bax(56,12)x_s(0,5,5)x_s(10,8,8)x_g(5,8,13)
x_s(9,12,5)x_s(0,12,8)x_bax(48,12)x_s(2,12,15)x_g(5,15,14)x_s(10,12,5)x_bax(-80,12)x_g(8,5,3)x_s(2,12,5)x_bax(-72,8)x_s(9,8,15)
x_g(15,5,1)x_s(10,12,5)x_s(0,8,8)x_bax(112,12)x_s(10,12,10)x_g(8,5,6)x_bax(120,5)x_s(0,5,0)x_s(9,5,5)x_s(2,12,2)x_g(5,2,4)x_g(0,10,7)
"leaq 896(%rdi),%r8\n"x_usi(0,10)x_usi(32,2)x_bax(-64,12)x_bax(-128,8)x_usi(128,0)x_usi(160,5)x_bax(0,9)x_bax(64,15)x_f(12,10,11)
x_f(12,2,13)x_bax(-56,12)x_f(8,10,1)x_f(8,2,6)x_bax(-120,8)x_f(9,10,14)x_f(9,2,3)x_bax(8,9)x_f(15,10,4)x_f(15,2,7)x_bax(72,15)
x_f(12,0,11)x_f(12,5,13)x_f(8,0,1)x_f(8,5,6)x_usi(64,8)x_usi(96,12)x_f(9,0,14)x_f(9,5,3)x_bax(-60,9)x_f(15,0,4)x_f(15,5,7)
x_bax(-124,15)x_f(9,8,11)x_f(9,12,13)x_bax(4,9)x_f(15,8,1)x_f(15,12,6)x_bax(68,15)x_f(9,8,14)x_f(9,12,3)x_bax(-52,9)x_f(15,8,4)
x_f(15,12,7)x_usi(192,15)x_f(9,15,11)x_wdx(11,576)x_usi(224,11)x_f(9,11,13)x_wdx(13,608)x_bax(-116,9)x_bax(12,13)x_f(9,15,1)x_f(9,11,6)
x_wdx(1,512)x_wdx(6,544)x_bax(76,1)x_ucx(-64,6)x_ucx(-96,9)x_f(13,15,14)x_f(13,11,3)x_wdx(14,640)x_wdx(3,672)x_bdx(768,3)x_a(6,3,13)
x_a(9,3,3)x_b8(-116,14)x_f(1,15,4)x_f(1,11,7)x_wdx(4,704)x_wdx(7,736)x_bdx(792,1)x_a(1,6,4)x_a(1,9,1)x_b8(76,7)x_f(14,15,13)
x_f(14,11,3)x_f(7,15,4)x_f(7,11,1)x_b8(12,7)x_b8(-52,14)x_s(14,7,7)x_f(14,15,6)x_f(14,11,9)
"vfmadd213ps %ymm6,%ymm7,%ymm15\nvfmadd213ps %ymm9,%ymm7,%ymm11\n"x_bdx(784,7)x_bdx(776,14)x_a(7,15,15)x_a(7,11,7)x_a(14,6,6)
x_a(14,9,9)x_b8(-124,11)x_b8(68,14)x_f(11,8,13)x_f(11,12,3)x_b8(4,11)x_f(14,8,4)x_f(14,12,1)x_b8(-60,14)x_f(11,8,15)x_f(11,12,7)
x_b8(-120,11)x_f(14,8,6)x_f(14,12,9)x_b8(72,8)x_b8(8,12)x_b8(-56,14)x_f(11,0,13)x_f(11,5,3)x_b8(-128,11)x_f(8,0,4)x_f(8,5,1)x_b8(64,8)
x_f(12,0,15)x_f(12,5,7)x_b8(0,12)x_f(14,0,6)x_f(14,5,9)x_b8(-64,0)x_f(11,10,13)x_f(11,2,3)x_f(8,10,4)x_f(8,2,1)x_f(12,10,15)x_f(12,2,7)
x_f(0,10,6)x_f(0,2,9)x_usi(640,8)x_usi(672,0)x_b8(-96,10)x_b8(-88,2)x_usi(544,5)x_s(8,10,11)x_usi(512,12)x_s(12,2,14)x_g(14,11,13)
x_s(0,10,10)x_b8(40,11)x_s(5,2,2)x_b8(32,14)x_g(2,10,3)x_s(5,11,2)x_s(12,11,10)x_s(0,14,11)x_s(8,14,14)x_g(2,11,7)x_g(10,14,15)
x_b8(104,2)x_b8(96,10)x_s(8,10,11)x_s(12,2,14)x_g(14,11,4)x_b8(-24,11)x_s(5,2,2)x_b8(-32,14)x_s(0,10,10)x_g(2,10,1)x_s(0,14,2)
x_b8(88,0)x_s(5,11,5)x_s(12,11,10)x_usi(768,11)x_s(8,14,8)x_usi(416,12)x_g(5,2,9)x_g(10,8,6)x_b8(-104,2)x_usi(384,5)x_b8(24,8)
x_usi(896,10)x_f(2,5,13)x_f(8,5,15)x_f(2,12,3)x_f(0,12,1)x_b8(-40,2)x_b8(-80,14)x_f(8,12,7)x_f(0,5,4)x_f(2,12,9)x_b8(-72,0)x_usi(928,8)
x_f(2,5,6)x_s(11,0,2)x_s(8,14,5)x_s(10,14,12)x_b8(56,14)x_g(12,2,13)x_usi(800,2)x_s(2,0,0)x_g(5,0,3)x_s(2,14,0)x_b8(48,5)x_s(8,5,12)
x_s(11,14,14)x_g(12,0,7)x_s(10,5,0)x_b8(120,5)x_g(0,14,15)x_b8(112,0)x_s(11,5,12)x_s(10,0,14)x_s(8,0,0)x_s(2,5,5)x_g(14,12,4)
x_b8(-16,12)x_b8(-8,14)x_g(0,5,1)x_s(11,14,0)x_s(8,12,5)x_s(10,12,8)x_s(2,14,2)x_g(8,0,6)x_usi(448,10)x_b8(-100,0)x_b8(80,8)
x_usi(480,11)x_f(0,10,13)x_b8(92,12)x_usi(704,14)x_g(5,2,9)x_b8(28,2)x_f(12,10,4)x_f(12,11,1)x_usi(288,5)x_b8(-36,12)x_f(0,11,3)
x_f(2,11,7)x_b8(-112,0)x_f(12,11,9)x_b8(-48,11)x_f(12,10,6)x_f(2,10,15)x_b8(16,2)x_usi(256,10)x_usi(576,12)x_f(0,10,13)x_f(2,5,7)
x_f(0,5,3)x_usi(736,0)x_f(8,10,4)x_f(2,10,15)x_f(8,5,1)x_f(11,10,6)x_b8(-92,2)x_s(14,2,8)x_f(11,5,9)x_usi(608,5)x_b8(-84,10)x_s(0,2,2)
x_s(12,10,11)x_g(8,11,13)x_b8(36,8)x_s(5,10,10)x_g(2,10,3)x_b8(44,2)x_s(0,8,10)x_s(14,8,8)x_s(5,2,11)x_g(10,11,7)x_b8(108,10)
x_s(12,10,11)x_s(5,10,10)x_s(12,2,2)x_g(8,2,15)x_b8(100,2)x_s(14,2,8)x_g(8,11,4)x_b8(-20,8)x_s(0,2,2)x_s(12,8,11)x_g(2,10,1)x_b8(-28,2)
x_s(5,8,8)x_s(14,2,5)x_s(0,2,0)x_g(5,11,6)x_usi(864,10)x_usi(960,2)x_g(0,8,9)x_b8(-76,8)x_s(2,8,0)x_b8(-68,5)x_usi(832,11)x_s(11,5,12)
x_s(10,5,5)x_usi(992,14)x_g(12,0,13)x_b8(60,0)x_s(14,8,8)x_g(5,8,3)x_s(11,0,5)x_s(10,0,8)x_b8(52,0)x_s(2,0,12)x_g(5,12,15)x_s(14,0,0)
x_b8(116,5)x_g(8,0,7)x_s(2,5,0)x_b8(124,8)x_s(14,5,5)x_s(10,8,12)x_s(11,8,8)x_g(8,0,4)x_b8(-12,0)x_b8(-4,8)x_g(12,5,1)x_s(10,8,5)
x_s(14,0,10)x_s(11,8,8)x_s(2,0,0)x_usi(352,2)x_b8(-108,11)x_usi(320,12)x_b8(20,14)x_g(8,0,6)x_g(5,10,9)x_f(11,2,3)x_f(11,12,13)
x_f(14,12,15)x_f(14,2,7)x_b8(84,0)x_b8(-44,5)x_f(0,12,4)x_f(5,12,6)x_f(5,2,9)x_f(0,2,1)x_wdx(3,800)x_wcx(9,-96)x_wcx(6,-128)x_wcx(4,0)
x_wcx(15,-64)x_wdx(13,768)x_wcx(1,32)x_wcx(7,-32)
"vstmxcsr -4(%rsp)\ntestl $0x6009,-4(%rsp)\njnz .Lpost16\nvzeroupper\nretq\n.Lpost16:\ntestb $96,-3(%rsp)\njnz .Lwide16\n"
"vzeroupper\njmp td16_post\n.Lwide16:\nmovl $16,%ecx\nmovl $16,%r8d\nmovl $16,%r9d\nvzeroupper\njmp td16_wide\n.size challenge_gemm,.-challenge_gemm\n"
".pushsection .rodata\n.p2align 5\n.Lqzero: .fill 8,4,0x40000000\n.Lqoffset: .fill 8,4,0x04000000\n.Lqmask: .fill 8,4,0xf8000000\n"
".Lqsign: .fill 8,4,0x80000000\n.popsection\n"
);
#endif
