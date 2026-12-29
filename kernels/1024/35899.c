/* Terry-Ding MIT. Preencode 256 A21 as c+d, u=(c+d)-a, v=h-(f-e). After inner_a and Karstadt-Schwartz. */
/* Terry-Ding MIT. Delayed lower-left conversion across 49 products.
 * At 256 store E21=C22-C21 directly as P5+d*(T2-g), combine in
 * this basis and invert only at final outputs. Basis-change idea after
 * Karstadt and Schwartz, JACM 2020. Signed T4 and fused U3 below. */
/* MIT. Terry-Ding. Check each depth phase twice. */
/* MIT. Terry-Ding on #35009. Observe both raw envelopes and complete C11/C22 together from P1. */
/* Terry-Ding MIT. Check normalized S1-S3 and T1-T3 growth.
 * Related 256 S2 row work by Terry-Ding. */
/* MIT. Terry-Ding on #33951. Fuse packed 512 reductions into the
 * final 128 rows. P5 updates two distinct partials using dead YMMs.
 * Related specialized epilogues in tcb_dna #34358. */
/* Terry-Ding, MIT. Derived from #33951. Buffered B, two-pass output, slot pitch 68368.
 * Raw operand lookahead stays within the source block. */
/* MIT. @Terry-Ding. Custom paired-row transform with a saved upper
 * projection and an independent numerical survey + balanced path.
 * Uses the packed GEMM engine of saatvik-viniak #29535 and two-pass
 * combination from Lexovian #29752 (MIT). Original credits follow. */
/* WERR Zen 3 Milan N=1024 v34d (2-row two-pass L1D-friendly cmb_u3_2p & cmb_a_2p + safe NT alignment + dual 4KB alignment on #28741 saatvik-viniak / #25181 SohaibAli9 / #23933 tcb_dna, MIT) by Lexovian. */
/* Derived from autoprize entry #25181 by SohaibAli9; changes by saatvik-viniak: semantics-preserving XMM-to-YMM zero-idiom width changes in non-hot preludes; hot loop unchanged. */
/* Derived from autoprize entry #25181 by SohaibAli9 (N=1024 on tugay #23870 / zmtrx #17645); changes by saatvik-viniak: the three 128-level product kernels rewritten as file-local functions with our own instruction order, combine written row by row with prefetch. */
/* Derived from autoprize entry #27773 by saatvik-viniak (after #25181 SohaibAli9, #23933 tcb_dna, #23870 tugay); changes by saatvik-viniak: two-pass 4-row cmb_u3 + separated dot block in opa_raw; sums_a_raw keeps the first-consumed A sums temporal; sums_b_raw keeps the first-consumed B sums temporal; first A sum group temporal. Scale check before the paired products (as in #29318 by kamenlevi). */
/* Derived from autoprize entry #25181 by SohaibAli9 (N=1024); changes by saatvik-viniak: scratch slot order permuted, found by fresh-process timings on Zen 3. */
/* Derived from autoprize entry #25181 by SohaibAli9 (N=1024 on tugay #23870 / zmtrx #17645); changes by saatvik-viniak: the three 128-level product kernels rewritten as file-local functions with our own instruction order, combine written row by row with prefetch. */
/* Zen 3 SGEMM, N = 1024.
 * Changes by SohaibAli9 (MIT):
 * - Packed Winograd recursion: the 1024 and 512 level operand sums are written straight into the leaf's packed format, the
 *   512 level runs packed to packed and partly in place, and products stay packed until the last combine at each level.
 * - Outer product order P7, P5, P1, P6, P4, P3, P2, which needs 39 operand slots of 256 x 256.
 * - Slot order chosen so that few A, C and correction lines share an L1 set and way-predictor tag with the live B panel.
 * - Leaf loops without next-panel hints and with one 64-bit broadcast for both row corrections.
 * The 256 level engine (packed256, packed_t23, first panels) follows tugay #23870 on zmtrx #17645, and the leaf loops follow
 * tcb_dna #23933. sa_s312 follows saatvik-viniak #16797. */
/* SPDX-License-Identifier: MIT
 * Derived from autoprize entries, all MIT-licensed:
 * tugay #23870/#12269/#5739/#5630; zmtrx #17645; Lexovian #16885/#14933/#6455;
 * tcb_dna #23933/#13254/#12357/#11847/#11220/#9129/#9058/#8983/#8691/#8540/#8467/#8401/#8290/#8230/#7829/#7360/#6991/#5892/
 *   #5821/#5762/#5635/#3515;
 * saatvik-viniak #16797/#11590/#11505/#9018/#7572/#7550/#5700/#3673;
 * apullin #14386/#13562/#11974/#9439/#8826/#8804/#7676/#7652/#5908/#5893/#5825/#5771/#5709/#5647/#5577;
 * CubeJerry #9088/#8507/#2311; zi7fa-agent #9081; antoine-olivier #6314; SohaibAli9 #22567. */
/* MIT License

Copyright (c) 2026 AutoPrize & Contributors (sgemm-claude, muatfan-Najm, CubeJerry, rpinho, zianyan)
Copyright (c) 2026 the authors of the upstream entries credited above (tugay, zmtrx, Lexovian, tcb_dna, saatvik-viniak,
apullin, CubeJerry, zi7fa-agent, antoine-olivier) and SohaibAli9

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
#include <stddef.h>
#include <stdint.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <sys/mman.h>
#endif

static __attribute__((noinline, section(".text.unlikely"))) void gemm_fallback(
    const float * restrict A, const float * restrict B, float * restrict C,
    int M, int N, int K) {
    if (M <= 0 || N <= 0) return;
    for (size_t i = 0; i < (size_t)M * (size_t)N; ++i) C[i] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 64)
        for (int i = 0; i < M; ++i) {
            float *c = C + (size_t)i * (size_t)N;
            for (int k = k0; k < K && k < k0 + 64; ++k) {
                float a = A[(size_t)i * (size_t)K + (size_t)k];
                const float *b = B + (size_t)k * (size_t)N;
                for (int j = 0; j < N; ++j) c[j] += a * b[j];
            }
        }
}

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)

#define H 128
#define PAD_STRIDE 32
#define CP(k) ((k)*4272)
#define DN CP(8)
#define RT CP(4)
_Static_assert(RT * sizeof(float) == 68352, "U3");
#define PBUF 68368
_Static_assert(PBUF % 16 == 0 && 2*DN <= PBUF, "PBUF");
#define SAQ (H * H + 176)
_Static_assert(SAQ % 16 == 0 && 3*SAQ + H*H + 32 <= PBUF, "SAQ");
#define PANEL 4240
_Static_assert(PANEL >= 4128 && PANEL % 16 == 0 && 16 * PANEL <= PBUF, "PANEL");
#define BUF __attribute__((aligned(64)))
#define AI static inline __attribute__((always_inline))
#define NH static __attribute__((noinline, hot, aligned(64)))
#define VL _mm256_load_ps
#define VLU _mm256_loadu_ps
#define VS _mm256_store_ps
#define VSU _mm256_storeu_ps
#define VST _mm256_stream_ps
#define VA _mm256_add_ps
#define VD _mm256_sub_ps
#define VM _mm256_mul_ps
#define PF0(p) _mm_prefetch((const char *)(p), _MM_HINT_T0)
#define PF1(p) _mm_prefetch((const char *)(p), _MM_HINT_T1)
typedef __m256 V;

/* ---- recursive packed layout: every S/T operand lives in leaf format from the moment it is formed ---- */
#define NB 39
static union {
    struct {
        float xi_[H + 8] BUF;
        float ne_[32] BUF;
        float ny_[H / 32][32] BUF;
        float as_[H * H + 64] BUF;
        float x1[7][H + 16] BUF;
        float x2[H+8] BUF, x4[H+8] BUF, x3[H+8] BUF, x7[H+8] BUF;
        float b[NB][PBUF] BUF;
    } s;
    char _hp[12582912];
} AR __attribute__((aligned(2097152)));
_Static_assert(sizeof AR.s <= sizeof AR._hp, "arena");
#define POOL   (AR.s)
#define xi     (AR.s.xi_)
#define ne_buf (AR.s.ne_)
#define ny     (AR.s.ny_)
#define A_str2 (AR.s.as_)

#define CLOB16 "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
#define ZXY(r) "vxorps %%xmm" #r ",%%xmm" #r ",%%xmm" #r "\n\t"
#define ZYY(r) "vxorps %%ymm" #r ",%%ymm" #r ",%%ymm" #r "\n\t"
#define LDY(m,r) "vmovaps " m ",%%ymm" #r "\n\t"
#define STY(r,m) "vmovaps %%ymm" #r "," m "\n\t"
#define BC(m,r) "vbroadcastss " m ",%%ymm" #r "\n\t"
#define FMA(a,b,c) "vfmadd231ps %%ymm" #a ",%%ymm" #b ",%%ymm" #c "\n\t"
#define FNMA(a,b,c) "vfnmadd231ps %%ymm" #a ",%%ymm" #b ",%%ymm" #c "\n\t"
#define ADDY(a,b,c) "vaddps %%ymm" #a ",%%ymm" #b ",%%ymm" #c "\n\t"
#define SUBY(a,b,c) "vsubps %%ymm" #a ",%%ymm" #b ",%%ymm" #c "\n\t"
#define FMA4(r0,r1,r2,r3) FMA(14,12,r0) FMA(14,13,r1) FMA(15,12,r2) FMA(15,13,r3)
#define SHUF_OP(r0,r1,t0,t1,op,d) "vshufps $0x88,%%ymm" #r1 ",%%ymm" #r0 ",%%ymm" #t0 "\n\tvshufps $0xdd,%%ymm" #r1 ",%%ymm" #r0 ",%%ymm" #t1 "\n\t" op " %%ymm" #t1 ",%%ymm" #t0 ",%%ymm" #d "\n\t"
#define HRED(r0,r1,t0,t1,t2,t3,p0,p1) "vextractf128 $1,%%ymm" #r0 ",%%xmm" #t0 "\n\tvaddps %%xmm" #t0 ",%%xmm" #r0 ",%%xmm" #t0 "\n\tvextractf128 $1,%%ymm" #r1 ",%%xmm" #t1 "\n\tvaddps %%xmm" #t1 ",%%xmm" #r1 ",%%xmm" #t1 "\n\tvshufps $0x88,%%xmm" #t1 ",%%xmm" #t0 ",%%xmm" #t2 "\n\tvshufps $0xdd,%%xmm" #t1 ",%%xmm" #t0 ",%%xmm" #t3 "\n\tvaddps %%xmm" #t3 ",%%xmm" #t2 ",%%xmm" #t2 "\n\tvmovlps %%xmm" #t2 ",(%[" #p0 "])\n\tvmovhps %%xmm" #t2 ",(%[" #p1 "])\n\t"

#define PK_ACC(R,O) "vaddps " #O "(%[out]),%%ymm" #R ",%%ymm" #R "\n\t"
#define T5_ROWS(A,Y0,Y1) BC(#A "(%[ap])",12) BC("32+" #A "(%[ap])",13) LDY(Y0,14) LDY(Y1,15) FMA(14,12,0) FMA(15,12,1) FMA(14,13,2) FMA(15,13,3)
#define T5_STD(A,O) T5_ROWS(A,#O "(%[xs])","32+" #O "(%[xs])") LDY(#O "(%[ys])",8) LDY("32+" #O "(%[ys])",9) SUBY(14,8,10) SUBY(15,9,11) STY(10,#O "(%[ys])") STY(11,"32+" #O "(%[ys])")
NH void first_panel_dual(float *out, float *panel, float *py, float *bias, const float *a) {
    _Pragma("GCC unroll 1")
    for (int h = 0; h < 32; h += 16) {
        const float *ap = a, *xp = panel + 32 + 4 * h, *xs = panel + h;
        float *yp = py + 32 + 4 * h, *ys = py + h;
        uint64_t gc = 8;
        __asm__ __volatile__(
            ZXY(1) ZXY(0) ZXY(2) ZXY(3) ZXY(5) ZXY(4) ZXY(7) ZXY(6)
            ".p2align 6\n\t.nops 32\n\t1:\n\t"
            T5_ROWS(64,"0(%[xp])","64(%[xp])")
            LDY("0(%[yp])",8) LDY("64(%[yp])",9) SUBY(14,8,10) SUBY(15,9,11)
            STY(10,"0(%[yp])") STY(11,"64(%[yp])")
            "vmovaps %%ymm14,%%ymm8\n\tvmovaps %%ymm15,%%ymm9\n\t"
            T5_ROWS(68,"32(%[xp])","96(%[xp])")
            LDY("32(%[yp])",12) LDY("96(%[yp])",13)
            FNMA(8,14,4) FNMA(9,15,5) SUBY(14,12,12) SUBY(15,13,13)
            FNMA(10,12,6) FNMA(11,13,7) STY(12,"32(%[yp])") STY(13,"96(%[yp])")
            T5_STD(0,0) T5_STD(4,256)
            "addq $512,%[xp]\n\taddq $512,%[yp]\n\taddq $512,%[xs]\n\taddq $512,%[ys]\n\t"
            "addq $8,%[ap]\n\ttestb $32,%b[ap]\n\tjz 1b\n\taddq $96,%[ap]\n\tdecl %k[gc]\n\tjnz 1b\n\t"
            PK_ACC(0,0) PK_ACC(1,32) PK_ACC(2,128) PK_ACC(3,160)
            STY(4,"0(%[xs])") STY(5,"32(%[xs])") STY(6,"0(%[bias])") STY(7,"32(%[bias])")
            STY(0,"0(%[out])") STY(1,"32(%[out])") STY(2,"128(%[out])") STY(3,"160(%[out])")
            : [xp]"+&r"(xp),[xs]"+&r"(xs),[yp]"+&r"(yp),[ys]"+&r"(ys),[ap]"+&r"(ap),[gc]"+&r"(gc)
            : [out]"r"(out+h),[bias]"r"(bias+h)
            : CLOB16);
    }
}
#undef T5_ROWS
#undef T5_STD

#define FP_BLK(A0,A1,D0,D1,D2,D3) BC(#A0 "(%[ap])",12) BC(#A1 "(%[ap])",13) LDY(#D0 "(%[d])",14) LDY(#D1 "(%[d])",15) FMA4(0,4,1,5) LDY(#D2 "(%[d])",14) LDY(#D3 "(%[d])",15) FMA4(2,6,3,7)
#define FP_P2(D0,D1,N0,N1,R0,R1,R2,R3,B0,B1) LDY(#D0 "(%[d])",14) LDY(#D1 "(%[d])",15) "vfnmadd231ps " #N0 "(%[d]),%%ymm14,%%ymm" #B0 "\n\t" FMA(14,12,R0) FMA(14,13,R1) "vfnmadd231ps " #N1 "(%[d]),%%ymm15,%%ymm" #B1 "\n\t" FMA(15,12,R2) FMA(15,13,R3)
NH void first_panel(float *out, const float *ap, float *dst, float *bias) {
    float *d = dst + 32;
    unsigned long gc = 8;
    __asm__ __volatile__(
        ZXY(0) ZXY(1) ZXY(2) ZXY(3) ZXY(4) ZXY(5) ZXY(6) ZXY(7) ZXY(8) ZXY(9) ZXY(10) ZXY(11)
        ".p2align 6\n\t.nops 32\n\t1:\n\t"
        FP_BLK(64,96,0,64,256,320)
        FP_BLK(0,32,-128,-96,-64,-32)
        BC("68(%[ap])",12) BC("100(%[ap])",13)
        FP_P2(32,96,0,64,0,4,1,5,8,9)
        FP_P2(288,352,256,320,2,6,3,7,10,11)
        FP_BLK(4,36,128,160,192,224)
        "addq $512,%[d]\n\taddq $8,%[ap]\n\ttestb $32,%b[ap]\n\tjz 1b\n\taddq $96,%[ap]\n\tdecl %k[gc]\n\tjnz 1b\n\t"
        STY(8,"0(%[bias])") STY(9,"32(%[bias])") STY(10,"64(%[bias])") STY(11,"96(%[bias])")
        STY(0,"0(%[out])") STY(1,"32(%[out])") STY(2,"64(%[out])") STY(3,"96(%[out])")
        STY(4,"128(%[out])") STY(5,"160(%[out])") STY(6,"192(%[out])") STY(7,"224(%[out])")
        : [ap]"+&r"(ap),[d]"+&r"(d),[gc]"+&r"(gc)
        : [out]"r"(out),[bias]"r"(bias)
        : CLOB16);
}
#undef FP_BLK
#undef FP_P2



#define NEXT_XI BC("8(%[x])",14) BC("12(%[x])",15)


/* tcb_dna: the same tile, also fetching every other line of q into L2; the adjacent-line prefetcher may bring the rest */
#define PFQ "prefetcht1 0(%[q])\n\tprefetcht1 128(%[q])\n\tprefetcht1 256(%[q])\n\tprefetcht1 384(%[q])\n\taddq $512,%[q]\n\t"


#define E5_ST1(R, O) STY(R, #O "(%[c])")
#define E5_STD(R, O) STY(R, #O "(%[d])")
#define E5_ADDC(R, O) "vaddps " #O "(%[c]),%%ymm" #R ",%%ymm" #R "\n\t"
#define E5_ADDD(R, O) "vaddps " #O "(%[d]),%%ymm" #R ",%%ymm" #R "\n\t"
#define EPI5_ALL(E) E(0,0) E(1,32) E(4,128) E(5,160) E(2,64) E(3,96) E(6,192) E(7,224)
#define EPI5_ADD1 EPI5_ALL(E5_ADDC) EPI5_ALL(E5_ST1)
#define U3_PAIR(R,O,S,P,HOIST) \
    LDY(#O "+68352(%[d])",12) LDY(#P "+68352(%[d])",13) ADDY(12,R,14) ADDY(13,S,15) E5_ADDD(R,O) E5_ADDD(S,P) \
    STY(14,#O "+68352(%[c])") STY(15,#P "+68352(%[c])") HOIST E5_STD(R,O) E5_STD(S,P) \
    ADDY(12,R,R) ADDY(13,S,S) STY(R,#O "+68352(%[d])") STY(S,#P "+68352(%[d])")
#define EPI_U3 EPI5_ALL(E5_ADDC) U3_PAIR(0,0,1,32,"") U3_PAIR(4,128,5,160,"") U3_PAIR(2,64,3,96,"") \
    U3_PAIR(6,192,7,224,BC("0(%[x])",14) BC("4(%[x])",15))
/* tcb_dna: the four 2x32 tiles with a searched instruction order; arithmetic and its order per value are unchanged */
#define COMMA_ ,
#define W3 "%{vex3%} "
#define W4 "%{disp32%} "
/* tcb_dna: tile loops with fixed registers: b rax, a rdx, x rdi, c rsi, ne rcx, next panel r8 (step r11), second output or second fetch rbx,
 * tiles r9, turns r10; accumulators 8..15. The last of the 32 groups is merged with the change to the next tile. */
#define L(B,o,r) "vmovaps " #B "+" #o "(%%rax),%%ymm" #r "\n\t"
#define B(O,o,r) "vbroadcastss " #O "+" #o "(%%rdx),%%ymm" #r "\n\t"
#define M(a,b,c) "vfmadd231ps %%ymm" #a ",%%ymm" #b ",%%ymm" #c "\n\t"
#define A(a,b,c) "vaddps %%ymm" #a ",%%ymm" #b ",%%ymm" #c "\n\t"
#define D(a,b,c) "vsubps %%ymm" #a ",%%ymm" #b ",%%ymm" #c "\n\t"
#define P(o,p,r) "vaddps " #o "(" #p "),%%ymm" #r ",%%ymm" #r "\n\t"
#define S(o,p,r) "vmovaps %%ymm" #r "," #o "(" #p ")\n\t"
#define R(o,p,r) "vmovaps " #o "(" #p "),%%ymm" #r "\n\t"
#define Q(o,r) "vbroadcastss " #o "(%%rdi),%%ymm" #r "\n\t"
#define F(h,...) F1(h,__VA_ARGS__)
#define F1(h,...) "prefetch" #h " " #__VA_ARGS__ "\n\t"
#define IN8(x,a,b,c,d) D(x,2,a) D(x,3,b) D(x,4,c) D(x,5,d)
#define IN_ Q(0,0) Q(4,1) R(0,%%rcx,2) R(32,%%rcx,3) R(64,%%rcx,4) R(96,%%rcx,5) F(H,(%%r8,%%r11)) F(H,(%%r8)) "leaq (%%r8,%%r11,2),%%r8\n\t" IN8(0,8,9,10,11) IN8(1,12,13,14,15)
#define INC_ F(t0,(%%rsi)) F(t0,64(%%rsi)) F(t0,128(%%rsi)) F(t0,192(%%rsi))
#define T4_(PAD,G,G0,Z) "movl $8,%%r10d\n\tjmp 1f\n\t.p2align 8\n\t.nops 128+" #PAD "\n\t1:\n\t" G0(-512,0) "2:\n\t" G(-512,0,0,8) G(0,8,512,16) G(512,16,1024,24) \
    "decl %%r10d\n\tjz 3f\n\t" G(1024,24,1536,128) "addq $128,%%rdx\n\taddq $2048,%%rax\n\tjmp 2b\n\t.p2align 4,0x90\n\t3:\n\t" Z(1024,24) "addq $-14336,%%rax\n\taddq $128,%%rdx\n\t" EN_(8)
#define EN_(n) "addq $8,%%rdi\n\taddq $256,%%rsi\n\t" QS_ "leaq (%%r8,%%r11,2),%%r8\n\tmovl $" #n ",%%r10d\n\tdecl %%r9d\n\tjnz 1b\n\t"
#define EXTRA_IN
#define EXTRA_REG
#define EXTRA_OUT
#define ET(o,p,r,t) S(o,p,r)
#define TF_(NAME,INI,LOOP,QA,QV) static __attribute__((noinline, hot, aligned(256))) void NAME(const float *b, const float *ne, float *c, QA const float *next, int ldb, const float *a, const float *x, unsigned long ic EXTRA_IN) { \
    EXTRA_REG register const float *pf __asm__("r8") = next ? next : b; register unsigned long st __asm__("r11") = next ? (unsigned long)ldb * 4 : 0, n __asm__("r9") = ic, gc __asm__("r10"); const float *q = QV; b += 160; \
    __asm__ __volatile__(INI LOOP : "+a"(b), "+d"(a), "+D"(x), "+S"(c), "+b"(q), "+r"(pf), "+r"(n), "=&r"(gc) EXTRA_OUT : "c"(ne), "r"(st) : CLOB16); }
#define G0(X,Y,U,V) L(X,0,4) L(X,32,5) A(5,1,6) A(4,0,7) A(4,3,4) A(5,2,5) M(6,7,12) L(X,64,6) L(X,96,7) M(5,4,8) A(7,2,4) A(6,3,5) M(4,5,9) A(7,1,4) B(Y,0,5) B(Y,32,7) A(6,0,6) M(4,6,13) \
L(X,-64,4) M(4,5,10) M(4,7,14) L(X,-32,4) M(4,5,11) M(4,7,15) L(X,-128,4) M(4,5,8) M(4,7,12) L(X,-96,4) M(4,5,9) M(4,7,13) L(X,256,4) A(4,0,5) A(4,3,4) L(X,288,6) \
A(6,1,7) A(6,2,6) M(7,5,14) L(X,320,5) L(X,352,7) A(7,2,2) A(7,1,1) M(6,4,10) B(Y,4,4) A(5,0,6) A(5,3,3) B(V,100,0) M(2,3,11) M(1,6,15) L(X,128,1) B(Y,36,3) L(X,192,2) \
L(X,224,5) L(X,160,6) M(1,3,12) M(1,4,8) M(6,4,9) M(6,3,13) B(V,96,1) M(2,4,10) M(2,3,14) B(V,64,2) M(5,4,11) M(5,3,15) B(V,68,3) 
#define H0(X,Y) B(Y,100,0) B(Y,96,1) B(Y,64,2) B(Y,68,3) 
/* Terry-Ding. L2 lookahead to byte 16256 on the two 63-tile store loops. */
#define Z0(X,Y) L(X,0,4) W3 L(X,32,5) W3 A(5,2,6) A(5,1,7) F(t0,256(%%rsi)) A(4,0,5) M(7,5,12) L(X,96,5) W3 L(X,64,7) A(4,3,4) M(6,4,8) W3 A(5,2,4) A(7,3,6) W3 A(5,1,5) M(4,6,9) B(Y,0,4) \
W3 A(7,0,6) M(5,6,13) B(Y,32,7) W3 L(X,-64,5) L(X,-32,6) M(5,4,10) M(5,7,14) L(X,-128,5) M(6,7,15) M(5,7,12) M(6,4,11) L(X,-96,6) M(6,4,9) M(5,4,8) L(X,256,4) A(4,0,5) \
M(6,7,13) W3 A(4,3,6) L(X,288,7) W3 A(7,2,4) M(4,6,10) W3 A(7,1,4) L(X,320,6) L(X,352,7) M(4,5,14) W3 A(6,3,4) A(7,2,5) W4 B(Y,36,3) F(t0,320(%%rsi)) W3 A(6,0,2) \
W3 A(7,1,0) L(X,192,6) M(5,4,11) L(X,128,1) W4 B(Y,4,7) M(1,3,12) L(X,160,4) M(6,7,10) W3 L(X,224,5) M(4,3,13) S(64,%%rsi,10) M(6,3,14) M(5,3,15) M(1,7,8) Q(12,6) \
W4 Q(8,3) M(5,7,11) M(4,7,9) R(64,%%rcx,1) W3 R(0,%%rcx,5) W3 S(160,%%rsi,13) S(192,%%rsi,14) S(32,%%rsi,9) S(128,%%rsi,12) S(0,%%rsi,8) F(t0,384(%%rsi)) W3 R(96,%%rcx,4) \
D(6,1,14) D(6,5,12) W3 S(96,%%rsi,11) M(0,2,15) D(3,4,11) W3 D(3,1,10) W3 S(224,%%rsi,15) W3 D(6,4,15) D(3,5,8) F(t0,448(%%rsi)) \
F(t1,(%%r8)) W3 R(32,%%rcx,7) D(3,7,9) F(t1,(%%r8,%%r11)) W3 D(6,7,13) 
#undef H
#define H t0
#define QS_ ""
TF_(p128_store,IN_ INC_,T4_(1,G0,H0,Z0),,0)
#undef H
#undef QS_
#define G1(X,Y,U,V) L(X,0,4) L(X,32,5) A(4,2,6) A(5,3,7) M(7,6,8) A(4,1,4) A(5,0,5) L(X,64,6) L(X,96,7) M(5,4,12) A(7,3,4) A(6,2,5) M(4,5,9) B(Y,0,4) B(Y,32,5) A(7,0,7) A(6,1,6) M(7,6,13) \
L(X,-64,6) M(6,4,10) M(6,5,14) L(X,-32,6) M(6,4,11) M(6,5,15) L(X,-128,6) L(X,-96,7) M(6,5,12) M(6,4,8) M(7,4,9) M(7,5,13) L(X,256,4) L(X,288,5) A(4,2,6) A(5,0,7) \
A(5,3,5) A(4,1,4) M(7,4,14) L(X,320,4) L(X,352,7) M(5,6,10) W3 A(7,0,0) A(4,1,1) B(Y,36,5) L(X,128,6) A(4,2,2) A(7,3,3) M(0,1,15) M(3,2,11) L(X,160,1) B(Y,4,3) B(V,96,0) \
L(X,224,4) L(X,192,2) M(6,5,12) M(6,3,8) M(1,3,9) M(1,5,13) B(V,100,1) M(2,3,10) M(2,5,14) B(V,68,2) M(4,5,15) M(4,3,11) B(V,64,3) 
#define H1(X,Y) B(Y,96,0) B(Y,100,1) B(Y,68,2) B(Y,64,3) 
#define Z1(X,Y) W3 L(X,0,4) A(4,1,5) L(X,32,6) W3 A(4,2,7) A(6,3,4) M(4,7,8) L(X,96,4) A(6,0,7) L(X,64,6) M(7,5,12) W3 A(4,3,5) A(6,2,7) M(5,7,9) A(6,1,5) B(Y,32,7) B(Y,0,6) A(4,0,4) \
M(4,5,13) L(X,-32,4) L(X,-64,5) M(5,7,14) M(5,6,10) L(X,-128,5) M(4,6,11) M(4,7,15) L(X,-96,4) M(4,7,13) M(4,6,9) M(5,6,8) M(5,7,12) L(X,288,4) L(X,256,6) A(6,1,5) \
A(4,3,7) A(6,2,6) A(4,0,4) M(7,6,10) L(X,352,6) M(4,5,14) W3 L(X,320,7) A(7,2,4) A(6,3,5) W3 A(6,0,2) L(X,128,3) B(Y,36,0) A(7,1,6) W3 L(X,160,1) M(3,0,12) B(Y,4,7) \
M(3,7,8) M(1,7,9) M(2,6,15) L(X,192,3) M(5,4,11) M(3,7,10) M(1,0,13) L(X,224,2) S(128,%%rsi,12) M(2,7,11) M(2,0,15) S(96,%%rsi,11) F(t1,384(%%rbx)) M(3,0,14) \
S(192,%%rsi,14) S(0,%%rsi,8) F(t1,128(%%rbx)) W3 S(32,%%rsi,9) W4 Q(12,6) W4 Q(8,4) F(t1,0(%%rbx)) W3 R(64,%%rcx,5) F(t0,448(%%rsi)) F(t0,384(%%rsi)) W3 S(64,%%rsi,10) \
W3 S(160,%%rsi,13) S(224,%%rsi,15) R(32,%%rcx,1) W3 R(0,%%rcx,7) F(t1,256(%%rbx)) F(t0,320(%%rsi)) D(6,7,12) D(4,7,8) F(t0,256(%%rsi)) R(96,%%rcx,2) F(H,(%%r8,%%r11)) \
D(4,2,11) D(4,1,9) W3 D(6,5,14) D(6,1,13) F(H,(%%r8)) D(6,2,15) D(4,5,10) 
#undef H
#define H t0
#define QS_ "addq $512,%%rbx\n\t"
TF_(p128_store_q,IN_ INC_,T4_(17,G1,H1,Z1),const float *qq COMMA_,qq)
#undef H
#undef QS_
#define G2(X,Y,U,V) L(X,0,4) L(X,32,5) A(4,2,6) A(5,3,7) M(7,6,8) A(4,1,4) A(5,0,5) L(X,64,6) L(X,96,7) M(5,4,12) A(7,3,4) A(6,2,5) M(4,5,9) B(Y,0,4) B(Y,32,5) A(7,0,7) A(6,1,6) M(7,6,13) \
L(X,-64,6) M(6,4,10) M(6,5,14) L(X,-32,6) M(6,4,11) M(6,5,15) L(X,-128,6) L(X,-96,7) M(6,5,12) M(6,4,8) M(7,4,9) M(7,5,13) L(X,256,4) L(X,288,5) A(5,0,6) A(5,3,5) \
A(4,1,7) A(4,2,4) M(6,7,14) L(X,320,6) L(X,352,7) M(5,4,10) A(7,0,0) A(6,1,1) B(Y,36,4) L(X,128,5) A(6,2,2) A(7,3,3) M(0,1,15) M(3,2,11) L(X,160,1) B(Y,4,3) B(V,96,0) \
L(X,224,6) L(X,192,7) M(5,4,12) M(5,3,8) M(1,4,13) M(1,3,9) B(V,100,1) B(V,68,2) M(7,4,14) M(7,3,10) M(6,4,15) M(6,3,11) B(V,64,3) 
#define H2(X,Y) B(Y,96,0) B(Y,100,1) B(Y,68,2) B(Y,64,3) 
#define Z2(X,Y) L(X,0,4) A(4,2,5) L(X,32,6) A(6,3,7) M(7,5,8) L(X,96,5) L(X,64,7) A(4,1,4) A(6,0,6) M(6,4,12) A(7,2,4) A(5,3,6) A(7,1,7) M(6,4,9) B(Y,0,4) B(Y,32,6) A(5,0,5) M(5,7,13) \
L(X,-32,5) L(X,-64,7) M(5,6,15) M(5,4,11) M(7,6,14) L(X,-128,5) M(7,4,10) L(X,-96,7) M(5,6,12) M(7,4,9) M(7,6,13) L(X,256,6) L(X,288,7) M(5,4,8) A(7,0,4) A(6,1,5) \
M(4,5,14) A(7,3,4) L(X,320,5) L(X,352,7) A(6,2,6) A(5,1,1) A(7,3,3) M(4,6,10) A(5,2,4) A(7,0,6) B(Y,4,2) L(X,224,5) L(X,128,0) L(X,160,7) M(0,2,8) M(3,4,11) M(5,2,11) \
M(7,2,9) B(Y,36,3) M(7,3,13) L(X,192,4) M(6,1,15) P(160,%%rsi,13) M(4,2,10) M(4,3,14) F(H,(%%r8)) M(0,3,12) P(64,%%rsi,10) P(0,%%rsi,8) ET(160,%%rsi,13,0) P(96,%%rsi,11) \
P(224,%%rsi,15) P(32,%%rsi,9) P(128,%%rsi,12) P(192,%%rsi,14) ET(192,%%rsi,14,0) ET(32,%%rsi,9,0) ET(128,%%rsi,12,0) F(t0,384(%%rsi)) Q(8,7) R(32,%%rcx,1) Q(12,6) R(0,%%rcx,2) \
ET(0,%%rsi,8,0) M(5,3,15) F(t0,320(%%rsi)) ET(96,%%rsi,11,0) ET(64,%%rsi,10,0) ET(224,%%rsi,15,0) F(t0,256(%%rsi)) D(7,1,9) D(7,2,8) D(6,2,12) D(6,1,13) R(96,%%rcx,4) R(64,%%rcx,0) \
D(7,0,10) D(7,4,11) F(t0,448(%%rsi)) D(6,4,15) D(6,0,14) F(H,(%%r8,%%r11)) 
#undef H
#define H t1
#define QS_ ""
TF_(p128_add,IN_ INC_,T4_(1,G2,H2,Z2),,0)
#undef H
#undef QS_
#define G3(X,Y,U,V) L(X,0,4) L(X,32,5) A(5,1,6) A(4,3,7) M(6,7,8) A(5,0,5) L(X,64,6) L(X,96,7) A(4,2,4) M(5,4,12) A(7,1,4) A(6,3,5) M(4,5,9) B(Y,0,4) B(Y,32,5) A(7,0,7) A(6,2,6) M(7,6,13) \
L(X,-64,6) M(6,4,10) M(6,5,14) L(X,-32,6) M(6,5,15) M(6,4,11) L(X,-128,6) L(X,-96,7) M(6,5,12) M(6,4,8) M(7,5,13) M(7,4,9) L(X,288,4) L(X,256,5) A(5,3,6) A(4,1,7) \
A(4,0,4) A(5,2,5) M(7,6,10) L(X,352,6) L(X,320,7) A(6,1,1) A(6,0,6) M(4,5,14) B(V,96,0) B(Y,4,4) A(7,3,3) A(7,2,2) M(1,3,11) M(6,2,15) L(X,160,2) L(X,128,3) B(Y,36,5) \
B(V,64,1) L(X,192,6) M(3,4,8) M(3,5,12) M(2,4,9) M(2,5,13) B(V,100,2) M(6,5,14) M(6,4,10) L(X,224,3) M(3,4,11) M(3,5,15) B(V,68,3) 
#define H3(X,Y) B(Y,96,0) B(Y,64,1) B(Y,100,2) B(Y,68,3) 
#define Z3(X,Y) L(X,0,4) L(X,32,5) A(5,1,6) A(4,3,7) M(6,7,8) A(5,0,6) L(X,64,7) L(X,96,5) A(4,2,4) M(6,4,12) A(5,1,4) A(7,3,6) M(4,6,9) A(7,2,4) A(5,0,6) B(Y,0,7) M(6,4,13) L(X,-64,5) \
M(5,7,10) L(X,-32,4) B(Y,32,6) M(5,6,14) M(4,6,15) M(4,7,11) L(X,-96,5) L(X,-128,4) M(5,6,13) M(4,7,8) M(5,7,9) L(X,256,5) M(4,6,12) W3 A(5,2,7) L(X,288,4) A(4,0,6) \
A(5,3,5) A(4,1,4) M(6,7,14) L(X,352,6) L(X,320,7) A(6,0,0) A(7,2,2) M(4,5,10) B(Y,4,4) B(Y,36,5) A(6,1,1) A(7,3,6) L(X,160,3) M(3,4,9) M(1,6,11) L(X,128,7) M(7,5,12) \
M(7,4,8) M(0,2,15) L(X,192,1) L(X,224,6) M(6,4,11) M(1,5,14) M(1,4,10) R(68352,%%rbx,7) M(6,5,15) P(32,%%rsi,9) P(0,%%rsi,8) M(3,5,13) \
P(0,%%rbx,8) A(7,8,2) ET(68352,%%rbx,2,0) R(68384,%%rbx,1) R(68480,%%rbx,6) P(32,%%rbx,9) S(68384,%%rsi,9) W3 A(1,9,0) ET(68384,%%rbx,0,1) W4 Q(8,3) \
P(128,%%rsi,12) P(128,%%rbx,12) A(6,12,7) ET(68480,%%rbx,7,0) P(160,%%rsi,13) R(68512,%%rbx,2) S(68480,%%rsi,12) P(160,%%rbx,13) A(2,13,1) \
W3 S(68512,%%rsi,13) ET(68512,%%rbx,1,0) P(64,%%rsi,10) R(68416,%%rbx,0) R(68448,%%rbx,6) P(64,%%rbx,10) A(0,10,7) P(96,%%rsi,11) \
ET(68416,%%rbx,7,0) W3 R(68544,%%rbx,2) P(96,%%rbx,11) A(6,11,4) S(68448,%%rsi,11) ET(68448,%%rbx,4,0) P(192,%%rsi,14) S(68416,%%rsi,10) P(224,%%rsi,15) \
R(68576,%%rbx,0) Q(12,7) S(68352,%%rsi,8) P(192,%%rbx,14) S(68544,%%rsi,14) A(2,14,6) ET(68544,%%rbx,6,1) R(0,%%rcx,4) \
W3 R(32,%%rcx,5) D(3,5,9) D(7,5,13) P(224,%%rbx,15) R(64,%%rcx,2) S(68576,%%rsi,15) A(0,15,6) ET(68576,%%rbx,6,0) D(7,2,14) R(96,%%rcx,1) F(H,(%%r8,%%r11)) D(3,4,8) D(7,1,15) \
F(H,(%%r8)) W3 D(7,4,12) W3 D(3,2,10) D(3,1,11) 
#undef H
#define H t1
#define QS_ "addq $256,%%rbx\n\t"
TF_(p128_u3_,IN_,T4_(0,G3,H3,Z3),float *d COMMA_,d)
#undef H
#undef QS_
#undef EXTRA_IN
#undef EXTRA_REG
#undef EXTRA_OUT
#define EXTRA_IN ,const float *w,float *z
#define EXTRA_REG register const float *ew __asm__("r12")=w; register float *ez __asm__("r13")=z;
#define EXTRA_OUT ,"+r"(ew),"+r"(ez)
#undef ET
#define ET(o,p,r,t) P(o,%%r12,r) S(o,p,r)
#define H t1
#define QS_ "addq $256,%%r12\n\taddq $256,%%r13\n\t"
TF_(ea1,IN_ INC_,T4_(1,G2,H2,Z2),,0)
#undef QS_
#define QS_ "addq $256,%%r12\n\taddq $256,%%r13\n\t" "addq $256,%%rbx\n\t"
TF_(eu1,IN_,T4_(0,G3,H3,Z3),float *d COMMA_,d)
#undef QS_
#undef ET
#define ET(o,p,r,t) A(r,r,r) P(o,%%r12,r) S(o,p,r)
#define QS_ "addq $256,%%r12\n\taddq $256,%%r13\n\t"
TF_(ea2,IN_ INC_,T4_(1,G2,H2,Z2),,0)
#undef QS_
#define QS_ "addq $256,%%r12\n\taddq $256,%%r13\n\t" "addq $256,%%rbx\n\t"
TF_(eu2,IN_,T4_(0,G3,H3,Z3),float *d COMMA_,d)
#undef QS_
#undef ET
#define ET(o,p,r,t) "vaddps " #o "(%%r13),%%ymm" #r ",%%ymm" #t "\n\t" P(o,%%r12,r) S(o,%%r13,t) S(o,p,r)
#define QS_ "addq $256,%%r12\n\taddq $256,%%r13\n\t"
TF_(ea3,IN_ INC_,T4_(1,G2,H2,Z2),,0)
#undef QS_
#define QS_ "addq $256,%%r12\n\taddq $256,%%r13\n\t" "addq $256,%%rbx\n\t"
TF_(eu3,IN_,T4_(0,G3,H3,Z3),float *d COMMA_,d)
#undef QS_
#undef H
#undef EXTRA_IN
#undef EXTRA_REG
#undef EXTRA_OUT
#undef ET
#undef W3
#undef W4
#undef L
#undef B
#undef M
#undef A
#undef D
#undef P
#undef S
#undef R
#undef Q
#undef F
#undef F1
#undef IN8
#undef IN_
#undef INC_
#undef T4_
#undef EN_
#undef TF_
#undef COMMA_
#undef G0
#undef G1
#undef G2
#undef G3
#undef H0
#undef H1
#undef H2
#undef H3
#undef Z0
#undef Z1
#undef Z2
#undef Z3
#define p128_u3(b,ne,c,d,nx,l) p128_u3_(b,ne,c,d,nx,l,A_str2,xi,64)
#define H 128
#undef INIT8_512
#undef GR_WP

static inline void sa_finish(float *dst, V a, V b) {
    V t = VA(a, b);
    __m128 l = _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t, 1));
    _mm_storel_pi((__m64 *)dst, _mm_add_ps(_mm_shuffle_ps(l, l, 0x88), _mm_shuffle_ps(l, l, 0xdd)));
}
static inline void sa_twins(float *dst, float *other, V p, V q) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(p), _mm256_extractf128_ps(p, 1));
    __m128 b = _mm_add_ps(_mm256_castps256_ps128(q), _mm256_extractf128_ps(q, 1));
    __m128 sums = _mm_add_ps(_mm_shuffle_ps(a, b, 0x88), _mm_shuffle_ps(a, b, 0xdd));
    _mm_storel_pi((__m64 *)dst, sums);
    _mm_storeh_pi((__m64 *)other, sums);
}
static inline V sa_dot(V a, V b, V c) {
    return _mm256_fmadd_ps(_mm256_shuffle_ps(a, b, 0x88), _mm256_shuffle_ps(a, b, 0xdd), c);
}

#define SAS_BLK(O) \
 LDY(#O "+64(%[c])",4) LDY(#O "+96(%[c])",5) LDY(#O "+64(%[b])",8) LDY(#O "+96(%[b])",9) \
 LDY(#O "+64(%[a])",10) LDY(#O "+96(%[a])",11) SHUF_OP(4,5,14,15,"vfmadd231ps",3) \
 SUBY(10,8,10) SUBY(11,9,11) SHUF_OP(8,9,14,15,"vfmadd231ps",1) \
 SUBY(10,4,6) SUBY(11,5,7) STY(10,#O "+64(%[as])") STY(11,#O "+96(%[as])") \
 SHUF_OP(10,11,14,15,"vfmadd231ps",2) STY(6,#O "+64(%[a])") STY(7,#O "+96(%[a])") \
 SHUF_OP(6,7,14,15,"vfmadd231ps",0) \
 LDY(#O "+0(%[b])",4) LDY(#O "+32(%[b])",7) LDY(#O "+0(%[c])",5) LDY(#O "+32(%[c])",8) \
 "vsubps " #O "+0(%[a]),%%ymm4,%%ymm6\n\tvsubps " #O "+32(%[a]),%%ymm7,%%ymm9\n\t" \
 SUBY(6,5,5) SUBY(9,8,8) STY(6,#O "+0(%[as])") STY(9,#O "+32(%[as])") \
 STY(5,#O "+0(%[a])") STY(8,#O "+32(%[a])")

NH void sa_s312(float *restrict a, float *restrict b, const float *restrict c) {
    float *as = A_str2, *x7 = POOL.x7, *x3 = POOL.x3, *xp = xi, *x4 = POOL.x4;
    unsigned long rc = 64, kc = 0;
    __asm__ __volatile__(
        ".p2align 5\n\t1:\n\t" ZXY(0) ZXY(1) ZXY(2) ZXY(3)
        "movl $4,%k[kc]\n\t.p2align 6\n\t.nops 32\n\t2:\n\t"
        SAS_BLK(0) SAS_BLK(128)
        "addq $256,%[a]\n\taddq $256,%[b]\n\taddq $256,%[c]\n\taddq $256,%[as]\n\tdecl %k[kc]\n\tjnz 2b\n\t"
        HRED(0,1,4,5,6,7,x7,x3) HRED(2,3,4,5,6,7,xp,x4)
        "addq $8,%[x7]\n\taddq $8,%[x3]\n\taddq $8,%[xp]\n\taddq $8,%[x4]\n\tdecl %k[rc]\n\tjnz 1b\n\t"
        : [a]"+&r"(a),[b]"+&r"(b),[c]"+&r"(c),[as]"+&r"(as),[x7]"+&r"(x7),[x3]"+&r"(x3),[xp]"+&r"(xp),[x4]"+&r"(x4),[rc]"+&r"(rc),[kc]"+&r"(kc)
        : : CLOB16);
}
#undef SAS_BLK

#define SAT_BLK(O, P, Q, M) \
    LDY(#O "+64(%[a])",8) LDY(#O "+96(%[a])",9) \
    "vsubps " #O "+64(%[as]),%%ymm8,%%ymm10\n\tvsubps " #O "+96(%[as]),%%ymm9,%%ymm11\n\t" \
    STY(10,#O "+64(%[as])") STY(11,#O "+96(%[as])") \
    SHUF_OP(8,9,12,13,M,P) SHUF_OP(10,11,14,15,M,Q) \
    LDY(#O "+0(%[a])",8) LDY(#O "+32(%[a])",9) \
    "vsubps " #O "+0(%[as]),%%ymm8,%%ymm8\n\tvsubps " #O "+32(%[as]),%%ymm9,%%ymm9\n\t" \
    STY(8,#O "+0(%[as])") STY(9,#O "+32(%[as])")

NH void sa_tail(const float *restrict a12) {
    float *as = A_str2, *x2 = POOL.x2, *xp = xi;
    unsigned long rc = 64;
    __asm__ __volatile__(
        ".p2align 6\n\t.nops 32\n\t1:\n\t"
        SAT_BLK(0,0,4,"vmulps") SAT_BLK(128,1,5,"vmulps") SAT_BLK(256,2,6,"vmulps") SAT_BLK(384,3,7,"vmulps")
        SAT_BLK(512,0,4,"vfmadd231ps") SAT_BLK(640,1,5,"vfmadd231ps") SAT_BLK(768,2,6,"vfmadd231ps") SAT_BLK(896,3,7,"vfmadd231ps")
        ADDY(1,0,0) ADDY(3,2,2) ADDY(2,0,0) ADDY(5,4,4) ADDY(7,6,6) ADDY(6,4,4)
        HRED(0,4,8,9,10,11,x2,xp)
        "addq $1024,%[a]\n\taddq $1024,%[as]\n\taddq $8,%[x2]\n\taddq $8,%[xp]\n\tdecl %k[rc]\n\tjnz 1b\n\t"
        : [a]"+&r"(a12),[as]"+&r"(as),[x2]"+&r"(x2),[xp]"+&r"(xp),[rc]"+&r"(rc)
        : : CLOB16);
}
#undef SAT_BLK

#define DOT7_LOAD(O,I) LDY(#O "(%[x],%[" #I "])",10) LDY("32+" #O "(%[x],%[" #I "])",11)
#define DOT7_DIFF(O,I,L) "vsubps " #O "(%[" #L "],%[" #I "]),%%ymm10,%%ymm10\n\tvsubps 32+" #O "(%[" #L "],%[" #I "]),%%ymm11,%%ymm11\n\t" STY(10,#O "(%[" #L "],%[" #I "])") STY(11,"32+" #O "(%[" #L "],%[" #I "])")
#define DOT7_PLAIN(O,D) DOT7_LOAD(O,i) BC(#D "(%[a])",12) BC("32+" #D "(%[a])",13) DOT7_DIFF(O,i,y) DOT7_DIFF(O,i,p) FMA(10,12,6) FMA(11,12,7) FMA(10,13,8) FMA(11,13,9)
#define DOT7_PAIR(O,H,F,E,R,S) DOT7_LOAD(O,j) FNMA(10,11,H) DOT7_DIFF(O,j,y) FNMA(10,11,F) DOT7_DIFF(O,j,p) FNMA(10,11,E) FMA(10,12,R) FMA(10,13,S) FMA(11,14,R) FMA(11,15,S)
#define DOT7_GROUP(O,D) DOT7_PLAIN(O,D) BC("64+" #D "(%[a])",12) BC("96+" #D "(%[a])",13) BC("68+" #D "(%[a])",14) BC("100+" #D "(%[a])",15) DOT7_PAIR(128+O,0,2,4,6,8) DOT7_PAIR(192+O,1,3,5,7,9) DOT7_PLAIN(256+O,4+D)
#define DOT7_STEP(D) DOT7_GROUP(-256,D) "addq $512,%[j]\n\taddq $512,%[i]\n\t"
static __attribute__((noinline, hot, aligned(256), optimize("O2"))) void packed_t23(
        float *x, float *y, float *p, float *bias, const float *left, float *out) {
    for (long half = 0; half < 2; ++half) {
        long i = 256, j = 192 * half + 256;
        const float *a = left;
        __asm__ volatile(
            ZYY(0) ZYY(1) ZYY(2) ZYY(3) ZYY(4) ZYY(5) ZYY(6) ZYY(7) ZYY(8) ZYY(9)
            ".p2align 6\n\t.nops 32\n\t1:\n\t"
            DOT7_STEP(0) DOT7_STEP(8) DOT7_STEP(16) DOT7_STEP(24)
            "addq $128,%[a]\n\tcmpq $16640,%[i]\n\tjnz 1b\n\t"
            STY(0,"16384(%[x])") STY(1,"16416(%[x])") STY(2,"(%[f])") STY(3,"32(%[f])")
            STY(4,"(%[e])") STY(5,"32(%[e])") STY(6,"(%[c])") STY(7,"32(%[c])")
            STY(8,"128(%[c])") STY(9,"160(%[c])")
            : [i]"+&r"(i),[j]"+&r"(j),[a]"+&r"(a)
            : [x]"r"(x+16*half),[y]"r"(y+16*half),[p]"r"(p+16*half),[f]"r"(bias+16*half),[e]"r"(ne_buf+16*half),[c]"r"(out+16*half)
            : CLOB16);
    }
}
#undef DOT7_STEP
#undef DOT7_GROUP
#undef DOT7_PAIR
#undef DOT7_PLAIN
#undef DOT7_DIFF
#undef DOT7_LOAD

#define EX0(o)
#define EX1(o) ,w+(o),z+(o)
#define P256(NAME,PA,PU,K,E) static __attribute__((noinline, noclone, hot, aligned(256), optimize("O2"))) void NAME( \
float *A, float *B, float *C, const float *next_b, int next_lb, const float *p1xi,float *w,float *z) { \
float *a11=A, *a12=A+SAQ, *a21=A+2*SAQ, *a22=A+3*SAQ; \
float *b12=B+4*PANEL, *b21=B+8*PANEL, *b22=B+12*PANEL; \
float *c12=C+RT, *c21=C+DN, *c22=c21+RT; \
for (int k=3; k>=0; --k) { \
float *p=B+k*PANEL; \
first_panel(C+CP(k),a11,p,p+4096); \
p128_store_q(p,p+4096,C+CP(k)+2*PAD_STRIDE,a21+(3-k)*63*128,k?p-PANEL:b12+3*PANEL,32,a11+2*H,p1xi+2,63); \
} \
sa_s312(a11,a21,a22);float*old=a11;a11=a21;a21=old; \
for (int k=3; k>=0; --k) { \
float *t=b12+k*PANEL; \
first_panel(c21+CP(k),a11,t,ny[k]); \
p128_store(t,ny[k],c21+CP(k)+2*PAD_STRIDE,k?t-PANEL:b22,32,a11+2*H,POOL.x3+2,63); \
} \
for (int k=0; k<4; ++k) { \
packed_t23(b22+k*PANEL,b12+k*PANEL,B+k*PANEL,ny[k],a21,c22+CP(k)); \
p128_store(B+k*PANEL,ne_buf,c22+CP(k)+2*PAD_STRIDE,k<3?b22+(k+1)*PANEL:A_str2,32,a21+2*H,POOL.x7+2,63); \
} \
for (int k=3; k>=0; --k) \
PU(b12+k*PANEL,ny[k],C+CP(k),c21+CP(k),k?b12+(k-1)*PANEL:b22,32,A_str2,xi,64 E(DN+CP(k))); \
sa_tail(a12); \
for (int k=0; k<4; ++k) { \
float *p=b22+k*PANEL; \
PA(p,p+4096,c12+CP(k),k<3?p+PANEL:b21,32,A_str2,xi,64 E(RT+CP(k))); \
} \
for (int k=0; k<4; ++k) { \
float *p=b21+k*PANEL; \
first_panel_dual(C+CP(k),p,b12+k*PANEL,ny[k],a12); \
if(K) for(int j=CP(k);j<CP(k)+64;j+=8){V v=VL(C+j);if(K==3)VS(z+j,VA(v,VL(z+j)));VS(C+j,VA(K==2?VA(v,v):v,VL(w+j)));} \
PA(p,p+4096,C+CP(k)+2*PAD_STRIDE,k<3?p+PANEL:a22,32,a12+2*H,POOL.x2+2,63 E(CP(k)+2*PAD_STRIDE)); \
} \
for (int k=3; k>=0; --k) \
PA(b12+k*PANEL,ny[k],c21+CP(k),k?b12+(k-1)*PANEL:next_b,k?32:next_lb,a22,POOL.x4,64 E(DN+CP(k))); \
}
P256(packed256,p128_add,p128_u3_,0,EX0)
P256(pk1,ea1,eu1,1,EX1)
P256(pk2,ea2,eu2,2,EX1)
P256(pk3,ea3,eu3,3,EX1)
#undef P256
#undef EX0
#undef EX1

static int hp_init;
static float *FL[NB];
static int FN;
AI float *get(void) { return FL[--FN]; }
AI void put(float *p) { FL[FN++] = p; }
static float *OA[7], *OB[7], *OP[7];

/* index of a row pair / column inside one 256 x 256 operand block */
AI int ia(int i, int j) { return ((i >> 7) * 2 + ((j >> 7) & 1)) * SAQ + (i & 126) * H + ((j & 64) ? 0 : 16) + 4 * (j & 63); }
AI int blk(int i, int j) { return (i >> 8) * 2 + (j >> 8); }
AI void sum4_a(V a, V b, V c, V d, V *r) {
    r[0] = VA(c, d); r[1] = VD(r[0], a); r[2] = VD(a, c); r[3] = VM(VD(b, r[1]), _mm256_set1_ps(0.5f));
}
AI void sum4_b(V a, V b, V c, V d, V *r) {
    r[0] = VD(b, a); r[1] = VD(d, r[0]); r[2] = VD(d, b); r[3] = VM(VD(c, r[1]), _mm256_set1_ps(0.5f));
}
/* the four 512 x 512 quadrants of a row-major 1024 x 1024 source */
enum { LDR = 1024, HR = 512, QR = HR * LDR };
#define PF4(p) do { const float *p_ = (p); PF1(p_); PF1(p_ + HR); PF1(p_ + QR); PF1(p_ + QR + HR); } while (0)
AI __m256i absorb(__m256i w,V a,V b,V c,V d){
#define MAG(x) _mm256_and_si256(_mm256_set1_epi32(0x7fffffff),_mm256_castps_si256(x))
#define MX _mm256_max_epi32
 return MX(w,MX(MX(MAG(a),MAG(b)),MX(MAG(c),MAG(d))));
#undef MX
#undef MAG
}
AI int within(__m256i w,float r){
 return !_mm256_movemask_epi8(_mm256_cmpgt_epi32(w,_mm256_castps_si256(_mm256_set1_ps(r))));
}
#define S4(f,p,r) do { V i0=VLU(p),i1=VLU((p)+HR),i2=VLU((p)+QR),i3=VLU((p)+QR+HR); obs=absorb(obs,i0,i1,i2,i3); f(i0,i1,i2,i3,r); }while(0)
#define W4(o, r) do { VS(d0 + (o), (r)[0]); VS(d1 + (o), (r)[1]); VS(d2 + (o), (r)[2]); VS(d3 + (o), (r)[3]); } while (0)
#define FN2 static __attribute__((noinline, noclone, hot, aligned(64), optimize("O3")))
/* 1024 level A sums, S[0..15] = the 256 blocks of S1, S2, S3, S4; every slot is written in address order */
#define WN(o, r) do { VS(d0 + (o), (r)[0]); VST(d1 + (o), (r)[1]); VS(d2 + (o), (r)[2]); VST(d3 + (o), (r)[3]); } while (0)
#define WA(p,o) do{V l_[4],h_[4];S4(sum4_a,(p),l_);S4(sum4_a,(p)+H,h_);\
 if(i&H)for(int n_=0;n_<4;n_++)l_[n_]=VA(l_[n_],h_[n_]);\
 WN(o,l_);WN((o)+SAQ,h_);}while(0)
FN2 __m256i sums_a_raw(const float *restrict X, float *const *S) {
 __m256i obs=_mm256_setzero_si256();
    for (int i = 0; i < HR; i += 2) for (int j = 0; j < HR; j += 2*H) {
        const float *x = X + (size_t)i * LDR + j;
        const int b = blk(i, j), o0 = ia(i & 255, (j & 255) + 64);
        float *d0 = S[b] + o0, *d1 = S[4 + b] + o0, *d2 = S[8 + b] + o0, *d3 = S[12 + b] + o0;
        for(int c=0;c<64;c+=8){
            if(i+3<HR&&!(c&8)) for(int t=0;t<=H;t+=H){
                const float *f=x+c+2*LDR+t;PF4(f);PF4(f+LDR);PF4(f+64);PF4(f+64+LDR);
            }
            WA(x+c+64,4*c);WA(x+c+64+LDR,4*c+8);
            WA(x+c,4*c+16);WA(x+c+LDR,4*c+24);
        }
    }
#undef WA
    _mm_sfence();return obs;
}

/* Keep a row-pair projection until the high-column difference has
 * been packed. All four transforms reuse the left-panel loads. */
FN2 __m256i sums_b_raw(const float *restrict X, float *const *S){
 __m256i obs=_mm256_setzero_si256();
 for(int i=0;i<HR;i+=2){
  const int ii=i&255,tail=ii&64;
  const float *xx=X+i*LDR;
  V held[16][4][2];
  for(int j=0;j<HR;j+=128){
   int g=blk(i,j),base=(ii>>7)*8*PANEL+((ii&63)>>1)*128+((j/128)&1)*4*PANEL;
   float *restrict p0=S[g]+base,*restrict p1=S[g+4]+base,*restrict p2=S[g+8]+base,*restrict p3=S[g+12]+base;
   if(tail){
    for(int r=0;r<2;r++){
     _Pragma("GCC unroll 2")
     for(int c=0;c<128;c+=16){
      const float *u=xx+r*LDR+j+c;
      if(i+5<HR)PF4(u+4*LDR);
      V lo[4],hi[4];
      S4(sum4_b,u,lo);S4(sum4_b,u+8,hi);
      int k=(c>>5)*PANEL+(c&16)+r*64;
      int e=(c>>4)+8*r;
      if(ii<128){
        if(j&128){
         _Pragma("GCC unroll 4") for(int t=0;t<4;t++){lo[t]=VD(lo[t],held[e][t][0]); hi[t]=VD(hi[t],held[e][t][1]);}
        }else{
         _Pragma("GCC unroll 4") for(int t=0;t<4;t++){held[e][t][0]=lo[t]; held[e][t][1]=hi[t];}
        }
      }
      VS(p0+k,lo[0]);VS(p0+k+8,hi[0]);
      VST(p1+k,lo[1]);VST(p1+k+8,hi[1]);
      VS(p2+k,lo[2]);VS(p2+k+8,hi[2]);
      VST(p3+k,lo[3]);VST(p3+k+8,hi[3]);
     }
    }
   }else{
    for(int c=0;c<128;c+=8){
     const float *u=xx+j+c;
     if(i+5<HR && !(c&8)){PF4(u+4*LDR); PF4(u+5*LDR);}
     V lo[4],hi[4];
     S4(sum4_b,u,lo);S4(sum4_b,u+LDR,hi);
     int k=(c>>5)*PANEL+32+(c&16)*4+(c&8)*2;
     int e=c>>3;
     if(ii<128){
        if(j&128){
         _Pragma("GCC unroll 4") for(int t=0;t<4;t++){lo[t]=VD(lo[t],held[e][t][0]); hi[t]=VD(hi[t],held[e][t][1]);}
        }else{
         _Pragma("GCC unroll 4") for(int t=0;t<4;t++){held[e][t][0]=lo[t]; held[e][t][1]=hi[t];}
        }
      }
      VS(p0+k,lo[0]);VS(p0+k+8,hi[0]);
      VST(p1+k,lo[1]);VST(p1+k+8,hi[1]);
      VS(p2+k,lo[2]);VS(p2+k+8,hi[2]);
      VST(p3+k,lo[3]);VST(p3+k+8,hi[3]);
    }
   }
  }
 }
 _mm_sfence();return obs;
}
#undef S4
#undef W4
#undef PF4

/* visit a packed A block, B block or product line by line in address order */
#define EACH_B(o) for (int m_ = 0; m_ < 16; ++m_) for (int o = m_ * PANEL, e_ = o + H * 32; o < e_; o += 16)
#define EACH_P(o) for (int m_ = 0; m_ < 16; ++m_) for (int o = CP(m_), e_ = o + H * 32; o < e_; o += 16)
/* A operands of one packed 512 product, partly in place: OA = {c+d, c+d-a, a-c, (b-v)/2, d, a, b} */
FN2 void opa_in(float *const *q) {
    const V half = _mm256_set1_ps(0.5f), z = _mm256_setzero_ps();
    float *restrict a = q[0], *restrict b = q[1], *restrict c = q[2], *restrict d = q[3];
    float *restrict o1 = get(), *restrict o2 = get(), *restrict o3 = get();
    for (int m = 0; m < 4; ++m) for (int r = 0; r < H; r += 2) {
        V e0 = z, e1 = z, e2 = z, e3 = z, e4 = z, e5 = z, e6 = z;
        for (int o = m * SAQ + r * H, f = o + 2 * H; o < f; o += 32) {
            V p[7];
            _Pragma("GCC unroll 4")
            for (int k = o; k < o + 32; k += 8) {
                V va = VL(a + k), vb = VL(b + k), vc = VL(c + k), vd = VL(d + k);
                V u = VA(vc, vd), v = VD(u, va), s = VD(va, vc), t = VM(VD(vb, v), half);
                VS(c+k, u); VS(o1+k, v); VS(o2+k, s); VS(o3+k, t);
                if (m == 0) {
                    if (k == o + 16) { p[0] = u; p[1] = v; p[2] = s; p[3] = t; p[4] = vd; p[5] = va; p[6] = vb; }
                    if (k == o + 24) {
                        e0 = sa_dot(p[0], u, e0); e1 = sa_dot(p[1], v, e1); e2 = sa_dot(p[2], s, e2); e3 = sa_dot(p[3], t, e3);
                        e4 = sa_dot(p[4], vd, e4); e5 = sa_dot(p[5], va, e5); e6 = sa_dot(p[6], vb, e6);
                    }
                }
            }
        }
        if (m == 0) {
            sa_twins(POOL.x1[0] + r, POOL.x1[1] + r, e0, e1); sa_twins(POOL.x1[2] + r, POOL.x1[3] + r, e2, e3);
            sa_twins(POOL.x1[4] + r, POOL.x1[5] + r, e4, e5); sa_finish(POOL.x1[6] + r, e6, z);
        }
    }
    OA[0] = c; OA[1] = o1; OA[2] = o2; OA[3] = o3; OA[4] = d; OA[5] = a; OA[6] = b;
}
/* B operands: OB = {b-a, d-t1, d-b, (c-t2)/2, a, c, d} */
FN2 void opb_in(float *const *q) {
    const V half = _mm256_set1_ps(0.5f);
    float *restrict a = q[0], *restrict b = q[1], *restrict c = q[2], *restrict d = q[3];
    float *restrict o1 = get(), *restrict o2 = get(), *restrict o3 = get();
    EACH_B(o) _Pragma("GCC unroll 2") for (int k = o; k < o + 16; k += 8) {
        V va = VL(a + k), vb = VL(b + k), vc = VL(c + k), vd = VL(d + k);
        V t1 = VD(vb, va), t2 = VD(vd, t1);
        VS(b+k, t1); VS(o1+k, t2); VS(o2+k, VD(vd, vb)); VS(o3+k, VM(VD(vc, t2), half));
    }
    OB[0] = b; OB[1] = o1; OB[2] = o2; OB[3] = o3; OB[4] = a; OB[5] = c; OB[6] = d;
}
/* row-major 512 x 512 at stride 1024 -> the seven packed operands */
FN2 void opa_raw(const float *restrict X) {
    const ptrdiff_t s = 1024, q = 256 * s;
    const V half = _mm256_set1_ps(0.5f), z = _mm256_setzero_ps();
    _Pragma("GCC unroll 7") for (int k = 0; k < 7; ++k) OA[k] = get();
    float *restrict o0 = OA[0], *restrict o1 = OA[1], *restrict o2 = OA[2], *restrict o3 = OA[3], *restrict o4 = OA[4], *restrict o5 = OA[5], *restrict o6 = OA[6];
    for (int i = 0; i < 256; i += 2) for (int h = 0; h < (i<H?256:H); h += 64) {
        const float *x = X + (size_t)i * s + h;
        const int base = ia(i, h);
        if (i < H && !h) {
            V e0 = z, e1 = z, e2 = z, e3 = z, e4 = z, e5 = z, e6 = z;
            for (int j = 0; j < 64; j += 16) {
                const float *px = x + (i < 254 ? 2 * s : 0) + j;
                PF0(px); PF0(px + 256); PF0(px + q); PF0(px + q + 256); px += s;
                PF0(px); PF0(px + 256); PF0(px + q); PF0(px + q + 256);
                for (int c = j; c < j + 16; c += 8) {
                    const int o = base + 4 * c;
                    const float *w0 = x + c, *w1 = w0 + s;
                    V va0 = VLU(w0), vb0 = VLU(w0 + 256), vc0 = VLU(w0 + q), vd0 = VLU(w0 + q + 256);
                    V u0 = VA(vc0, vd0), v0 = VD(u0, va0), t0 = VD(va0, vc0), g0 = VM(VD(vb0, v0), half);
                    VS(o0+o, u0); VS(o1+o, v0); VS(o2+o, t0); VS(o3+o, g0); VS(o4+o, vd0); VS(o5+o, va0); VS(o6+o, vb0);
                    V va1 = VLU(w1), vb1 = VLU(w1 + 256), vc1 = VLU(w1 + q), vd1 = VLU(w1 + q + 256);
                    V u1 = VA(vc1, vd1), v1 = VD(u1, va1), t1 = VD(va1, vc1), g1 = VM(VD(vb1, v1), half);
                    VS(o0+o+8, u1); VS(o1+o+8, v1); VS(o2+o+8, t1); VS(o3+o+8, g1); VS(o4+o+8, vd1); VS(o5+o+8, va1); VS(o6+o+8, vb1);
                    e0 = sa_dot(u0, u1, e0); e1 = sa_dot(v0, v1, e1); e2 = sa_dot(t0, t1, e2); e3 = sa_dot(g0, g1, e3);
                    e4 = sa_dot(vd0, vd1, e4); e5 = sa_dot(va0, va1, e5); e6 = sa_dot(vb0, vb1, e6);
                }
            }
            sa_twins(POOL.x1[0] + i, POOL.x1[1] + i, e0, e1); sa_twins(POOL.x1[2] + i, POOL.x1[3] + i, e2, e3);
            sa_twins(POOL.x1[4] + i, POOL.x1[5] + i, e4, e5); sa_finish(POOL.x1[6] + i, e6, z);
        } else {
            for (int j = 0; j < 64; j += 16) {
                const float *px = x + (i < 254 ? 2 * s : 0) + j;
                PF0(px); PF0(px + 256); PF0(px + q); PF0(px + q + 256); px += s;
                PF0(px); PF0(px + 256); PF0(px + q); PF0(px + q + 256);
                _Pragma("GCC unroll 2")
                for (int c = j; c < j + 16; c += 8) {
                    const int o = base + 4 * c;
                    _Pragma("GCC unroll 2")
                    for (int r = 0; r < 2; ++r) {
                        const float *w = x + r * s + c; const int k = o + 8 * r;
                        V va = VLU(w), vb = VLU(w + 256), vc = VLU(w + q), vd = VLU(w + q + 256);
                        if(i>=H){
 const float *p=w+H;int l=k+SAQ;
 V a=VLU(p),b=VLU(p+256),c1=VLU(p+q),d=VLU(p+q+256);
 V l1=VA(c1,d),l2=VD(l1,a);
 VS(o0+l,l1);VS(o1+l,l2);VS(o2+l,VD(a,c1));VS(o3+l,VM(VD(b,l2),half));
 VS(o4+l,d);VS(o5+l,a);VS(o6+l,b);
 va=VA(va,a);vb=VA(vb,b);vc=VA(vc,c1);vd=VA(vd,d);
}
V u = VA(vc, vd), v = VD(u, va), t = VD(va, vc), g = VM(VD(vb, v), half);
                        VS(o0+k, u); VS(o1+k, v); VS(o2+k, t); VS(o3+k, g); VS(o4+k, vd); VS(o5+k, va); VS(o6+k, vb);
                    }
                }
            }
        }
    }
}
FN2 void opb_raw(const float *restrict X) {
    const ptrdiff_t s = 1024, q = 256 * s;
    const V half = _mm256_set1_ps(0.5f);
    _Pragma("GCC unroll 7") for (int k = 0; k < 7; ++k) OB[k] = get();
    float *restrict o0 = OB[0], *restrict o1 = OB[1], *restrict o2 = OB[2], *restrict o3 = OB[3], *restrict o4 = OB[4], *restrict o5 = OB[5], *restrict o6 = OB[6];
#define ST7(o, a, b, c, d) do { const int k_ = (o); V t1 = VD(b, a), t2 = VD(d, t1); VS(o0+k_, t1); VS(o1+k_, t2); VS(o2+k_, VD(d, b)); \
    VS(o3+k_, VM(VD(c, t2), half)); VS(o4+k_, a); VS(o5+k_, c); VS(o6+k_, d); } while (0)
    for (int i = 0; i < 256; i += 2) {
        const float *x = X + (size_t)i * s;
        const int up = i < H, off = (i >> 7) * 8 * PANEL + ((i & 63) >> 1) * 128;
        for (int j = 0; j < H; j += 8) {
            const int h = j & 31, k = off + (j >> 5) * PANEL;
            const int e0 = (i & 64) ? k + h : k + 32 + (h & 16) * 4 + (h & 8) * 2, e1 = (i & 64) ? e0 + 64 : e0 + 8;
            if (!(j & 8)) _Pragma("GCC unroll 2") for (int g = 0; g < 2; ++g) {
                const float *p = x + j + ((i < 254 ? 2 : 0) + g) * s;
                PF0(p); PF0(p + 256); PF0(p + q); PF0(p + q + 256); PF0(p + H); PF0(p + H + 256); PF0(p + H + q); PF0(p + H + q + 256);
            }
            _Pragma("GCC unroll 2")
            for (int r = 0; r < 2; ++r) {
                const float *w = x + r * s + j; const int e = r ? e1 : e0;
                V a = VLU(w), b = VLU(w + 256), c = VLU(w + q), d = VLU(w + q + 256);
                ST7(e, a, b, c, d);
                V a2 = VLU(w + H), b2 = VLU(w + H + 256), c2 = VLU(w + H + q), d2 = VLU(w + H + q + 256);
                if (up) { a2 = VD(a2, a); b2 = VD(b2, b); c2 = VD(c2, c); d2 = VD(d2, d); }
                ST7(e + 4 * PANEL, a2, b2, c2, d2);
            }
        }
    }
#undef ST7
}

static __attribute__((noinline, noclone, hot, aligned(64))) void leaves(void) {
    static const signed char ka[7] = {0, 1, 2, 5, 3, 4, 6}, kb[7] = {0, 1, 2, 4, 6, 3, 5};
    for (int n = 0; n < 7; ++n) {
        float *a = OA[ka[n]], *b = OB[kb[n]], *p = get();
        packed256(a, b, p, n < 6 ? OB[kb[n + 1]] + 3 * PANEL : NULL, 32, POOL.x1[ka[n]],p,p);
        OP[ka[n]] = p;
        put(b); put(a);
    }
}
/* products by role: P5 = OP[0], P6 = OP[1], P7 = OP[2], P3 = OP[3], P4 = OP[4], P1 = OP[5], P2 = OP[6] */
#define PV(n) VL(P##n + k)
#define QVALS V p1 = PV(1), u2 = VA(p1, PV(6)), p5 = PV(5), u3 = VA(u2, PV(7)), p3 = PV(3), p4 = PV(4); \
    p3 = VA(p3, p3); p4 = VA(p4, p4); V q11 = VA(p1, PV(2)), q12 = VA(VA(u2, p5), p3), q21 = VA(u3, p4), q22 = VA(u3, p5);
#define PDECL float *restrict P5 = OP[0], *restrict P6 = OP[1], *restrict P7 = OP[2], *restrict P3 = OP[3], *restrict P4 = OP[4], *restrict P1 = OP[5], *restrict P2 = OP[6];
/* finish a 512 product in place; R receives its four packed quadrants */
/* Allocate exactly as in the original leaves. No slot is acquired
 * between this plan and completion. Only consumed inputs serve as
 * the extra partials. The four returned panel addresses and the
 * free stack therefore retain the original calibrated layout. */
FN2 void cmb_keep(float **R) {
static const signed char ka[7] = {0, 1, 2, 5, 3, 4, 6}, kb[7] = {0, 1, 2, 4, 6, 3, 5};
for(int i=0;i<7;i++){OP[ka[i]]=get();put(OB[kb[i]]);put(OA[ka[i]]);}
float *p1=OP[0],*x=OB[4],*y=OB[1];
#define LV(a,b,f,c,n,w,z) f(OA[a],OB[b],c,n,32,POOL.x1[a],w,z)
LV(5,4,packed256,p1,OB[1]+3*PANEL,p1,p1);
LV(1,1,pk1,x,OB[2]+3*PANEL,p1,p1);
LV(2,2,pk1,y,OB[0]+3*PANEL,x,x);
LV(0,0,pk3,OP[2],OB[6]+3*PANEL,y,x);
LV(3,6,pk2,OP[3],OB[3]+3*PANEL,x,x);
LV(4,3,pk2,OP[4],OB[5]+3*PANEL,y,y);
LV(6,5,pk1,OP[6],NULL,p1,p1);
#undef LV
R[0]=OP[6];R[1]=OP[3];R[2]=OP[4];R[3]=OP[2];put(OP[5]);put(OP[0]);put(OP[1]);
}
/* Integrate the output check into the register-to-C path. The unsigned
 * ordering of doubled FP32 bit patterns is the ordering of |value|. */
static __m256i wordpeak[2];
AI void outc(float *c, V v, const int mode, const int index) {
    __m256i x=_mm256_castps_si256(v);
    wordpeak[index]=_mm256_max_epu32(wordpeak[index],_mm256_add_epi32(x,x));
    if(mode==2) VST(c,v); else VSU(c,v);
}

#define SEND(p,a,b) do{V _l=(a),_h=(b);if(r>=128)_l=VD(_h,_l);outc((p)+j,_l,mode,(x>>3)%2);outc((p)+j+128,_h,mode,(x>>3)%2);}while(0)
#define STEP(k0,j0,q1,q4) do{int kk=(k0);V f5=VL(r5+kk),qq=VL((WQ)[br]+(j0)),u=VA(qq,VL(r1+kk)),v=VA(u,VL(r7+kk)); \
(q1)=VA(qq,VL(r2+kk));(q4)=VA(v,f5);VS(r5+kk,VA(u,f5));VS(r7+kk,v);}while(0)
AI void cmb_u3_2p(float *const *R6, float *const *R5, float *const *R7, float *const *R2, float *restrict C, ptrdiff_t sc, const int mode) {
    PDECL
    float w11[2][256] BUF, w12[2][256] BUF, w21[2][256] BUF, w22[2][256] BUF;
    for (int r0 = 0; r0 < 256; r0 += 2) {
        for (int br = 0; br < 2; ++br) {
            const int r = r0 + br;
            const int rb = (r >> 7) * DN + (r & 127) * 32, rn = ((r + 1) >> 7) * DN + ((r + 1) & 127) * 32;
            for (int s = 0; s < 8; ++s) {
                if (r + 1 < 256) {
                    const int v = rn + CP(s);
                    PF0(P1+v); PF0(P2+v); PF0(P3+v); PF0(P4+v); PF0(P5+v); PF0(P6+v); PF0(P7+v);
                    PF0(P1+v+16); PF0(P2+v+16); PF0(P3+v+16); PF0(P4+v+16); PF0(P5+v+16); PF0(P6+v+16); PF0(P7+v+16);
                }
                _Pragma("GCC unroll 4")
                for (int x = 0; x < 32; x += 8) {
                    const int k = rb + CP(s) + x, j = s * 32 + x; QVALS
                    VS(w11[br]+j,q11); VS(w12[br]+j,q12); VS(w21[br]+j,q21); VS(w22[br]+j,q22);
                }
            }
        }
#define U3Q(z,W,COFF) do { float *restrict r1=R6[z],*restrict r5=R5[z],*restrict r7=R7[z],*restrict r2=R2[z]; \
    for (int br=0;br<2;++br) { const int r=r0+br; float *restrict d_=C+(size_t)r*sc+(COFF); \
        const int rb=(r>>7)*DN+(r&127)*32, rn=((r+1)>>7)*DN+((r+1)&127)*32; \
        for (int s=0;s<4;++s) { if (r+1<256) { for(int side=0;side<=RT;side+=RT){int v=rn+CP(s)+side; PF0(r1+v); PF0(r1+v+16); PF0(r5+v); PF0(r5+v+16); PF0(r7+v); PF0(r7+v+16); PF0(r2+v); PF0(r2+v+16); }} \
        _Pragma("GCC unroll 4") for (int x=0;x<32;x+=8) { int k=rb+CP(s)+x, j=s*32+x; float (*WQ)[256]=(W);V l1,l4,h1,h4; \
            STEP(k,j,l1,l4);STEP(k+RT,j+128,h1,h4);SEND(d_-QR-HR,l1,h1);SEND(d_,l4,h4); } } } } while (0)
        U3Q(0,w11,0); U3Q(1,w12,256); U3Q(2,w21,256*sc); U3Q(3,w22,256*sc+256);
#undef U3Q
    }
    _Pragma("GCC unroll 7") for (int k = 0; k < 7; ++k) put(OP[k]);
    for(int k=0;k<4;k++){put(R6[k]);put(R2[k]);}
}
AI void cmb_a_2p(float *const *R1, float *restrict C, ptrdiff_t sc, const int two, const int mode) {
    PDECL
    float w11[2][256] BUF, w12[2][256] BUF, w21[2][256] BUF, w22[2][256] BUF;
    for (int r0 = 0; r0 < 256; r0 += 2) {
        for (int br = 0; br < 2; ++br) {
            const int r = r0 + br;
            const int rb = (r >> 7) * DN + (r & 127) * 32, rn = ((r + 1) >> 7) * DN + ((r + 1) & 127) * 32;
            for (int s = 0; s < 8; ++s) {
                if (r + 1 < 256) {
                    const int v = rn + CP(s);
                    PF0(P1+v); PF0(P2+v); PF0(P3+v); PF0(P4+v); PF0(P5+v); PF0(P6+v); PF0(P7+v);
                    PF0(P1+v+16); PF0(P2+v+16); PF0(P3+v+16); PF0(P4+v+16); PF0(P5+v+16); PF0(P6+v+16); PF0(P7+v+16);
                }
                _Pragma("GCC unroll 4")
                for (int x = 0; x < 32; x += 8) {
                    const int k = rb + CP(s) + x, j = s * 32 + x; QVALS
                    if (two) { q11 = VA(q11, q11); q12 = VA(q12, q12); q21 = VA(q21, q21); q22 = VA(q22, q22); }
                    VS(w11[br]+j,q11); VS(w12[br]+j,q12); VS(w21[br]+j,q21); VS(w22[br]+j,q22);
                }
            }
        }
#define AQ(z,W,COFF) do { float *restrict r1=R1[z]; \
    for (int br=0;br<2;++br) { const int r=r0+br; float *restrict d_=C+(size_t)r*sc+(COFF); \
        const int rb=(r>>7)*DN+(r&127)*32, rn=((r+1)>>7)*DN+((r+1)&127)*32; \
        for (int s=0;s<4;++s) { if (r+1<256) { for(int side=0;side<=RT;side+=RT){int v=rn+CP(s)+side; PF0(r1+v); PF0(r1+v+16); }} \
        _Pragma("GCC unroll 4") for (int x=0;x<32;x+=8) { int k=rb+CP(s)+x, j=s*32+x; V l=VA(VL(r1+k),VL((W)[br]+j)),h=VA(VL(r1+k+RT),VL((W)[br]+j+128));SEND(d_,l,h); } } } } while (0)
        AQ(0,w11,0); AQ(1,w12,256); AQ(2,w21,256*sc); AQ(3,w22,256*sc+256);
#undef AQ
#undef STEP
#undef SEND
    }
    _Pragma("GCC unroll 7") for (int k = 0; k < 7; ++k) put(OP[k]);
    _Pragma("GCC unroll 4") for (int k = 0; k < 4; ++k) put(R1[k]);
}
FN2 void cmb_u3(float *const *R6, float *const *R5, float *const *R7, float *const *R2, float *C) { if (((uintptr_t)C & 31u) == 0) cmb_u3_2p(R6, R5, R7, R2, C, LDR, 2); else cmb_u3_2p(R6, R5, R7, R2, C, LDR, 0); }
FN2 void cmb_a2(float *const *b, float *C) { if (((uintptr_t)C & 31u) == 0) cmb_a_2p(b, C, LDR, 1, 2); else cmb_a_2p(b, C, LDR, 1, 0); }
static __attribute__((noinline, noclone)) int fuse1024(const float *A, const float *B, float *C,const float *cap){
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (!hp_init) {
        hp_init = 1;
        madvise(&AR, sizeof AR, MADV_HUGEPAGE);
    }
#else
    (void)hp_init;
#endif
    float *S[16], *T[16], *R2[4], *R5[4], *R7[4], *R6[4];
    float *c12 = C + 512, *c21 = C + QR, *c22 = c21 + 512;
    static const signed char so[NB] = {34, 8, 31, 4, 18, 23, 37, 28, 15, 13, 26, 27, 20, 24, 32, 0, 33, 29, 30, 9, 12, 35, 11, 25, 17, 21, 16, 14, 1, 38, 2, 10, 36, 6, 19, 3, 7, 5, 22};
    FN = 0; for (int k = NB - 1; k >= 0; --k) FL[FN++] = AR.s.b[so[k]];
    for (int k = 0; k < 16; ++k) S[k] = get();
    if(!within(sums_a_raw(A, S),cap[0]))return 0;
    for (int k = 0; k < 16; ++k) T[k] = get();
    if(!within(sums_b_raw(B, T),cap[1]))return 0;
    opa_in(S + 8); opb_in(T + 8); cmb_keep(R7);
    opa_in(S); opb_in(T); cmb_keep(R5);
    opa_raw(A + 512); opb_raw(B + QR); cmb_keep(R2);
    opa_in(S + 4); opb_in(T + 4); cmb_keep(R6);
    opa_raw(A); opb_raw(B); leaves(); cmb_u3(R6, R5, R7, R2, c22);
    opa_raw(A + QR + 512); opb_in(T + 12); leaves(); cmb_a2(R7, c21);
    opa_in(S + 12); opb_raw(B + QR + 512); leaves(); cmb_a2(R5, c12);
 _mm_sfence();return 1;
}
#define ORDER 1024
#define ADD _mm256_add_ps
#define SUB _mm256_sub_ps
#define LOAD _mm256_loadu_ps
#define STORE _mm256_storeu_ps
#define ZERO _mm256_setzero_ps()
#define NEGMA _mm256_fnmadd_ps
#define HOT static __attribute__((noinline,aligned(64),hot))
#define INLINE static inline __attribute__((always_inline))
#define ALIGN __attribute__((aligned(64)))
INLINE float horizontal(V r){
    __m128 a=_mm_add_ps(_mm256_castps256_ps128(r),_mm256_extractf128_ps(r,1));
    a=_mm_add_ps(a,_mm_movehl_ps(a,a));
    return _mm_cvtss_f32(_mm_add_ss(a,_mm_shuffle_ps(a,a,0x55)));
}
INLINE int correlated(float bound) {
    __m256i best=wordpeak[0];
    for(int i=1;i<2;i++)best=_mm256_max_epu32(best,wordpeak[i]);
    __m256i limit=_mm256_slli_epi32(_mm256_castps_si256(_mm256_set1_ps(bound)),1);
    return _mm256_movemask_epi8(_mm256_cmpeq_epi32(limit,_mm256_max_epu32(best,limit)))!=-1;
}

/* Test scale, correlation of neighboring and reflected coordinates,
 * drift and sparse projections before selecting the reduction tree. */
HOT int survey(const float *p,float *out){
 const V mask=_mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
 V apow=ZERO,peak=ZERO,energy=ZERO,cross=ZERO,neighbour=ZERO,drift=ZERO,near=ZERO;
 for(int i=0;i<ORDER/2;i+=8){
  int j=(i*29)&(ORDER/2-16);
  const float *p0=p+i*ORDER+j;
  for(int l=0;l<16;l+=8){
   V a=LOAD(p0+l),b=LOAD(p0+l+ORDER/2);
   V c=LOAD(p0+l+ORDER*ORDER/2),d=LOAD(p0+l+ORDER*ORDER/2+ORDER/2);
   V aa=_mm256_and_ps(a,mask),bb=_mm256_and_ps(b,mask),cc=_mm256_and_ps(c,mask),dd=_mm256_and_ps(d,mask);
   V x=ADD(VM(a,a),VM(d,d)),y=ADD(VM(b,b),VM(c,c));
   energy=ADD(energy,ADD(x,y)); peak=_mm256_max_ps(peak,_mm256_max_ps(_mm256_max_ps(aa,bb),_mm256_max_ps(cc,dd)));
   cross=ADD(cross,ADD(VM(aa,bb),VM(cc,dd)));
   near=ADD(near,ADD(VM(aa,cc),VM(bb,dd)));
   drift=ADD(drift,ADD(ADD(a,b),ADD(c,d)));
    apow=ADD(apow,VM(a,a));neighbour=ADD(neighbour,VM(aa,_mm256_permute_ps(aa,177)));
  }
 }
 float m[8]; STORE(m,peak);float u=0;
 for(int h=0;h<8;h++)if(m[h]>u)u=m[h];*out=u;
 if(!(u>=0x1p-49f&&u<=0x1p49f))return 0;
 float e=horizontal(energy),cnt=(float)(ORDER/2/8*64);
 if(e<.11f*cnt*u*u||e>.43f*cnt*u*u||__builtin_fabsf(horizontal(drift))>.17f*cnt*u)return 0;
 return horizontal(cross)<.45f*e&&horizontal(near)<.45f*e&&horizontal(neighbour)<.935f*horizontal(apow);
}

/* Estimate whether corresponding 128-wide K segments have almost
 * proportional magnitudes. All rows on the left and all columns on
 * the right are checked. Fall back before any fast-product work. */
INLINE V related(V x,V y,V t){
 V mask=_mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
 V l=_mm256_and_ps(x,mask),r=_mm256_and_ps(y,mask);
 V e=_mm256_fmadd_ps(x,x,_mm256_mul_ps(y,y));
 return ADD(t,NEGMA(_mm256_mul_ps(l,_mm256_set1_ps(2.085f)),r,e));
}
HOT int panel_risk(const float *a,const float *b){
 enum{npart=ORDER/256,count=32/npart, pitch=128/count};
 /* Within each group check sign agreement independently of energy. */
 for(int g=0;g<ORDER;g+=512){
  for(int i=0;i<ORDER;i++){
   V s=ZERO; int flips=0;
   for(int h=0;h<8;h++){
    const float *p=a+i*ORDER+g+256*((h>>1)&1)+(((h>>1)*32+i*11)&112)+8*(h&1);
    V x=LOAD(p),y=LOAD(p+128);
    s=related(x,y,s);
    flips+=__builtin_popcount(_mm256_movemask_ps(_mm256_xor_ps(x,y)));
   }
   if(horizontal(s)<0||flips<9||flips>55)return 1;
  }
  /* Run the energy and sign checks in B column strips, retaining
     64 paired samples per column per group. */
  for(int j=0;j<ORDER;j+=1024){
   V s[128]={0};__m256i d[128]={0};
   _Pragma("GCC unroll 1") for(int h=0;h<64;h++){
    int k=g+(h&1)*256+4*(h/2)+(h*7+j/1024)%4;
    const float *p=b+k*ORDER+j;
    _Pragma("GCC unroll 4")
    for(int r=0;r<128;r++){
     V x=LOAD(p+8*r),y=LOAD(p+128*ORDER+8*r);
     s[r]=related(x,y,s[r]);
     __m256i f=_mm256_castps_si256(_mm256_xor_ps(x,y));
     d[r]=_mm256_add_epi32(d[r],_mm256_srli_epi32(f,31));
    }
   }
   V lo=ZERO;__m256i mx=_mm256_setzero_si256();
   for(int r=0;r<128;r++){
    lo=_mm256_min_ps(lo,s[r]);
    mx=_mm256_max_epi32(mx,_mm256_abs_epi32(_mm256_sub_epi32(d[r],_mm256_set1_epi32(32))));
   }
   if(_mm256_movemask_ps(_mm256_cmp_ps(lo,ZERO,_CMP_LT_OQ))||
      _mm256_movemask_epi8(_mm256_cmpgt_epi32(mx,_mm256_set1_epi32(23))))return 1;
  }
 }
 return 0;
}
/* Normalize each projection by its own operands' squared norms.
 * Pair limits are below two and the triple limit is below three. */
typedef struct { V a,b,c,u,v,w; } test3;
INLINE void take3(V x,V y,V z,test3 *t,int col){
 V u=col?SUB(x,y):ADD(x,y),v=SUB(x,z),w=col?SUB(ADD(y,z),x):SUB(u,z);
 t->a=_mm256_fmadd_ps(x,x,t->a);t->b=_mm256_fmadd_ps(y,y,t->b);
 t->c=_mm256_fmadd_ps(z,z,t->c);t->u=_mm256_fmadd_ps(u,u,t->u);
 t->v=_mm256_fmadd_ps(v,v,t->v);t->w=_mm256_fmadd_ps(w,w,t->w);
}
INLINE int strong(test3 t,int row,float lim){
V s=ADD(t.a,t.b),h=_mm256_set1_ps(lim>2.2f?1.88f:lim>2?1.785f:lim>1.85f?1.65f:1.63f);
V u=NEGMA(h,s,t.u),v=NEGMA(h,ADD(t.a,t.c),t.v);
V w=NEGMA(_mm256_set1_ps(lim),ADD(s,t.c),t.w);
if(row){
V a=_mm256_hadd_ps(u,v),b=_mm256_hadd_ps(w,w),r=_mm256_hadd_ps(a,b);
__m128 m=_mm_add_ps(_mm256_castps256_ps128(r),_mm256_extractf128_ps(r,1));
return _mm_movemask_ps(_mm_cmpgt_ps(m,_mm_setzero_ps()));
}
return _mm256_movemask_ps(_mm256_cmp_ps(_mm256_max_ps(u,_mm256_max_ps(v,w)),ZERO,_CMP_GT_OQ));
}
INLINE int highrow(const float *a,int d,int phase,int count,float lim){
for(int p=0;p<3;p++){
test3 t={0};
for(int k=0;k<(p?count/2:count);k+=8){
int x=(phase+k*(d/count))&((p?d/2:d)-8);
if(p)x+=(x&-128)+(p-1)*128;
const float *u=a+x;
take3(LOAD(u+d*ORDER),LOAD(u+d*ORDER+d),LOAD(u),&t,0);
}
if(strong(t,1,p?(count==64?2.125f:2.375f):lim))return 1;
}
return 0;
}
INLINE int highcol(const float *b,int d,int phase,int count,float lim){
for(int p=0;p<3;p++){
test3 t={0};
for(int k=0;k<(p?count/2:count);k+=1){
int x=(phase+k*(d/count))&((p?d/2:d)-1);
if(p)x+=(x&-128)+(p-1)*128;
const float *u=b+x*ORDER;
take3(LOAD(u+d),LOAD(u),LOAD(u+d*ORDER+d),&t,1);
}
if(strong(t,0,p?(count==64?2.125f:2.375f):lim))return 1;
}
return 0;
}
HOT int growth(const float *a,const float *b){
for(int d=256;d<ORDER;d*=2)
for(int i=0;i<ORDER;i+=d*2)
for(int j=0;j<ORDER;j+=d*2){
const float *l=a+i*ORDER+j,*r=b+i*ORDER+j;
for(int t=0;t<d;t++){
const float *x=l+t*ORDER;
if(highrow(x,d,t*37,16,1.55f)&&highrow(x,d,t*37+13,64,1.875f))return 1;
}
for(int t=0;t<d;t+=8){
const float *y=r+t;
if(highcol(y,d,t*19,16,1.55f)&&highcol(y,d,t*19+7,64,1.875f))return 1;
}
}
return 0;
}
HOT int compatible(const float *a,const float *b,float *bound,float *cap){
 float u,v;if(!survey(a,&u)||!survey(b,&v))return 0;
 cap[0]=u*1.03125f;cap[1]=v*1.03125f;
*bound=.16f*ORDER*u*v;if(u>1.2f*v||v>1.2f*u)return 0;
/* Terry-Ding. Require a physical common-depth product near both peaks. */
for(int i=0;i<256;i++){
 int k=i*73&(ORDER-1);
 V p=VM(_mm256_set1_ps(a[i*ORDER+k]),LOAD(b+k*ORDER+(i*11&(ORDER-8))));
 V t=_mm256_and_ps(_mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff)),p);
 if(_mm256_movemask_ps(_mm256_cmp_ps(t,_mm256_set1_ps(.875f*u*v),_CMP_GT_OQ)))return 1;
}
return 0;
}
/* A 16-term FMA chain and exactly six pairwise folds give
 * at most 22 roundings per summand. For |a|,|b| <= s the usual
 * gamma_22 bound is 0.001344*s*s (finite normal arithmetic). */
AI void reduce_sixteen(const float *a,const V *panel,float *d,int height){
    V tree[6][12];
    for(int p=0;p<64;p++){
        V sums[12]={0};
        _Pragma("GCC unroll 16")
        for(int t=0;t<16;t++){
            const int k=16*p+t;
            const V left=panel[2*k],right=panel[2*k+1];
            _Pragma("GCC unroll 6")
            for(int r=0;r<height;r++){
                V x=_mm256_set1_ps(a[r*ORDER+k]);
                sums[2*r]=_mm256_fmadd_ps(left,x,sums[2*r]);
                sums[2*r+1]=_mm256_fmadd_ps(right,x,sums[2*r+1]);
            }
        }
        int level=0;
        for(int q=p;q&1;q>>=1){
            _Pragma("GCC unroll 12")
            for(int u=0;u<2*height;u++)
                sums[u]=ADD(tree[level][u],sums[u]);
            level++;
        }
        if(p==63){
            _Pragma("GCC unroll 12")
            for(int u=0;u<2*height;u++)STORE(d+(u/2)*ORDER+8*(u&1),sums[u]);
        }else{
            _Pragma("GCC unroll 12")
            for(int u=0;u<2*height;u++)tree[level][u]=sums[u];
        }
    }
}
HOT void direct(const float *restrict a,const float *restrict b,float *restrict c){
    _Alignas(64) V panel[ORDER*2];
    for(int j=0;j<ORDER;j+=16){
        _Pragma("GCC unroll 4")
        for(int k=0;k<ORDER;k++){
            panel[2*k]=LOAD(b+k*ORDER+j);
            panel[2*k+1]=LOAD(b+k*ORDER+j+8);
        }
        int i=0;
        for(;i+4<=ORDER;i+=4)
            reduce_sixteen(a+i*ORDER,panel,c+i*ORDER+j,4);

    }
}
#endif
void challenge_gemm(const float *A,const float *B,float *C,int m,int n,int k){
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
 if(m==ORDER && n==ORDER && k==ORDER){
  float bound=0;float cap[2];
  int ok=compatible(A,B,&bound,cap);
  if(ok>0 && !panel_risk(A,B)&&!growth(A,B)){
    for(int i=0;i<2;i++)wordpeak[i]=_mm256_setzero_si256();
    if(fuse1024(A,B,C,cap)&&!correlated(bound))return;
  }
  direct(A,B,C);return;
 }
#endif
 gemm_fallback(A,B,C,m,n,k);
}
