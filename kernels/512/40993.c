/* Terry-Ding MIT. For each of the seven inner P6 products use
 * four zero-start sums, add both correction terms at the first
 * pairwise join and bound either sign of each mixed prefix via the
 * squared energies of the paired sums and differences. Older
 * notes on seed placement apply to P1-P5 and P7. */
/* Terry-Ding, MIT. Carry the row term in groups 0 to 15 and
 * the column term in 16 to 31 as in our #40852, including the
 * add-only steps. We use four sums for all repeated leaves. The direct
 * pairs retain two independent halves. Prior credits follow. */
/* MIT Terry-Ding. Split every direct first pair, bias and four
 * interior products at depth 64. Scratch is private to a serial call. */
/* Terry-Ding MIT N512. Keep S1 from packed W22.
 * Bound every input of paired products in the packing pass.
 * For 16-term bins, check the weighted absolute products across all
 * 512 depths. Widen risky calls including subnormal inputs. */
/* Terry-Ding, MIT. Form the fourth panel from the rounded second one. */
/* Terry-Ding, MIT. Reduce the live inner panels and keep the S1
 * row projections with each packed operand. Compute W21 and W22 before
 * adding and preserve the scaled outer transform and whole-input tests.
 * Inspired by SohaibAli9 #37975 via CedarloopDataAI #39312 and
 * saatvik-viniak #38717 (MIT). Reimplemented on our two checked parents.
 */
/* Terry-Ding MIT. Single-quadrant endpoint with T1 parked in upper C
 * until completion of lower C22. Staged order after kamenlevi #30362
 * via Alerdd #33802 (MIT). Retain #35452's scaled correction tree,
 * all output checks, upper C scratch and the 4 MiB private arena.
 */
/* MIT. Terry-Ding. Check each depth phase twice. */
/* MIT. Terry-Ding on #35029. Redistribute reads across independent updates in each six-op window. */
/* MIT. Terry-Ding on #35029. Compare both complete in-pack peaks with the survey before paired products. */
/* Terry-Ding MIT. Check normalized S1-S3 and T1-T3 growth.
 * Related 256 S2 row work by Terry-Ding. */
/* MIT. Terry-Ding #33941. Complete packed B records in one traversal.
 * Related sweep order credited to kamenlevi, via Alerdd #33802.
 * Two exact unsigned peak chains and the original scaled operands. */
/* @Terry-Ding. N=512. Fuse the absolute peak of both A rows into the
 * correction scan to avoid rereading the initial 64 columns. In the
 * guarded path, apply the 256 schedule to two packed K panels, with
 * 16-term FMA groups, per-tile padded sums and a final merge. */
/* @Terry-Ding. A free part of C accommodates the seventh
 * packed B transform until the fourth product consumes it. This lets
 * every blocked product use the same hot loop. No input is changed. */
/* MIT. @Terry-Ding. Changes on #29522. Register closure of 128-by-32
 * panels in storage order, with write prefetch, correlation and full
 * scale checks. The original fallback is replaced here.
 * Packed multiply and upstream credits follow. */
/* Derived from autoprize entry #16797 by saatvik-viniak, MIT-licensed. */
/* tcb_dna: compact T31, stream A pairs and use 2 correction chains. */
/* tcb_dna: instructions of the ordinary 2x32 tiles reordered by an automatic search on Zen 3; arithmetic unchanged up to rounding order. */
/* tcb_dna: packed sums and products placed in memory so that packed A and packed B do not clash in the L1 cache. */
/* tcb_dna: the three 2x32 tile loops in other instruction orders and byte forms than in our #26395, reached from there by many small changes of the order; the last group of a tile merged with the change to the next tile (rolling tiles, as in SohaibAli9 #26133 and #26112 and saatvik-viniak #26208) */
/* The orders go back to the 2x32 leaves named below and to the tile loops of our N=2048 kernel, on #24440 by SohaibAli9 and #24976 by saatvik-viniak, MIT-licensed. */
/* tcb_dna: 2x32 leaves from entry #24930 by SohaibAli9; last combine fetches both lines of each product row. */
/* The leaves are taken from #24930 by SohaibAli9, on #23870 by tugay, #23933 by tcb_dna, #22567 by SohaibAli9 and #14386 by apullin (via saatvik-viniak), MIT-licensed. */
/* tcb_dna: third madvise call on our own buffer as in #27092 by Lexovian (on #26738 by doofzijing), MIT-licensed. */
/* tcb_dna: the packing of A fetches every source line once, leaves out the sums of the first row pair, which are never read, and reduces the others two at a time, from #27380 by doofzijing (on #27292 by SohaibAli9), MIT-licensed. */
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
/* Derived from autoprize entry #13562 by apullin; changes by saatvik-viniak: adopt c6a-s3 frame (sa_s312 x2, PFHD next-row, packed_sums_a 1st-loop x2, sa_tail x2); t31_impl g-loop unrolled x2; packed_sums_a 2nd-loop PF-ahead j+8; packed_t23 DOT7_GROUP asm loop unrolled x4 (a/j/i schedule preserved); sa_tail further unrolled to j+=256 with 8 independent p/q dot chains (pairwise final sum, load/store order unchanged) */
#include <stddef.h>
#include <stdint.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <sys/mman.h>
#endif
/* Subnormal conversion follows our earlier N8 readpair code. */
static inline unsigned g4_bits(const float *p){
 unsigned u;__builtin_memcpy(&u,p,4);return u;
}
static inline double g4_read(const float *p){
 unsigned u=g4_bits(p),v=u&0x7fffffffu;
 if(v>=0x800000u)return *p;
 return ((u>>31)?-(double)v:(double)v)*0x1p-149;
}
static __attribute__((noinline,optimize("O3,no-associative-math"))) void g4_fallback(
 const float *A,const float *B,float *C,int M,int N,int K){
 if(M<=0||N<=0)return;
 if(K<=0){__builtin_memset(C,0,(size_t)M*N*4);return;}
 if(M==512&&N==512&&K==512){
  _Alignas(64) double panel[512][8];
  for(int j=0;j<512;j+=8){
   for(int k=0;k<512;k++)for(int t=0;t<8;t++)panel[k][t]=g4_read(B+k*512+j+t);
   for(int i=0;i<512;i+=4){
    double q[4][8]={{0}};
    for(int k=0;k<512;k++)for(int r=0;r<4;r++){
     double a=g4_read(A+(i+r)*512+k);
     for(int t=0;t<8;t++)q[r][t]+=a*panel[k][t];
    }
    for(int r=0;r<4;r++)for(int t=0;t<8;t++)C[(i+r)*512+j+t]=(float)q[r][t];
   }
  }
  return;
 }
 for(int i=0;i<M;i++)for(int j=0;j<N;j++){
  double x=0;
  for(int k=0;k<K;k++)x+=g4_read(A+(size_t)i*K+k)*g4_read(B+(size_t)k*N+j);
  C[(size_t)i*N+j]=(float)x;
 }
}
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
#define H 128
#define PAD_STRIDE 32
#define CP(k) ((k)*4272)
#define DN CP(8)
#define RT CP(4)
_Static_assert(RT * sizeof(float) == 68352, "U3 displacement");
#define CIDX(i,j) (((i)/128)*DN + ((i)%128)*PAD_STRIDE + CP((j)/32))
#define PBUF 69136
_Static_assert(2*DN <= PBUF, "C panel guard");
#define BUF __attribute__((aligned(64)))
typedef __m256 V;
enum { Q_P=2, QA0=6, QA1=5, QA2=10, QA3=8, QA4=3, QA5=11, QA6=7, QB0=1, QB1=0, QB2=9, QB3=4, QB4=12, QB5=13 };
static union {
struct {
float Y[H / 32][4240] BUF;
float Bp[H * 32 + 112] BUF;
float xi[H + 8] BUF;
float ne_buf[32] BUF;
float ny[H / 32][32] BUF;
float gap_As2[1024] BUF;
float A_str2[H * H + 64] BUF;
float gap_q[8192] BUF;
float q[14][PBUF];
float gap_s22[8192] BUF;
float saved22[4][4240] BUF;
float x1[7][H + 16] BUF;
float x2[H+8] BUF, x4[H+8] BUF, x3[H+8] BUF, x7[H+8] BUF;
} s;
char _hp[4194304];
} POOL4M __attribute__((aligned(2097152)));
#define POOL   (POOL4M.s)
#define xi     (POOL4M.s.xi)
#define ne_buf (POOL4M.s.ne_buf)
#define ny     (POOL4M.s.ny)
#define Bp     (POOL4M.s.Bp)
#define Y      (POOL4M.s.Y)
#define A_str2 (POOL4M.s.A_str2)

static V td512_mid[12] __attribute__((aligned(64),used));
#define MX(R,O) "vmovaps %%ymm" #R ",td512_mid+" #O "(%%rip)\n\tvxorps %%xmm" #R ",%%xmm" #R ",%%xmm" #R "\n\t"
#define MY(R,O) "vaddps td512_mid+" #O "(%%rip),%%ymm" #R ",%%ymm" #R "\n\t"
#define MX8(X) X(0,0)X(1,32)X(2,64)X(3,96)X(4,128)X(5,160)X(6,192)X(7,224)
#define MX10(X) MX8(X) X(8,256)X(9,288)
#define MX12(X) MX10(X) X(10,320)X(11,352)
#define HMOVE(d,a) "vmovaps %ymm" #a ",%ymm" #d "\n"
#define HROW X(4,0)X(5,4)"vxorps %xmm6,%xmm6,%xmm6\n"U(8,6,4)U(12,6,5)HMOVE(9,8)HMOVE(13,12)HMOVE(10,8)HMOVE(14,12)HMOVE(11,8)HMOVE(15,12)
#define HCOLUMN N(8,0)N(9,32)N(10,64)N(11,96)HMOVE(12,8)HMOVE(13,9)HMOVE(14,10)HMOVE(15,11)
#define MXALL(M) M(8,0)M(9,32)M(10,64)M(11,96)M(12,128)M(13,160)M(14,192)M(15,224)
#define MK(R,O) "vmovaps %ymm" #R ",td512_mid+" #O "(%rip)\n"
#define MJ(R,O) "vaddps td512_mid+" #O "(%rip),%ymm" #R ",%ymm" #R "\n"
#define MH "cmp $4,%eax\njne 2b\n" MXALL(MK) HCOLUMN
static V td512_q[8] __attribute__((aligned(64),used));
#define QK(R,O) "vmovaps %ymm" #R ",td512_q+" #O "(%rip)\nvxorps %xmm" #R ",%xmm" #R ",%xmm" #R "\n"
#define QJ(R,O) "vaddps td512_q+" #O "(%rip),%ymm" #R ",%ymm" #R "\n"
#define QH "test $1,%eax\njne 2b\ncmp $4,%eax\nje 61f\n" MXALL(QK) "jmp 2b\n61:\n" MXALL(QJ) MXALL(MK) HCOLUMN
#define QCLR(R,O) "vxorps %xmm" #R ",%xmm" #R ",%xmm" #R "\n"
#define QPAIR(R,C,O) N(6,O)U(R,R,4)U(C,C,5)A(R,R,6)A(C,C,6)
#define QSIGN X(4,0)X(5,4)QPAIR(8,12,0)QPAIR(9,13,32)QPAIR(10,14,64)QPAIR(11,15,96)
#define QP6 "test $1,%eax\njne 2b\ncmp $4,%eax\nje 61f\n" MXALL(QK) "jmp 2b\n61:\n" MXALL(QJ) QSIGN MXALL(MK) MXALL(QCLR)
#define QLAST(R,O) QJ(R,O) MJ(R,O)
#define PK_ACC(R,O) "vaddps " #O "(%[out]), %%ymm" #R ", %%ymm" #R "\n\t"
#define T5_ROWS(A,Y0,Y1) \
"vbroadcastss " #A "(%[ap]), %%ymm12\n\t" \
"vbroadcastss 32+" #A "(%[ap]), %%ymm13\n\t" \
"vmovaps " Y0 ", %%ymm14\n\t" "vmovaps " Y1 ", %%ymm15\n\t" \
"vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" \
"vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" \
"vfmadd231ps %%ymm14, %%ymm13, %%ymm2\n\t" \
"vfmadd231ps %%ymm15, %%ymm13, %%ymm3\n\t"
#define T5_STD(A,O) \
T5_ROWS(A,#O "(%[xs])","32+" #O "(%[xs])") \
"vmovaps " #O "(%[ys]), %%ymm8\n\t" "vmovaps 32+" #O "(%[ys]), %%ymm9\n\t" \
"vsubps %%ymm8, %%ymm14, %%ymm10\n\t" "vsubps %%ymm9, %%ymm15, %%ymm11\n\t" \
"vmovaps %%ymm10, " #O "(%[ys])\n\t" "vmovaps %%ymm11, 32+" #O "(%[ys])\n\t"
static __attribute__((noinline,hot,aligned(64))) void first_panel_dual(
float *out, float *panel, float *py, float *bias, const float *a) {
_Pragma("GCC unroll 1")
for (int h=0; h<32; h+=16) {
const float *ap=a, *xp=panel+32+4*h, *xs=panel+h;
float *yp=py+32+4*h, *ys=py+h;
uint64_t gc=8;
__asm__ __volatile__(
"vxorps %%xmm1, %%xmm1, %%xmm1\n\t" "vxorps %%xmm0, %%xmm0, %%xmm0\n\t"
"vxorps %%xmm2, %%xmm2, %%xmm2\n\t" "vxorps %%xmm3, %%xmm3, %%xmm3\n\t"
"vxorps %%xmm5, %%xmm5, %%xmm5\n\t" "vxorps %%xmm4, %%xmm4, %%xmm4\n\t"
"vxorps %%xmm7, %%xmm7, %%xmm7\n\t" "vxorps %%xmm6, %%xmm6, %%xmm6\n\t"
".p2align 5\n\t1:\n\t"
T5_ROWS(64,"0(%[xp])","64(%[xp])")
"vmovaps 0(%[yp]), %%ymm8\n\t" "vmovaps 64(%[yp]), %%ymm9\n\t"
"vsubps %%ymm8, %%ymm14, %%ymm10\n\t" "vsubps %%ymm9, %%ymm15, %%ymm11\n\t"
"vmovaps %%ymm10, 0(%[yp])\n\t" "vmovaps %%ymm11, 64(%[yp])\n\t"
"vmovaps %%ymm14, %%ymm8\n\t" "vmovaps %%ymm15, %%ymm9\n\t"
T5_ROWS(68,"32(%[xp])","96(%[xp])")
"vmovaps 32(%[yp]), %%ymm12\n\t" "vmovaps 96(%[yp]), %%ymm13\n\t"
"vfnmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
"vfnmadd231ps %%ymm9, %%ymm15, %%ymm5\n\t"
"vsubps %%ymm12, %%ymm14, %%ymm12\n\t" "vsubps %%ymm13, %%ymm15, %%ymm13\n\t"
"vfnmadd231ps %%ymm10, %%ymm12, %%ymm6\n\t"
"vfnmadd231ps %%ymm11, %%ymm13, %%ymm7\n\t"
"vmovaps %%ymm12, 32(%[yp])\n\t" "vmovaps %%ymm13, 96(%[yp])\n\t"
T5_STD(0,0) T5_STD(4,256)
"addq $512, %[xp]\n\t" "addq $512, %[yp]\n\t"
"addq $512, %[xs]\n\t" "addq $512, %[ys]\n\t"
"addq $8, %[ap]\n\t" "testb $32, %b[ap]\n\t" "jz 1b\n\t" "addq $96, %[ap]\n\t" "decl %k[gc]\n\tje 5f\n\tcmpl $4,%k[gc]\n\tjne 1b\n\t" MX8(MX) "jmp 1b\n\t5:\n\t" MX8(MY)
PK_ACC(0,0) PK_ACC(1,32) PK_ACC(2,128) PK_ACC(3,160)
"vmovaps %%ymm4, 0(%[xs])\n\t" "vmovaps %%ymm5, 32(%[xs])\n\t"
"vmovaps %%ymm6, 0(%[bias])\n\t" "vmovaps %%ymm7, 32(%[bias])\n\t"
"vmovaps %%ymm0, 0(%[out])\n\t" "vmovaps %%ymm1, 32(%[out])\n\t"
"vmovaps %%ymm2, 128(%[out])\n\t" "vmovaps %%ymm3, 160(%[out])\n\t"
: [xp]"+&r"(xp),[xs]"+&r"(xs),[yp]"+&r"(yp),[ys]"+&r"(ys),[ap]"+&r"(ap),[gc]"+&r"(gc)
: [out]"r"(out+h),[bias]"r"(bias+h)
: "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
"ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory");
}
}
#undef T5_ROWS
#undef T5_STD
#define PK_SEC(O,X,D,R) PK_RAW1(O,X,D,R) PK_ST(O,X,D,R)
#define PK_RAW1(O,X,D,R) "vmovups " #O "(%[" #X "],%[step]), %%ymm" #R "\n\t"
#define PK_RAW(O,X,D,R) \
"vmovups " #O "(%[" #X "]), %%ymm" #R "\n\t"
#define PK_ST(O,X,D,R) \
"vmovaps %%ymm" #R ", " #D "(%[d])\n\t"
#define PK_COPY(O,X,D,R) PK_RAW(O,X,D,R) PK_ST(O,X,D,R)
#define PK_NOTHING(D,R)
#define Z0
#define PK_PANEL(O,X,D,R) "vmovaps " #D "(%[d]), %%ymm" #R "\n\t"
#define PK_RAW_STEP \
"leaq (%[xp],%[step],2), %[xp]\n\t" \
"leaq (%[xs],%[step],2), %[xs]\n\t"
#define PK_FIRST(NAME,LD,ODD,POST,YSTEP,YETA,AC) \
static __attribute__((noinline, hot, aligned(64))) void NAME(float *out, const float *src, int ld, const float *ap, \
float *dst, float *bias, float *ydst, float *ybias) { \
const float *xp=src, *xs=src+64*ld; \
float *d=dst+32, *y=ydst?ydst+32:NULL; \
unsigned long gc=8; \
__asm__ __volatile__( \
"vxorps %%xmm0, %%xmm0, %%xmm0\n\t" \
"vxorps %%xmm1, %%xmm1, %%xmm1\n\t" \
"vxorps %%xmm2, %%xmm2, %%xmm2\n\t" \
"vxorps %%xmm3, %%xmm3, %%xmm3\n\t" \
"vxorps %%xmm4, %%xmm4, %%xmm4\n\t" \
"vxorps %%xmm5, %%xmm5, %%xmm5\n\t" \
"vxorps %%xmm6, %%xmm6, %%xmm6\n\t" \
"vxorps %%xmm7, %%xmm7, %%xmm7\n\t" \
"vxorps %%xmm8, %%xmm8, %%xmm8\n\t" \
"vxorps %%xmm9, %%xmm9, %%xmm9\n\t" \
"vxorps %%xmm10, %%xmm10, %%xmm10\n\t" \
"vxorps %%xmm11, %%xmm11, %%xmm11\n\t" \
".p2align 5\n\t" \
"1:\n\t" \
"vbroadcastss 64(%[ap]), %%ymm12\n\t" \
"vbroadcastss 96(%[ap]), %%ymm13\n\t" \
LD(0,xp,0,14) \
LD(32,xp,64,15) \
"vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" \
"vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t" \
POST(0,14) \
"vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" \
"vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t" \
POST(64,15) \
LD(64,xp,256,14) \
LD(96,xp,320,15) \
"vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" \
"vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t" \
POST(256,14) \
"vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" \
"vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t" \
POST(320,15) \
"vbroadcastss 0(%[ap]), %%ymm12\n\t" \
"vbroadcastss 32(%[ap]), %%ymm13\n\t" \
LD(0,xs,-128,14) \
LD(32,xs,-96,15) \
"vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" \
"vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t" \
POST(-128,14) \
"vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" \
"vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t" \
POST(-96,15) \
LD(64,xs,-64,14) \
LD(96,xs,-32,15) \
"vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" \
"vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t" \
POST(-64,14) \
"vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" \
"vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t" \
POST(-32,15) \
"vbroadcastss 68(%[ap]), %%ymm12\n\t" \
"vbroadcastss 100(%[ap]), %%ymm13\n\t" \
ODD(0,xp,32,14) \
ODD(32,xp,96,15) \
"vfnmadd231ps 0(%[d]), %%ymm14, %%ymm8\n\t" \
"vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" \
"vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t" \
POST(32,14) \
"vfnmadd231ps 64(%[d]), %%ymm15, %%ymm9\n\t" \
"vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" \
"vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t" \
POST(96,15) \
ODD(64,xp,288,14) \
ODD(96,xp,352,15) \
"vfnmadd231ps 256(%[d]), %%ymm14, %%ymm10\n\t" \
"vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" \
"vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t" \
POST(288,14) \
"vfnmadd231ps 320(%[d]), %%ymm15, %%ymm11\n\t" \
"vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" \
"vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t" \
POST(352,15) \
"vbroadcastss 4(%[ap]), %%ymm12\n\t" \
"vbroadcastss 36(%[ap]), %%ymm13\n\t" \
ODD(0,xs,128,14) \
ODD(32,xs,160,15) \
"vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" \
"vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t" \
POST(128,14) \
"vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" \
"vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t" \
POST(160,15) \
ODD(64,xs,192,14) \
ODD(96,xs,224,15) \
"vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" \
"vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t" \
POST(192,14) \
"vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" \
"vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t" \
POST(224,15) \
"addq $512, %[d]\n\t" \
YSTEP \
"addq $8, %[ap]\n\t" \
"testb $32, %b[ap]\n\t" "jz 1b\n\t" "addq $96, %[ap]\n\t" "decl %k[gc]\n\tje 5f\n\tcmpl $4,%k[gc]\n\tjne 1b\n\t" MX12(MX) "jmp 1b\n\t5:\n\t" MX12(MY) \
"vmovaps %%ymm8, 0(%[bias])\n\t" \
"vmovaps %%ymm9, 32(%[bias])\n\t" \
"vmovaps %%ymm10, 64(%[bias])\n\t" \
"vmovaps %%ymm11, 96(%[bias])\n\t" \
AC(0,0) "vmovaps %%ymm0, 0(%[out])\n\t" \
AC(1,32) "vmovaps %%ymm1, 32(%[out])\n\t" \
AC(2,64) "vmovaps %%ymm2, 64(%[out])\n\t" \
AC(3,96) "vmovaps %%ymm3, 96(%[out])\n\t" \
AC(4,128) "vmovaps %%ymm4, 128(%[out])\n\t" \
AC(5,160) "vmovaps %%ymm5, 160(%[out])\n\t" \
AC(6,192) "vmovaps %%ymm6, 192(%[out])\n\t" \
AC(7,224) "vmovaps %%ymm7, 224(%[out])\n\t" \
YETA \
: [xp]"+&r"(xp),[xs]"+&r"(xs),[ap]"+&r"(ap),[d]"+&r"(d),[y]"+&r"(y),[gc]"+&r"(gc) \
: [out]"r"(out),[bias]"r"(bias),[ybias]"r"(ybias),[step]"r"((ptrdiff_t)ld*4) \
: "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7", \
"ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"); \
}
PK_FIRST(first_panel,PK_PANEL,PK_PANEL,PK_NOTHING,"","",PK_NOTHING)
#undef PK_FIRST
#define L(d,o) "vmovaps " #o "(%rdi),%ymm" #d "\n"
#define N(d,o) "vmovaps " #o "(%rsi),%ymm" #d "\n"
#define G(d,o) "vmovaps " #o "(%r10),%ymm" #d "\n"
#define K(d,o) "vbroadcastss " #o "(%rcx),%ymm" #d "\n"
#define X(d,o) "vbroadcastss " #o "(%r8),%ymm" #d "\n"
#define A(d,a,b) "vaddps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
#define U(d,a,b) "vsubps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
#define F(d,a,b) "vfmadd231ps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
#define P(d,o) "vaddps " #o "(%rdx),%ymm" #d ",%ymm" #d "\n"
#define Q(d,o) "vaddps " #o "(%r10),%ymm" #d ",%ymm" #d "\n"
#define S(d,o) "vmovaps %ymm" #d "," #o "(%rdx)\n"
#define T(d,o) "vmovaps %ymm" #d "," #o "(%r10)\n"
#define R(r,o) "leaq " #o "(%" #r "),%" #r "\n"
#define A3(d,a,b) "{vex3} vaddps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
#define Kd(d,o) "{disp32} vbroadcastss " #o "(%rcx),%ymm" #d "\n"
#define L3(d,o) "{vex3} vmovaps " #o "(%rdi),%ymm" #d "\n"
#define Lb(d,o) "{vex3} {disp32} vmovaps " #o "(%rdi),%ymm" #d "\n"
#define Ld(d,o) "{disp32} vmovaps " #o "(%rdi),%ymm" #d "\n"
#define N3(d,o) "{vex3} vmovaps " #o "(%rsi),%ymm" #d "\n"
#define Nb(d,o) "{vex3} {disp32} vmovaps " #o "(%rsi),%ymm" #d "\n"
#define Nd(d,o) "{disp32} vmovaps " #o "(%rsi),%ymm" #d "\n"
#define P3(d,o) "{vex3} vaddps " #o "(%rdx),%ymm" #d ",%ymm" #d "\n"
#define Pb(d,o) "{vex3} {disp32} vaddps " #o "(%rdx),%ymm" #d ",%ymm" #d "\n"
#define Pd(d,o) "{disp32} vaddps " #o "(%rdx),%ymm" #d ",%ymm" #d "\n"
#define Qd(d,o) "{disp32} vaddps " #o "(%r10),%ymm" #d ",%ymm" #d "\n"
#define S3(d,o) "{vex3} vmovaps %ymm" #d "," #o "(%rdx)\n"
#define Sb(d,o) "{vex3} {disp32} vmovaps %ymm" #d "," #o "(%rdx)\n"
#define Sd(d,o) "{disp32} vmovaps %ymm" #d "," #o "(%rdx)\n"
#define Td(d,o) "{disp32} vmovaps %ymm" #d "," #o "(%r10)\n"
#define U3(d,a,b) "{vex3} vsubps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
#define Xd(d,o) "{disp32} vbroadcastss " #o "(%r8),%ymm" #d "\n"
#define Gs(V,W,Y) \
L3(4,V-192)L(5,V-160)A(6,3,5)A3(7,2,4)F(8,7,6)A(5,0,5)L3(6,V-128)L(7,V-96)A(4,1,4)F(12,4,5)A(4,2,6)A(5,3,7)F(9,4,5)L3(4,V-256)K(5,W+32)A3(6,1,6) \
A(7,0,7)F(13,6,7)Kd(6,W+0)F(14,5,4)F(10,6,4)L(4,V-224)F(15,5,4)F(11,6,4)L3(4,V-320)F(8,6,4)F(12,5,4)L3(4,V-288)F(13,5,4)F(9,6,4)L(4,V+64)Ld(5,V+96) \
A(6,0,5)A(5,3,5)A(7,2,4)A(4,1,4)F(14,4,6)L(4,V+128)L(6,V+160)A(2,2,4)A(3,3,6)A3(0,0,6)Ld(6,V-32)A3(1,1,4)Kd(4,W+4)F(10,7,5)K(5,W+36)F(15,1,0) \
F(11,2,3)L3(3,V+32)L(1,V-64)F(12,5,1)L(7,V+0)F(8,4,1)F(9,4,6)K(0,Y+96)F(13,5,6)K(1,Y+100)F(10,4,7)K(2,Y+68)F(14,5,7)F(15,5,3)F(11,4,3)Kd(3,Y+64)
#define Ga(V,W,Y) \
L3(4,V-192)L3(5,V-160)A(6,1,4)A(7,0,5)A(5,2,5)A(4,3,4)F(8,4,7)L(4,V-128)F(12,6,5)Lb(5,V-96)A3(6,0,5)A3(7,3,4)F(9,7,6)K(6,W+0)A3(5,2,5)K(7,W+32) \
A(4,1,4)F(13,4,5)L(4,V-256)F(14,7,4)F(10,6,4)L3(4,V-224)F(15,7,4)F(11,6,4)L3(4,V-288)L(5,V-320)F(8,6,5)F(12,7,5)F(13,7,4)F(9,6,4)Lb(4,V+96)L(6,V+64) \
A3(5,2,4)A3(4,0,4)A(7,3,6)A(6,1,6)F(10,7,4)L3(4,V+160)F(14,6,5)L(5,V+128)A3(3,3,5)K(6,W+36)A(0,0,4)Lb(7,V-64)A3(2,2,4)A(1,1,5)F(11,3,0)K(3,W+4) \
K(0,Y+64)F(15,1,2)Lb(1,V-32)F(9,3,1)F(8,3,7)L(4,V+32)Ld(5,V+0)F(12,6,7)F(13,6,1)K(1,Y+100)F(10,3,5)K(2,Y+96)F(14,6,5)F(11,3,4)K(3,Y+68)F(15,6,4)
#define Gz(V,W,Y) \
L3(4,V-192)L3(5,V-160)A3(6,3,4)A(4,0,4)A(7,1,5)A(5,2,5)F(12,4,7)Lb(4,V-128)Lb(7,V-96)F(8,6,5)A(5,3,4)A(6,2,7)F(9,5,6)K(5,W+32)K(6,W+0)A3(4,0,4) \
A3(7,1,7)F(13,4,7)L(4,V-256)F(14,5,4)F(10,6,4)L(4,V-224)F(15,5,4)F(11,6,4)L(4,V-288)L3(7,V-320)F(8,6,7)F(12,5,7)F(13,5,4)F(9,6,4)L(4,V+96)L(5,V+64) \
A3(6,1,4)A(4,2,4)A(7,0,5)A(5,3,5)F(14,7,6)L(6,V+160)L(7,V+128)F(10,5,4)A(4,0,7)L3(5,V-64)A3(3,3,7)K(0,Y+100)A(1,1,6)A3(2,2,6)F(15,4,1)K(4,W+36) \
Kd(6,W+4)F(11,3,2)L(2,V-32)F(9,6,2)F(8,6,5)L3(3,V+0)F(13,4,2)L(2,V+32)F(15,4,2)K(1,Y+96)F(11,6,2)K(2,Y+64)F(12,4,5)F(10,6,3)F(14,4,3)K(3,Y+68)

_Static_assert(PBUF==69136 && QA5-QA2==1,"U2 to P5");
#define ST_IN "mov 8(%rsp),%r11\npush %rbx\nmov 24(%rsp),%rbx\n"
#define ST_BEG "vpcmpeqd %ymm6,%ymm6,%ymm6\nvpsrld $1,%ymm6,%ymm6\nvmovdqa pmax4(%rip),%ymm7\nvpxor %xmm5,%xmm5,%xmm5\n"
#define ST_END "vpmaxud %ymm5,%ymm7,%ymm7\nvmovdqa %ymm7,pmax4(%rip)\n"
#define ST_ACC(d,x,o) "vaddps " #o "(%r11),%ymm" #x ",%ymm" #d "\n"
#define ST_KEEP(d,s,r) "vmovaps %ymm" #d "," #s #r "\n"
#define ST_OUT(d,c,t) "vmovups %ymm" #d "," #c "(%rbx)\nvandps %ymm6,%ymm" #d ",%ymm" #d "\nvpmaxud %ymm" #d ",%ymm" #t ",%ymm" #t "\n"
#define ST1(d,o,s,r,c,t) ST_ACC(0,d,o) ST_KEEP(0,s,r)
#define ST2(d,o,s,r,c,t) ST_KEEP(d,s,r) ST_ACC(0,d,o) ST_OUT(0,c,t)
#define ST3(d,o,s,r,c,t) ST_ACC(1,d,-276544+o) ST_ACC(0,d,o) A(0,1,0) ST_OUT(0,c,t)
#define ST4(d,o,s,r,c,t) "vmovaps " #o "(%r11),%ymm1\n" A(0,d,d) U(0,1,0) ST_OUT(0,c,t)
#define ST5(d,o,s,r,c,t) ST_ACC(0,d,o) ST_OUT(0,c,t)
#define ST_U(n,o) G(0,68352+o) A(4,0,n) Q(n,o) S(4,68352+o) T(n,o) A(0,0,n)
#define ST_SEED 
#define ST_NEXT "add $-14336,%rdi\nadd $128,%rcx\nadd $8,%r8\nadd $256,%rdx\nadd $256,%r11\nadd $4096,%rbx\n"
#define ST_DONE "decl %r9d\njne 1b\npop %rbx\nret\n"
#define ST_BODY(ID,FX,IB,IE) ".p2align 7\nst_add" #ID ":\n" \
ST_IN "add $320,%rdi\n"".byte 0xe9\n.long 1f-.-4\n.fill 101,1,0xcc\n1:\n" HROW "movl $8,%eax\n"K(0,64)K(1,100)K(2,96)K(3,68)"2:\n" \
Ga(0,0,8)Ga(512,8,16)Ga(1024,16,24)"decl %eax\nje 3f\n"Ga(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n" QH "jmp 2b\n.fill 12,1,0x90\n3:\n" \
L3(4,1344)L3(5,1376)A3(6,1,4)A3(7,3,4)A(4,2,5)F(12,6,4)L3(4,1408)L3(6,1440)"prefetcht0 256(%rdx)\n"A(5,0,5)"prefetcht0 384(%rdx)\n"F(8,7,5)A(5,1,4) \
A3(7,2,6)A3(4,3,4)F(13,5,7)L(5,1312)Pb(8,0)A(7,0,6)Kd(6,24)F(9,4,7)L(4,1280)F(11,6,5)F(10,6,4)Kd(7,56)F(14,7,4)L3(4,1248)F(15,7,5)L(5,1216)F(9,6,4) \
F(8,6,5)L(6,1632)F(12,7,5)A(5,0,6)A3(6,2,6)F(13,7,4)L3(4,1600)"prefetcht0 320(%rdx)\n"A(7,3,4)F(10,7,5)A3(5,1,4)F(14,5,6)L(7,1664)L3(4,1696)A(5,1,7) \
A3(6,3,7)L(1,1504)P3(12,128)A(3,2,4)P(13,160)K(7,60)A3(2,0,4)L(0,1472)F(12,7,0)QLAST(12,128)Kd(4,28)F(8,4,0)QLAST(8,0)L3(0,1568)P(14,192)F(15,5,3)F(11,4,0)P(10,64)Pd(9,32)F(9,4,1)QLAST(9,32)F(13,7,1)QLAST(13,160)F(15,7,0)QLAST(15,224)F(11,6,2)QLAST(11,96)L(2,1536) \
"prefetcht0 448(%rdx)\n"F(10,4,2)QLAST(10,64)F(14,7,2)QLAST(14,192)P(15,224)P3(11,96) IB \
FX(8,0,0,(%rdx),0,5) \
FX(9,32,32,(%rdx),32,7) \
FX(10,64,64,(%rdx),64,5) \
FX(11,96,96,(%rdx),96,7) \
FX(12,128,128,(%rdx),2048,5) \
FX(13,160,160,(%rdx),2080,7) \
FX(14,192,192,(%rdx),2112,5) \
FX(15,224,224,(%rdx),2144,7) \
IE ST_SEED ST_NEXT ST_DONE \
".p2align 7\nst_u3" #ID ":\n" \
ST_IN "add $320,%rdi\n" \
"lea 136704(%rdx),%r10\n"".byte 0xe9\n.long 1f-.-4\n.fill 2,1,0xcc\n1:\n" MXALL(QCLR) "movl $8,%eax\n"K(0,100)K(1,96)K(2,64)K(3,68)"2:\n" \
Gz(0,0,8)Gz(512,8,16)Gz(1024,16,24)"decl %eax\nje 3f\n"Gz(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n" QP6 "jmp 2b\n.fill 2,1,0x90\n3:\n" \
"prefetchw 68608(%rdx)\n"L3(4,1344)A(5,3,4)L3(6,1376)A3(7,1,6)A3(6,2,6)A(4,0,4)F(8,5,6)F(12,4,7)L3(5,1440)L(6,1408)A(4,0,6)A(7,3,6)A(6,2,5)F(9,7,6) \
L3(6,1280)Kd(7,24)A(5,1,5)F(13,4,5)L3(4,1216)F(10,7,6)K(5,56)F(14,5,6)F(8,7,4)F(12,5,4)L3(6,1312)L(4,1248)"prefetcht0 68672(%r10)\n"F(15,5,6)F(11,7,6) \
L3(6,1632)F(13,5,4)A3(5,2,6)F(9,7,4)L3(4,1600)A3(7,3,4)A(6,1,6)F(10,7,5)A(5,0,4)L3(7,1696)K(4,60)F(14,5,6)K(5,28)A3(6,2,7)A(2,1,7)L3(1,1664)L(7,1504) \
A(3,3,1)F(11,3,6)"prefetcht0 68800(%r10)\n"L3(3,1536)L3(6,1472)F(8,5,6)QLAST(8,0)A3(0,0,1)F(15,0,2)L3(1,1568)F(11,5,1)QLAST(11,96)F(14,4,3)QLAST(14,192)F(9,5,7)QLAST(9,32)Pd(8,0)F(13,4,7)QLAST(13,160)F(12,4,6)QLAST(12,128) \
F(10,5,3)QLAST(10,64)F(15,4,1)QLAST(15,224)P(12,128)Pb(9,32)P(13,160)P(11,96)P(10,64)P(15,224)P3(14,192) IB \
ST_U(8,0) FX(0,0,68352,(%r10),0,5) \
ST_U(9,32) FX(0,32,68384,(%r10),32,7) \
ST_U(10,64) FX(0,64,68416,(%r10),64,5) \
ST_U(11,96) FX(0,96,68448,(%r10),96,7) \
ST_U(12,128) FX(0,128,68480,(%r10),2048,5) \
ST_U(13,160) FX(0,160,68512,(%r10),2080,7) \
ST_U(14,192) FX(0,192,68544,(%r10),2112,5) \
ST_U(15,224) FX(0,224,68576,(%r10),2144,7) \
IE ST_SEED ST_NEXT "add $256,%r10\n" ST_DONE
__asm__(".text\n"
".p2align 7\np128_store:\n"
"add $320,%rdi\n"".byte 0xe9\n.long 1f-.-4\n.fill 79,1,0xcc\n1:\n" HROW "movl $8,%eax\n"K(0,96)K(1,100)K(2,68)Kd(3,64)"2:\n"
Gs(0,0,8)Gs(512,8,16)Gs(1024,16,24)"decl %eax\nje 3f\n"Gs(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n" QH "jmp 2b\n.fill 10,1,0x90\n3:\n"
L(4,1344)A3(5,2,4)L(6,1376)A(7,1,4)A(4,0,6)A(6,3,6)F(8,5,6)F(12,7,4)L(5,1408)A3(6,2,5)A(4,1,5)L3(7,1440)A3(5,0,7)F(13,4,5)Kd(4,24)A3(5,3,7)F(9,6,5)
L(7,1312)L(5,1280)Kd(6,56)F(10,4,5)F(14,6,5)"prefetcht0 320(%rdx)\n"F(15,6,7)L(5,1216)F(12,6,5)F(11,4,7)L(7,1248)F(13,6,7)F(9,4,7)L(6,1632)L(7,1600)
F(8,4,5)A(4,0,6)A3(5,2,7)A(6,3,6)F(10,5,6)A(5,1,7)L3(6,1696)L(7,1568)F(14,5,4)"prefetcht0 384(%rdx)\n"L3(4,1664)A3(5,3,6)A3(3,2,4)Kd(2,60)A3(0,0,6)
K(6,28)F(11,6,7)F(11,3,5)QLAST(11,96)F(15,2,7)L3(3,1472)L3(5,1504)F(8,6,3)QLAST(8,0)A3(7,1,4)Sb(11,96)L3(1,1536)F(14,2,1)QLAST(14,192)F(9,6,5)QLAST(9,32)S(14,192)F(12,2,3)QLAST(12,128)S(12,128)
F(10,6,1)QLAST(10,64)Sd(8,0)F(13,2,5)QLAST(13,160)S3(9,32)F(15,7,0)QLAST(15,224)S(10,64)S(13,160)
S(15,224)"add $-14336,%rdi\n""add $128,%rcx\n""add $8,%r8\n""add $256,%rdx\n""decl %r9d\njne 1b\nret\n"
".p2align 7\np128_add:\n"
"add $320,%rdi\n"".byte 0xe9\n.long 1f-.-4\n.fill 112,1,0xcc\n1:\n" HROW "movl $8,%eax\n"K(0,64)K(1,100)K(2,96)K(3,68)"2:\n"
Ga(0,0,8)Ga(512,8,16)Ga(1024,16,24)"decl %eax\nje 3f\n"Ga(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n" QH "jmp 2b\n.fill 12,1,0x90\n3:\n"
L3(4,1344)L3(5,1376)A3(6,1,4)A3(7,3,4)A(4,2,5)F(12,6,4)L3(4,1408)L3(6,1440)"prefetcht0 256(%rdx)\n"A(5,0,5)"prefetcht0 384(%rdx)\n"F(8,7,5)A(5,1,4)
A3(7,2,6)A3(4,3,4)F(13,5,7)L(5,1312)Pb(8,0)A(7,0,6)Kd(6,24)F(9,4,7)L(4,1280)F(11,6,5)F(10,6,4)Kd(7,56)F(14,7,4)L3(4,1248)F(15,7,5)L(5,1216)F(9,6,4)
F(8,6,5)L(6,1632)F(12,7,5)A(5,0,6)A3(6,2,6)F(13,7,4)L3(4,1600)"prefetcht0 320(%rdx)\n"A(7,3,4)F(10,7,5)A3(5,1,4)F(14,5,6)L(7,1664)L3(4,1696)A(5,1,7)
A3(6,3,7)L(1,1504)P3(12,128)A(3,2,4)P(13,160)K(7,60)A3(2,0,4)L(0,1472)F(12,7,0)QLAST(12,128)Kd(4,28)F(8,4,0)QLAST(8,0)L3(0,1568)P(14,192)F(15,5,3)F(11,4,0)
P(10,64)Sd(8,0)Pd(9,32)F(9,4,1)QLAST(9,32)F(13,7,1)QLAST(13,160)Sb(9,32)S(12,128)F(15,7,0)QLAST(15,224)F(11,6,2)QLAST(11,96)L(2,1536)S(13,160)"prefetcht0 448(%rdx)\n"
F(10,4,2)QLAST(10,64)F(14,7,2)QLAST(14,192)S(14,192)Sd(10,64)P(15,224)P3(11,96)S(15,224)Sd(11,96)
"add $-14336,%rdi\n""add $128,%rcx\n""add $8,%r8\n""add $256,%rdx\n""decl %r9d\njne 1b\nret\n"
".p2align 7\np128_u3:\n"
"add $320,%rdi\n"
"lea 136704(%rdx),%r10\n"".byte 0xe9\n.long 1f-.-4\n.fill 13,1,0xcc\n1:\n" MXALL(QCLR) "movl $8,%eax\n"K(0,100)K(1,96)K(2,64)K(3,68)"2:\n"
Gz(0,0,8)Gz(512,8,16)Gz(1024,16,24)"decl %eax\nje 3f\n"Gz(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n" QP6 "jmp 2b\n.fill 2,1,0x90\n3:\n"
"prefetchw 68608(%rdx)\n"L3(4,1344)A(5,3,4)L3(6,1376)A3(7,1,6)A3(6,2,6)A(4,0,4)F(8,5,6)F(12,4,7)L3(5,1440)L(6,1408)A(4,0,6)A(7,3,6)A(6,2,5)F(9,7,6)
L3(6,1280)Kd(7,24)A(5,1,5)F(13,4,5)L3(4,1216)F(10,7,6)K(5,56)F(14,5,6)F(8,7,4)F(12,5,4)L3(6,1312)L(4,1248)"prefetcht0 68672(%r10)\n"F(15,5,6)F(11,7,6)
L3(6,1632)F(13,5,4)A3(5,2,6)F(9,7,4)L3(4,1600)A3(7,3,4)A(6,1,6)F(10,7,5)A(5,0,4)L3(7,1696)K(4,60)F(14,5,6)K(5,28)A3(6,2,7)A(2,1,7)L3(1,1664)L(7,1504)
A(3,3,1)F(11,3,6)"prefetcht0 68800(%r10)\n"L3(3,1536)L3(6,1472)F(8,5,6)QLAST(8,0)A3(0,0,1)F(15,0,2)L3(1,1568)F(11,5,1)QLAST(11,96)F(14,4,3)QLAST(14,192)F(9,5,7)QLAST(9,32)Pd(8,0)F(13,4,7)QLAST(13,160)F(12,4,6)QLAST(12,128)
G(0,68352)G(2,68512)P(12,128)A(7,0,8)Qd(8,0)"prefetcht0 68608(%r10)\n"G(6,68384)F(10,5,3)QLAST(10,64)G(3,68480)Td(8,0)A(5,0,8)Pb(9,32)A(0,3,12)T(5,68352)A(5,6,9)
Q(12,128)"prefetcht0 68736(%r10)\n"Q(9,32)T(12,128)A(6,6,9)P(13,160)T(6,68384)"prefetchw 68672(%rdx)\n"A(6,3,12)S3(0,68480)P(11,96)F(15,4,1)QLAST(15,224)A(3,2,13)
G(0,68416)"prefetchw 64(%rdx)\n"P(10,64)S(7,68352)Q(13,160)T(9,32)A(1,0,10)T(6,68480)G(4,68448)Q(10,64)S3(1,68416)A(7,0,10)G(6,68544)A(1,2,13)
A(0,4,11)S3(5,68384)Q(11,96)"prefetcht0 576(%r10)\n"A(5,4,11)T(13,160)T(1,68512)P(15,224)S(3,68512)T(7,68416)P3(14,192)G(1,68576)
A(3,6,14)S(0,68448)A(7,1,15)Q(15,224)T(5,68448)T(15,224)Q(14,192)"prefetcht0 320(%r10)\n"A(1,1,15)Td(11,96)S3(7,68576)T(1,68576)
T(14,192)T(10,64)S3(3,68544)A(0,6,14)T(0,68544)"add $-14336,%rdi\n"
"add $128,%rcx\n""add $8,%r8\n""add $256,%rdx\n""add $256,%r10\n""decl %r9d\njne 1b\nret\n"
ST_BODY(1,ST1,"","")
ST_BODY(2,ST2,ST_BEG,ST_END)
ST_BODY(3,ST3,ST_BEG,ST_END)
ST_BODY(4,ST4,ST_BEG,ST_END)
ST_BODY(5,ST5,ST_BEG,ST_END)
);
#undef L
#undef N
#undef G
#undef K
#undef X
#undef A
#undef U
#undef F
#undef P
#undef Q
#undef S
#undef T
#undef R
#undef Gs
#undef Ga
#undef Gz
#undef A3
#undef Kd
#undef L3
#undef Lb
#undef Ld
#undef N3
#undef Nb
#undef Nd
#undef P3
#undef Pb
#undef Pd
#undef Qd
#undef S3
#undef Sb
#undef Sd
#undef Td
#undef U3
#undef Xd
void p128_storea(const float*B,const float*ne,float*C,const float*a,const float*x,unsigned long ic) __asm__("p128_store");
void p128_adda(const float*B,const float*ne,float*C,const float*a,const float*x,unsigned long ic) __asm__("p128_add");
void p128_u3a(const float*B,const float*ne,float*C,const float*a,const float*x,unsigned long ic) __asm__("p128_u3");
#define p128_store(B,N,C,NX,LD,A,X,I) p128_storea(B,N,C,A,X,I)
#define p128_add(B,N,C,NX,LD,A,X,I) p128_adda(B,N,C,A,X,I)
#define p128_u3(B,N,C,D,NX,LD) p128_u3a(B,N,C,a11,xi,64)
#define SAQ (H * H + 176)
_Static_assert(SAQ % 16 == 0, "A quadrant alignment");
_Static_assert(3*SAQ + H*H + 32 <= PBUF, "packed panel guard");
_Static_assert(sizeof POOL <= sizeof POOL4M._hp, "hugepage storage");
static inline void sa_finish(float *dst, V a, V b) {
V t = _mm256_add_ps(a,b);
__m128 l = _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t,1));
_mm_storel_pi((__m64 *)dst, _mm_add_ps(_mm_shuffle_ps(l,l,0x88),_mm_shuffle_ps(l,l,0xdd)));
}
static inline void sa_twins(float *dst, float *other, V p, V q) {
__m128 a = _mm_add_ps(_mm256_castps256_ps128(p), _mm256_extractf128_ps(p,1));
__m128 b = _mm_add_ps(_mm256_castps256_ps128(q), _mm256_extractf128_ps(q,1));
__m128 sums = _mm_add_ps(_mm_shuffle_ps(a,b,0x88),_mm_shuffle_ps(a,b,0xdd));
_mm_storel_pi((__m64 *)dst,sums);
_mm_storeh_pi((__m64 *)other,sums);
}
static inline V sa_dot(V a, V b, V c) {
return _mm256_fmadd_ps(_mm256_shuffle_ps(a,b,0x88),_mm256_shuffle_ps(a,b,0xdd),c);
}
_Static_assert(4*SAQ+H+8<=PBUF,"S1 projection space");
static __attribute__((noinline,hot,aligned(64),optimize("O2","no-associative-math"))) void inner23(
float *restrict a11,float *restrict s1,const float *restrict a22){
 for(int r=0;r<H;r+=2){
  V zero=_mm256_setzero_ps(),p=zero,q=zero,t=zero;
  _Pragma("GCC unroll 2")
  for(int i=r*H;i<(r+2)*H;i+=32){
   V d=_mm256_load_ps(a22+i+16),e=_mm256_load_ps(a22+i+24);
   V x=_mm256_load_ps(s1+i+16)-_mm256_load_ps(a11+i+16);
   V y=_mm256_load_ps(s1+i+24)-_mm256_load_ps(a11+i+24);
   V m=d-x,n=e-y;
   _mm256_store_ps(a11+i+16,x); _mm256_store_ps(a11+i+24,y);
   _mm256_store_ps(s1+i+16,m); _mm256_store_ps(s1+i+24,n);
   t=sa_dot(d,e,t); p=sa_dot(m,n,p); q=sa_dot(x,y,q);
   _Pragma("GCC unroll 2")
   for(int j=i;j<i+16;j+=8){
    V v=_mm256_load_ps(s1+j)-_mm256_load_ps(a11+j);
    _mm256_store_ps(a11+j,v);
    _mm256_store_ps(s1+j,_mm256_load_ps(a22+j)-v);
   }
  }
  sa_twins(xi+r,POOL.x4+r,q,t);
  sa_finish(POOL.x7+r,p,zero);
 }
}
static __attribute__((noinline,hot,aligned(64),optimize("O2"))) void sa_tail(const float *restrict a12,float *restrict a2) {
for (int r=0; r<H; r+=2) {
V p[2]={0}, q[2]={0};
_Pragma("GCC unroll 1")
for(int j=r*H;j<(r+2)*H;j+=64) {
#define SA_TAIL_BLK(OFF,B) { int i=j+(OFF); \
V u=_mm256_load_ps(a12+i+16),v=_mm256_load_ps(a12+i+24); \
V f=u-_mm256_load_ps(a2+i+16),g=v-_mm256_load_ps(a2+i+24); \
_mm256_store_ps(a2+i+16,f); _mm256_store_ps(a2+i+24,g); \
p[B]=sa_dot(u,v,p[B]); q[B]=sa_dot(f,g,q[B]); \
for(int h=i; h<i+16; h+=8) \
_mm256_store_ps(a2+h,_mm256_load_ps(a12+h)-_mm256_load_ps(a2+h)); }
SA_TAIL_BLK(0,0)
SA_TAIL_BLK(32,1)
#undef SA_TAIL_BLK
}
sa_twins(POOL.x2+r,xi+r,(p[0]+p[1]),(q[0]+q[1]));
}
}
static const __m256i no_sign = {0x7fffffff7fffffffLL,0x7fffffff7fffffffLL,0x7fffffff7fffffffLL,0x7fffffff7fffffffLL};
#define NS(X) _mm256_and_si256(no_sign,_mm256_castps_si256(X))
#define TOP4(P,Q,R,T) top=_mm256_max_epu32(top,_mm256_max_epu32(_mm256_max_epu32(NS(P),NS(Q)),_mm256_max_epu32(NS(R),NS(T))))
static inline __attribute__((always_inline)) uint32_t top_lane(__m256i m) {
__m128i h=_mm_max_epu32(_mm256_castsi256_si128(m),_mm256_extracti128_si256(m,1));
h=_mm_max_epu32(h,_mm_shuffle_epi32(h,0x4e)); h=_mm_max_epu32(h,_mm_shuffle_epi32(h,0xb1));
return (uint32_t)_mm_cvtsi128_si32(h);
}
static inline __attribute__((always_inline)) V difference_a(V b,V v){
 V q;
 __asm__("vsubps %2,%1,%0":"=x"(q):"x"(b),"x"(v));
 return q;
}
static inline int sa_base(int i,int h) {
return ((i>>7)*2+(h>>7))*SAQ+(i&126)*H+(i&1)*8+((h&64)?0:16);
}
static inline __attribute__((always_inline)) void put_left(float *p,V x,int lower){
 if(lower){
  __asm__("" : "+x"(x));
  x+=_mm256_load_ps(p+SAQ);
 }
 _mm256_store_ps(p,x);
}
static inline __attribute__((always_inline)) void put_sa(float (*S)[PBUF],int o,V a,V b,V c,V d,int lower) {
V u=c+d, v=u-a;
put_left(S[QA0]+o,u,lower);
put_left(S[QA1]+o,v,lower);
put_left(S[QA2]+o,a-c,lower);
put_left(S[QA3]+o,difference_a(b,v)*0.5f,lower);
put_left(S[QA4]+o,d,lower);
put_left(S[QA5]+o,a,lower);
put_left(S[QA6]+o,b,lower);
}
static __attribute__((noinline, hot, noclone, aligned(64), optimize("O2"))) uint32_t packed_sums_a(
const float *restrict X, int ld, float (*restrict S)[PBUF]) {
__m256i top=_mm256_setzero_si256();
for (int i = 0; i < 256; i += 2) {
const int lo=i>=H, row=i&126;
const int sums=row!=0;
if(lo) for(int h=128;h<256;h+=64){
 const float *x=X+i*ld+h;
 const int base=sa_base(i,h);
 _Pragma("GCC unroll 1")
 for(int j=0;j<64;j+=8){
  _Pragma("GCC unroll 2")
  for(int r=0;r<2;r++){
   const float *p=x+r*ld+j;
   V a=_mm256_loadu_ps(p), b=_mm256_loadu_ps(p+256);
   V c=_mm256_loadu_ps(p+256*ld), d=_mm256_loadu_ps(p+256*ld+256);
   put_sa(S,base+j*4+r*8,a,b,c,d,0);
   TOP4(a,b,c,d);
  }
 }
}
if (sums) {
V z = _mm256_setzero_ps(), acc[7] = {z,z,z,z,z,z,z};
_Pragma("GCC unroll 1")
for(int j=0;j<64;j+=8) {
const float *p=X+i*ld+j;
int off=lo*2*SAQ+row*H+4*j+16;
#define EMIT_PAIR(K,U,VV) do { \
V rr=(U),ss=(VV); \
if(lo){ \
 __asm__("" : "+x"(rr),"+x"(ss)); \
 rr+=_mm256_load_ps(S[QA##K]+off+SAQ); \
 ss+=_mm256_load_ps(S[QA##K]+off+SAQ+8); \
} \
_mm256_store_ps(S[QA##K]+off,rr); _mm256_store_ps(S[QA##K]+off+8,ss); \
acc[K]=sa_dot(rr,ss,acc[K]); \
__asm__ volatile("" : "+x"(acc[K]) : : "memory"); \
} while(0)
V c=_mm256_loadu_ps(p+256*ld), Cc=_mm256_loadu_ps(p+257*ld);
V d=_mm256_loadu_ps(p+256*ld+256), Dd=_mm256_loadu_ps(p+257*ld+256);
V u=c+d, U=Cc+Dd;
EMIT_PAIR(4,d,Dd);
EMIT_PAIR(0,u,U);
V a=_mm256_loadu_ps(p), Aa=_mm256_loadu_ps(p+ld);
V f=a-c, F=Aa-Cc;
EMIT_PAIR(2,f,F);
V v=u-a, Vv=U-Aa;
EMIT_PAIR(5,a,Aa);
EMIT_PAIR(1,v,Vv);
V b=_mm256_loadu_ps(p+256), Bb=_mm256_loadu_ps(p+ld+256);
EMIT_PAIR(6,b,Bb);
TOP4(a,b,c,d);TOP4(Aa,Bb,Cc,Dd);
V m=difference_a(b,v)*0.5f, Mv=difference_a(Bb,Vv)*0.5f;
EMIT_PAIR(3,m,Mv);
#undef EMIT_PAIR
}
sa_twins((lo?S[QA0]+4*SAQ:POOL.x1[0])+row, (lo?S[QA1]+4*SAQ:POOL.x1[1])+row, acc[0], acc[1]);
sa_twins((lo?S[QA2]+4*SAQ:POOL.x1[2])+row, (lo?S[QA3]+4*SAQ:POOL.x1[3])+row, acc[2], acc[3]);
sa_twins((lo?S[QA4]+4*SAQ:POOL.x1[4])+row, (lo?S[QA5]+4*SAQ:POOL.x1[5])+row, acc[4], acc[5]);
sa_finish((lo?S[QA6]+4*SAQ:POOL.x1[6])+row,acc[6],z);
}
for (int h = sums ? 64 : 0; h < (lo?128:256); h += 64) {
const float *x = X + i*ld + h;
const int base = sa_base(i,h);
for (int j = 0; j < 64; j += 16) {
_Pragma("GCC unroll 1")
for (int t = 0; t < 16; t += 8) {
if(0) {
const float *pf = x + (0 + (t >> 3))*ld + j;
_mm_prefetch((const char *)pf, _MM_HINT_T0);
_mm_prefetch((const char *)(pf + 256), _MM_HINT_T0);
_mm_prefetch((const char *)(pf + 256*ld), _MM_HINT_T0);
_mm_prefetch((const char *)(pf + 256*ld + 256), _MM_HINT_T0);
}
_Pragma("GCC unroll 1")
for (int r = 0; r < 2; ++r) {
const float *p = x + r*ld + j + t;
V a = _mm256_loadu_ps(p), b = _mm256_loadu_ps(p + 256);
V c = _mm256_loadu_ps(p + 256*ld), d = _mm256_loadu_ps(p + 256*ld + 256);
put_sa(S, base + (j + t)*4 + r*8, a, b, c, d, lo);
TOP4(a,b,c,d);
}
}
}
}
}
return top_lane(top);
}
#define PANEL 4240
_Static_assert(PANEL >= 4128 && PANEL % 16 == 0, "panel correction and alignment");
_Static_assert(16 * PANEL <= PBUF, "packed operand exceeds TB");
#define DOT7_LOAD(O,I) \
"vmovaps " #O "(%[x],%[" #I "]), %%ymm10\n\t" \
"vmovaps 32+" #O "(%[x],%[" #I "]), %%ymm11\n\t"
#define DOT7_DIFF(O,I,L) \
"vsubps " #O "(%[" #L "],%[" #I "]), %%ymm10, %%ymm10\n\t" \
"vsubps 32+" #O "(%[" #L "],%[" #I "]), %%ymm11, %%ymm11\n\t" \
"vmovaps %%ymm10, " #O "(%[" #L "],%[" #I "])\n\t" \
"vmovaps %%ymm11, 32+" #O "(%[" #L "],%[" #I "])\n\t"
#define DOT7_PLAIN(O,D) \
DOT7_LOAD(O,i) \
"vbroadcastss " #D "(%[a]), %%ymm12\n\t" \
"vbroadcastss 32+" #D "(%[a]), %%ymm13\n\t" \
DOT7_DIFF(O,i,y) DOT7_DIFF(O,i,p) \
"vfmadd231ps %%ymm10, %%ymm12, %%ymm6\n\t" \
"vfmadd231ps %%ymm11, %%ymm12, %%ymm7\n\t" \
"vfmadd231ps %%ymm10, %%ymm13, %%ymm8\n\t" \
"vfmadd231ps %%ymm11, %%ymm13, %%ymm9\n\t"
#define DOT7_PAIR(O,H,F,E,R,S) \
DOT7_LOAD(O,j) \
"vfnmadd231ps %%ymm10, %%ymm11, %%ymm" #H "\n\t" \
DOT7_DIFF(O,j,y) \
"vfnmadd231ps %%ymm10, %%ymm11, %%ymm" #F "\n\t" \
DOT7_DIFF(O,j,p) \
"vfnmadd231ps %%ymm10, %%ymm11, %%ymm" #E "\n\t" \
"vfmadd231ps %%ymm10, %%ymm12, %%ymm" #R "\n\t" \
"vfmadd231ps %%ymm10, %%ymm13, %%ymm" #S "\n\t" \
"vfmadd231ps %%ymm11, %%ymm14, %%ymm" #R "\n\t" \
"vfmadd231ps %%ymm11, %%ymm15, %%ymm" #S "\n\t"
#define DOT7_GROUP(O,D) \
DOT7_PLAIN(O,D) \
"vbroadcastss 64+" #D "(%[a]), %%ymm12\n\t" \
"vbroadcastss 96+" #D "(%[a]), %%ymm13\n\t" \
"vbroadcastss 68+" #D "(%[a]), %%ymm14\n\t" \
"vbroadcastss 100+" #D "(%[a]), %%ymm15\n\t" \
DOT7_PAIR(128+O,0,2,4,6,8) \
DOT7_PAIR(192+O,1,3,5,7,9) \
DOT7_PLAIN(256+O,4+D)
static __attribute__((noinline,hot,aligned(64),optimize("O2"))) void packed_t23(
float *x, float *y, float *p, float *bias, const float *left, float *out) {
for (long half=0; half<2; ++half) {
long i=256, j=192*half+256;
const float *a=left;
__asm__ volatile(
"vxorps %%ymm0, %%ymm0, %%ymm0\n\t"
"vxorps %%ymm1, %%ymm1, %%ymm1\n\t"
"vxorps %%ymm2, %%ymm2, %%ymm2\n\t"
"vxorps %%ymm3, %%ymm3, %%ymm3\n\t"
"vxorps %%ymm4, %%ymm4, %%ymm4\n\t"
"vxorps %%ymm5, %%ymm5, %%ymm5\n\t"
"vxorps %%ymm6, %%ymm6, %%ymm6\n\t"
"vxorps %%ymm7, %%ymm7, %%ymm7\n\t"
"vxorps %%ymm8, %%ymm8, %%ymm8\n\t"
"vxorps %%ymm9, %%ymm9, %%ymm9\n\t"
".p2align 5\n\t1:\n\t"
DOT7_GROUP(-256,0)
"addq $8, %[a]\n\t"
"addq $512, %[j]\n\t"
"addq $512, %[i]\n\t"
DOT7_GROUP(-256,0)
"addq $8, %[a]\n\t"
"addq $512, %[j]\n\t"
"addq $512, %[i]\n\t"
DOT7_GROUP(-256,0)
"addq $8, %[a]\n\t"
"addq $512, %[j]\n\t"
"addq $512, %[i]\n\t"
DOT7_GROUP(-256,0)
"addq $8, %[a]\n\t"
"addq $512, %[j]\n\t"
"addq $512, %[i]\n\t"
"testl $1536, %k[i]\n\tjnz 1b\n\t"
"addq $96, %[a]\n\t"
"cmpq $16640, %[i]\n\tje 5f\n\tcmpq $8448,%[i]\n\tjne 1b\n\t" MX10(MX) "jmp 1b\n\t5:\n\t" MX10(MY)
"vmovaps %%ymm0, 16384(%[x])\n\t"
"vmovaps %%ymm1, 16416(%[x])\n\t"
"vmovaps %%ymm2, (%[f])\n\t"
"vmovaps %%ymm3, 32(%[f])\n\t"
"vmovaps %%ymm4, (%[e])\n\t"
"vmovaps %%ymm5, 32(%[e])\n\t"
"vmovaps %%ymm6, (%[c])\n\t"
"vmovaps %%ymm7, 32(%[c])\n\t"
"vmovaps %%ymm8, 128(%[c])\n\t"
"vmovaps %%ymm9, 160(%[c])\n\t"
: [i]"+&r"(i), [j]"+&r"(j), [a]"+&r"(a)
: [x]"r"(x+16*half), [y]"r"(y+16*half), [p]"r"(p+16*half),
[f]"r"(bias+16*half), [e]"r"(ne_buf+16*half), [c]"r"(out+16*half)
: "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
"ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory");
}
}
#undef DOT7_GROUP
#undef DOT7_PAIR
#undef DOT7_PLAIN
#undef DOT7_DIFF
#undef DOT7_LOAD
static __attribute__((noinline,noclone,hot,aligned(64),optimize("O2"))) void packed256(
float *A, float *B, float *C, const float *next_b, int next_lb, const float *p1xi) {
float *a11=A, *a12=A+SAQ, *a21=A+2*SAQ, *a22=A+3*SAQ;
float *b12=B+4*PANEL, *b21=B+8*PANEL, *b22=B+12*PANEL;
float *c12=C+RT, *c21=C+DN, *c22=c21+RT;
for (int k=3; k>=0; --k) {
float *p=B+k*PANEL;
first_panel(C+CP(k),p,0,a11,p,p+4096,NULL,NULL);
p128_store(p,p+4096,C+CP(k)+2*PAD_STRIDE,k?p-PANEL:b12+3*PANEL,32,a11+2*H,p1xi+2,63);
}
for (int k=3; k>=0; --k) {
float *t=b12+k*PANEL;
first_panel(c22+CP(k),t,0,a21,t,ny[k],NULL,NULL);
p128_store(t,ny[k],c22+CP(k)+2*PAD_STRIDE,k?t-PANEL:b22,32,a21+2*H,A+4*SAQ+2,63);
}
inner23(a11,a21,a22);
for (int k=0; k<4; ++k) {
packed_t23(b22+k*PANEL,b12+k*PANEL,B+k*PANEL,ny[k],a21,c21+CP(k));
p128_store(B+k*PANEL,ne_buf,c21+CP(k)+2*PAD_STRIDE,k<3?b22+(k+1)*PANEL:b12+3*PANEL,32,a21+2*H,POOL.x7+2,63);
}
for (int k=3; k>=0; --k)
p128_u3(b12+k*PANEL,ny[k],C+CP(k),c21+CP(k),k?b12+(k-1)*PANEL:a12,32);
sa_tail(a12,a11);
for (int k=0; k<4; ++k) {
float *p=b22+k*PANEL;
p128_add(p,p+4096,c12+CP(k),k<3?p+PANEL:b21,32,a11,xi,64);
}
for (int k=0; k<4; ++k) {
float *p=b21+k*PANEL;
first_panel_dual(C+CP(k),p,b12+k*PANEL,ny[k],a12);
p128_add(p,p+4096,C+CP(k)+2*PAD_STRIDE,k<3?p+PANEL:b12+3*PANEL,32,a12+2*H,POOL.x2+2,63);
}
for (int k=3; k>=0; --k)
p128_add(b12+k*PANEL,ny[k],c21+CP(k),k?b12+(k-1)*PANEL:next_b,k?32:next_lb,a22,POOL.x4,64);
}

#define ST_DECL(ID) void st_add##ID(const float*,const float*,float*,const float*,const float*,unsigned long,const float*,float*); \
void st_u3##ID(const float*,const float*,float*,const float*,const float*,unsigned long,const float*,float*);
ST_DECL(1) ST_DECL(2) ST_DECL(3) ST_DECL(4) ST_DECL(5)
static __m256i pmax4 __attribute__((aligned(64),used));
static inline __attribute__((always_inline)) void first2(float *r,const float *z,const float *e,float *o,int k){
 __asm__ volatile("":::"memory");
 __m256i top=pmax4;
 _Pragma("GCC unroll 4")
 for(int j=0;j<64;j+=8){
 V p=_mm256_load_ps(r+j),q=_mm256_load_ps(z+j),v;
 if(k==1){_mm256_store_ps(r+j,p+q);continue;}
 if(k==3){
 V h=p+_mm256_load_ps(e+j),g=p+q;
 __asm__("" : "+x"(h),"+x"(g));
 v=h+g;
 }else if(k==4){
 V d=p+p; __asm__("" : "+x"(d));v=q-d;
 }else v=p+q;
 _mm256_storeu_ps(o+(j/32)*512+j%32,v);
 top=_mm256_max_epu32(top,NS(v));
 }
 if(k!=1)pmax4=top;
 __asm__ volatile("":::"memory");
}
#define STAGE(ID) static __attribute__((noinline,noclone,hot,aligned(64),optimize("O2"))) void stage##ID( \
float *A, float *B, float *C, const float *p1xi,const float *z,float *o) { \
float *a11=A, *a12=A+SAQ, *a21=A+2*SAQ, *a22=A+3*SAQ; \
float *b12=B+4*PANEL, *b21=B+8*PANEL, *b22=B+12*PANEL; \
float *c12=C+RT, *c21=C+DN, *c22=c21+RT; \
for (int k=3; k>=0; --k) { \
float *p=B+k*PANEL; \
first_panel(C+CP(k),p,0,a11,p,p+4096,NULL,NULL); \
p128_store(p,p+4096,C+CP(k)+2*PAD_STRIDE,k?p-PANEL:b12+3*PANEL,32,a11+2*H,p1xi+2,63); \
} \
for (int k=3; k>=0; --k) { \
float *t=b12+k*PANEL; \
first_panel(c22+CP(k),t,0,a21,t,ny[k],NULL,NULL); \
p128_store(t,ny[k],c22+CP(k)+2*PAD_STRIDE,k?t-PANEL:b22,32,a21+2*H,A+4*SAQ+2,63); \
} \
inner23(a11,a21,a22); \
for (int k=0; k<4; ++k) { \
packed_t23(b22+k*PANEL,b12+k*PANEL,B+k*PANEL,ny[k],a21,c21+CP(k)); \
p128_store(B+k*PANEL,ne_buf,c21+CP(k)+2*PAD_STRIDE,k<3?b22+(k+1)*PANEL:b12+3*PANEL,32,a21+2*H,POOL.x7+2,63); \
} \
for (int k=3; k>=0; --k) \
st_u3##ID(b12+k*PANEL,ny[k],C+CP(k),a11,xi,64,z+DN+RT+CP(k),o+128*512+128+32*k); \
sa_tail(a12,a11); \
for (int k=0; k<4; ++k) { \
float *p=b22+k*PANEL; \
st_add##ID(p,p+4096,c12+CP(k),a11,xi,64,z+RT+CP(k),o+128+32*k); \
} \
for (int k=0; k<4; ++k) { \
float *p=b21+k*PANEL; \
first_panel_dual(C+CP(k),p,b12+k*PANEL,ny[k],a12); \
first2(C+CP(k),z+CP(k),POOL.q[QA2]+CP(k),o+32*k,ID); \
st_add##ID(p,p+4096,C+CP(k)+2*PAD_STRIDE,a12+2*H,POOL.x2+2,63,z+CP(k)+64,o+32*k+1024); \
} \
for (int k=3; k>=0; --k) \
st_add##ID(b12+k*PANEL,ny[k],c21+CP(k),a22,POOL.x4,64,z+DN+CP(k),o+128*512+32*k); \
}
STAGE(1) STAGE(2) STAGE(3) STAGE(4) STAGE(5)
/* Each step finishes one complete 512-byte record of a packed panel.
   Rows i and i+1 yield paired terms in alternating column vectors.
   Rows i+64 and i+65 fill the gaps with the two direct terms. */
static inline __attribute__((always_inline)) void qscatter(float (*restrict S)[PBUF],float *restrict Z,int o,V a,V b,V c,V d){
 V f=b-a,t=d-f;
 _mm256_store_ps(S[QB4]+o,a);
 _mm256_store_ps(Z+o,f);
 _mm256_store_ps(S[QB5]+o,c);
 _mm256_store_ps(S[QB2]+o,d-b);
 _mm256_store_ps(S[QB1]+o,t);
 _mm256_store_ps(S[QB0]+o,d);
 _mm256_store_ps(S[QB3]+o,(t-c)*0.5f);
}
static inline __attribute__((always_inline)) __m256i qright(const float *restrict p,float (*restrict S)[PBUF],float *restrict Z,int o,int diff,__m256i top){
 V a=_mm256_loadu_ps(p),b=_mm256_loadu_ps(p+256),c=_mm256_loadu_ps(p+131072),d=_mm256_loadu_ps(p+131328);
 TOP4(a,b,c,d);
 qscatter(S,Z,o,a,b,c,d);
 V u=_mm256_loadu_ps(p+128),v=_mm256_loadu_ps(p+384),x=_mm256_loadu_ps(p+131200),y=_mm256_loadu_ps(p+131456);
 TOP4(u,v,x,y);
 if(diff){
  u-=a;v-=b;x-=c;y-=d;
  __asm__("" : "+x"(u),"+x"(v),"+x"(x),"+x"(y));
 }
 qscatter(S,Z,o+4*PANEL,u,v,x,y);
 return top;
}
static inline __attribute__((always_inline)) __m256i qband(const float *restrict X,float (*restrict S)[PBUF],float *restrict Z,int m){
 __m256i v0=_mm256_setzero_si256(),v1=v0;
 for(int t=0;t<64;t+=2*2)for(int c=0;c<4;c++)
 for(int i=t;i<t+2*2;i+=2){
  const float *p=X+512*(m*128+i)+c*32;
  int o=8*m*PANEL+c*PANEL+i*64;
  _Pragma("GCC unroll 1")
  for(int r=0;r<2;r++){
   const float *lo=p+r*16,*hi=p+(64+r)*512;
   int d=o+64*r;
   _Pragma("GCC unroll 2")
   for(int a=0;a<2;a++){
    v0=qright(hi+16*a,S,Z,d+16*a,!m,v0);
    v1=qright(hi+16*a+8,S,Z,d+16*a+8,!m,v1);
    v0=qright(lo+8*a,S,Z,d+32+16*a,!m,v0);
    v1=qright(lo+8*a+512,S,Z,d+40+16*a,!m,v1);
   }
  }
 }
 return _mm256_max_epu32(v0,v1);
}
static __attribute__((noinline,noclone,hot,aligned(64),optimize("O2,no-unroll-loops"))) uint32_t pack_right(const float *restrict X,float (*restrict S)[PBUF],float *restrict Z){
 __m256i a=qband(X,S,Z,0),b=qband(X,S,Z,1);
 return top_lane(_mm256_max_epu32(a,b));
}

/* Terry-Ding MIT. Audit both projected operands of each of the seven
 * child products before destructive reuse. Test local 16- and 32-term
 * runs as well as the two independent accumulation intervals. */
static inline float hsum8(V a){
 __m128 x=_mm_add_ps(_mm256_castps256_ps128(a),_mm256_extractf128_ps(a,1));
 x=_mm_hadd_ps(x,x);
 return _mm_cvtss_f32(_mm_hadd_ps(x,x));
}
static inline float peak8(V a){
 __m128 x=_mm_max_ps(_mm256_castps256_ps128(a),_mm256_extractf128_ps(a,1));
 x=_mm_max_ps(x,_mm_movehl_ps(x,x));
 return _mm_cvtss_f32(_mm_max_ss(x,_mm_shuffle_ps(x,x,85)));
}
static __attribute__((noinline,hot,aligned(64),optimize("O3,no-associative-math"))) int monitor(float (*q)[PBUF],float *z,float *L,float *R){
 static const unsigned char ia[7]={QA0,QA1,QA2,QA3,QA4,QA5,QA6};
 const float *ib[7]={z,q[QB1],q[QB2],q[QB0],q[QB3],q[QB4],q[QB5]};
 int bad=0;
 for(int t=0;t<7;t++)for(int h=0;h<2;h++){
  float a=0,b=0,c=0,ls=0;
  for(int i=0;i<128;i++){
   const float *p=q[ia[t]]+(i&126)*128+(i&1)*8+128*h;
   float e[4],j2[4];
   _Pragma("GCC unroll 4")
   for(int j=0;j<4;j++){
    const float *x=p+32*j;
    V u=_mm256_load_ps(x+2*SAQ)-_mm256_load_ps(x);
    V v=_mm256_load_ps(x+2*SAQ+16)-_mm256_load_ps(x+16);
    e[j]=hsum8(_mm256_fmadd_ps(u,u,v*v));
    j2[j]=hsum8(v*_mm256_permute_ps(v,177));
    if(a<e[j])a=e[j];
   }
   float f=e[0]+e[1],g=e[2]+e[3];
   float k0=f+__builtin_fabsf(j2[0]+j2[1]),k1=g+__builtin_fabsf(j2[2]+j2[3]);
   if(ls<k0)ls=k0;
   if(ls<k1)ls=k1;
   if(b<f)b=f;
   if(b<g)b=g;
   if(c<f+g)c=f+g;
   if(L)L[256*t+2*i+h]=f+g;
  }
  V x={0},y={0},w={0},rs={0};
  for(int j=0;j<128;j+=8){
   const float *p=ib[t]+(j/32)*PANEL+4*PANEL+2048*h;
   int l=32+4*(j&16)+2*(j&8),v=(j&24);
   V e[4],j2[4];
   _Pragma("GCC unroll 1")
   for(int m=0;m<4;m++){
    V u={0},pair={0};
    _Pragma("GCC unroll 4")
    for(int k=0;k<4;k++){
     const float *r=p+512*m+128*k;
#define ADDX(O) {V d=_mm256_load_ps(r+8*PANEL+(O))-_mm256_load_ps(r+(O));u=_mm256_fmadd_ps(d,d,u);}
     V u0=_mm256_load_ps(r+8*PANEL+l)-_mm256_load_ps(r+l);
     V u1=_mm256_load_ps(r+8*PANEL+l+8)-_mm256_load_ps(r+l+8);
     pair=_mm256_fmadd_ps(u0,u1,pair);
     u=_mm256_fmadd_ps(u0,u0,u);u=_mm256_fmadd_ps(u1,u1,u);
     ADDX(v) ADDX(v+64)
#undef ADDX
    }
    x=_mm256_max_ps(x,u);e[m]=u;j2[m]=pair;
   }
   V f=e[0]+e[1],g=e[2]+e[3],s=f+g;
   V j0=j2[0]+j2[1],j1=j2[2]+j2[3];
   V f0=f+_mm256_max_ps(j0,-j0)*2.f,g0=g+_mm256_max_ps(j1,-j1)*2.f;
   rs=_mm256_max_ps(rs,_mm256_max_ps(f0,g0));
   y=_mm256_max_ps(y,_mm256_max_ps(f,g));w=_mm256_max_ps(w,s);
   if(R){float lane[8];_mm256_storeu_ps(lane,s);
    for(int v=0;v<8;v++)R[256*t+2*(j+v)+h]=lane[v];}
  }
  float d=peak8(x),e=peak8(y),f=peak8(w),m=t==1?3:t<3?2:1;
  bad|=ls+peak8(rs)>510.f;
  bad|=a>184||d>184||a*d>144*144||b>256||e>256||b*e>224*224||c>144*m||f>144*m||c*f>16384*m*m;
 }
 return bad;
}
__attribute__((hot, aligned(64))) static int outer512(const float *A, const float *B, float *C,float bound,const uint32_t *cap) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
static int hp; if(!hp){hp=1; madvise(&POOL4M,sizeof POOL4M,MADV_HUGEPAGE);}
#endif
const int ldb = 512;
float *Z=C+(((0-(uintptr_t)C)&63)/sizeof(float))+176;
_Static_assert(176+16+16*PANEL<=256*512,"panel allocation");
const uint32_t a=packed_sums_a(A,512,POOL.q),b=pack_right(B,POOL.q,Z);
if (__builtin_expect(a-1u>=0x7f7fffffu || b-1u>=0x7f7fffffu, 0)) return 1;
if((a-b+0x400000u)>0x800000u)return 1;
if(a>cap[0]||b>cap[1]||a>0x3f800000u||b>0x3f800000u)return 1;
if(monitor(POOL.q,Z,NULL,NULL))return 1;
float (*q)[PBUF]=POOL.q;
pmax4=_mm256_setzero_si256();
__asm__ volatile("":::"memory");
packed256(q[QA5],q[QB4],q[Q_P],q[QB1]+3*PANEL,32,POOL.x1[5]);
stage1(q[QA1],q[QB1],q[QA5],POOL.x1[1],q[Q_P],C);
stage1(q[QA2],q[QB2],q[QB4],POOL.x1[2],q[QA5],C);
stage2(q[QA0],Z,q[QA2],POOL.x1[0],q[QB4],C+131328);
stage3(q[QA3],q[QB0],q[QB2],POOL.x1[3],q[QA5],C+256);
stage4(q[QA4],q[QB3],q[QA3],POOL.x1[4],q[QB4],C+131072);
stage5(q[QA6],q[QB5],q[QA4],POOL.x1[6],q[Q_P],C);
__asm__ volatile("":::"memory");
__m256i top=pmax4;
return _mm256_movemask_ps(_mm256_cmp_ps(_mm256_castsi256_ps(top),_mm256_set1_ps(bound),_CMP_NLE_UQ));
}
#define VM _mm256_mul_ps
#define ORDER 512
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
 for(int i=0;i<ORDER;i++){
  V s=ZERO;
  for(int g=0;g<4;g++){
   const int p=256*(g%npart)+((g*37+i*11)&120);
   const float *u=a+i*ORDER+p;
   s=related(LOAD(u),LOAD(u+128),s);
   if(npart>4)s=related(LOAD(u+1024),LOAD(u+1152),s);
  }
  if(horizontal(s)<0)return 1;
 }
 /* Even a perfectly alternating sign pattern can evade an
    energy test when its magnitudes vary independently. Count sign
    disagreements along the same sampled K coordinates per column. */
 for(int j=0;j<ORDER;j+=128){
  for(int lane=0;lane<128;lane+=32){
   V s[4]={0};
   __m256i flips[4]={0};
   for(int h=0;h<32;h++){
    int k=(h%npart)*256+(h/npart)*pitch+(h*7+j/128)%pitch;
    const float *v=b+k*ORDER+j+lane;
    _Pragma("GCC unroll 4")
    for(int r=0;r<4;r++){
     V x=LOAD(v+8*r),y=LOAD(v+128*ORDER+8*r);
     s[r]=related(x,y,s[r]);
     __m256i cross=_mm256_castps_si256(_mm256_xor_ps(x,y));
     flips[r]=_mm256_add_epi32(flips[r],_mm256_srli_epi32(cross,31));
    }
   }
   V lo=ZERO;
   __m256i mx=_mm256_setzero_si256();
   for(int r=0;r<4;r++){
    lo=_mm256_min_ps(lo,s[r]);
    __m256i dev=_mm256_abs_epi32(_mm256_sub_epi32(flips[r],_mm256_set1_epi32(16)));
    mx=_mm256_max_epi32(mx,dev);
   }
   if(_mm256_movemask_ps(_mm256_cmp_ps(lo,ZERO,_CMP_LT_OQ))||
      _mm256_movemask_epi8(_mm256_cmpgt_epi32(mx,_mm256_set1_epi32(13))))return 1;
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
HOT int compatible(const float *a,const float *b,float *bound,uint32_t *cap){
float u,v;if(!survey(a,&u)||!survey(b,&v))return 0;
float t[2]={u*1.03125f,v*1.03125f};__builtin_memcpy(cap,t,sizeof t);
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
/* 6 x 16 AVX2 tile with a 256-row packed panel. Each contiguous
 * 256-entry dot product uses 16 independently rounded 16-term
 * partials. The last row tile overlaps its predecessor, so save the
 * segment accumulators in dedicated storage indexed by the tile. */
HOT void direct(const float *restrict a,const float *restrict b,float *restrict c){
 _Alignas(64) V panel[256*2];
 _Alignas(64) V stacks[86][14];
 for(int j=0;j<ORDER;j+=16){
  for(int r=0;r<ORDER;r+=256){
  for(int k=0;k<256;k++){
   panel[k*2]=LOAD(b+(r+k)*ORDER+j);
   panel[k*2+1]=LOAD(b+(r+k)*ORDER+j+8);
  }
  for(int ii=0;ii<ORDER;ii+=6){
   int i=ii>506?506:ii;
   _Alignas(64) V bins[1][12]={0};
   _Pragma("GCC unroll 1")
   for(int p=0;p<256;p+=16){
    const float *x=a+i*ORDER+r+p; const V *z=panel+2*p;
    V *totals=bins[p/256];
    __asm__ volatile(
     ".set tick%=,0\n"
     "vmovaps 64*tick%=(%[b]),%%ymm12\n"
     "vmovaps 64*tick%=+32(%[b]),%%ymm13\n"
     "vbroadcastss 4*tick%=+0(%[a]),%%ymm14\n"
     "vmulps %%ymm14,%%ymm12,%%ymm0\n"
     "vmulps %%ymm14,%%ymm13,%%ymm1\n"
     "vbroadcastss 4*tick%=+2048(%[a]),%%ymm15\n"
     "vmulps %%ymm15,%%ymm12,%%ymm2\n"
     "vmulps %%ymm15,%%ymm13,%%ymm3\n"
     "vbroadcastss 4*tick%=+4096(%[a]),%%ymm14\n"
     "vmulps %%ymm14,%%ymm12,%%ymm4\n"
     "vmulps %%ymm14,%%ymm13,%%ymm5\n"
     "vbroadcastss 4*tick%=+6144(%[a]),%%ymm15\n"
     "vmulps %%ymm15,%%ymm12,%%ymm6\n"
     "vmulps %%ymm15,%%ymm13,%%ymm7\n"
     "vbroadcastss 4*tick%=+8192(%[a]),%%ymm14\n"
     "vmulps %%ymm14,%%ymm12,%%ymm8\n"
     "vmulps %%ymm14,%%ymm13,%%ymm9\n"
     "vbroadcastss 4*tick%=+10240(%[a]),%%ymm15\n"
     "vmulps %%ymm15,%%ymm12,%%ymm10\n"
     "vmulps %%ymm15,%%ymm13,%%ymm11\n"
     ".set tick%=,tick%=+1\n"
     ".rept 15\n"
     "vmovaps 64*tick%=(%[b]),%%ymm12\n"
     "vmovaps 64*tick%=+32(%[b]),%%ymm13\n"
     "vbroadcastss 4*tick%=+0(%[a]),%%ymm14\n"
     "vfmadd231ps %%ymm14,%%ymm12,%%ymm0\n"
     "vfmadd231ps %%ymm14,%%ymm13,%%ymm1\n"
     "vbroadcastss 4*tick%=+2048(%[a]),%%ymm15\n"
     "vfmadd231ps %%ymm15,%%ymm12,%%ymm2\n"
     "vfmadd231ps %%ymm15,%%ymm13,%%ymm3\n"
     "vbroadcastss 4*tick%=+4096(%[a]),%%ymm14\n"
     "vfmadd231ps %%ymm14,%%ymm12,%%ymm4\n"
     "vfmadd231ps %%ymm14,%%ymm13,%%ymm5\n"
     "vbroadcastss 4*tick%=+6144(%[a]),%%ymm15\n"
     "vfmadd231ps %%ymm15,%%ymm12,%%ymm6\n"
     "vfmadd231ps %%ymm15,%%ymm13,%%ymm7\n"
     "vbroadcastss 4*tick%=+8192(%[a]),%%ymm14\n"
     "vfmadd231ps %%ymm14,%%ymm12,%%ymm8\n"
     "vfmadd231ps %%ymm14,%%ymm13,%%ymm9\n"
     "vbroadcastss 4*tick%=+10240(%[a]),%%ymm15\n"
     "vfmadd231ps %%ymm15,%%ymm12,%%ymm10\n"
     "vfmadd231ps %%ymm15,%%ymm13,%%ymm11\n"
     ".set tick%=,tick%=+1\n"
     ".endr\n"
     "vaddps 0(%[o]),%%ymm0,%%ymm0\n"
     "vmovaps %%ymm0,0(%[o])\n"
     "vaddps 32(%[o]),%%ymm1,%%ymm1\n"
     "vmovaps %%ymm1,32(%[o])\n"
     "vaddps 64(%[o]),%%ymm2,%%ymm2\n"
     "vmovaps %%ymm2,64(%[o])\n"
     "vaddps 96(%[o]),%%ymm3,%%ymm3\n"
     "vmovaps %%ymm3,96(%[o])\n"
     "vaddps 128(%[o]),%%ymm4,%%ymm4\n"
     "vmovaps %%ymm4,128(%[o])\n"
     "vaddps 160(%[o]),%%ymm5,%%ymm5\n"
     "vmovaps %%ymm5,160(%[o])\n"
     "vaddps 192(%[o]),%%ymm6,%%ymm6\n"
     "vmovaps %%ymm6,192(%[o])\n"
     "vaddps 224(%[o]),%%ymm7,%%ymm7\n"
     "vmovaps %%ymm7,224(%[o])\n"
     "vaddps 256(%[o]),%%ymm8,%%ymm8\n"
     "vmovaps %%ymm8,256(%[o])\n"
     "vaddps 288(%[o]),%%ymm9,%%ymm9\n"
     "vmovaps %%ymm9,288(%[o])\n"
     "vaddps 320(%[o]),%%ymm10,%%ymm10\n"
     "vmovaps %%ymm10,320(%[o])\n"
     "vaddps 352(%[o]),%%ymm11,%%ymm11\n"
     "vmovaps %%ymm11,352(%[o])\n"
     : : [a]"r"(x),[b]"r"(z),[o]"r"(totals)
     : "memory","ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15");
   }
   _Pragma("GCC unroll 12")
   for(int t=0;t<12;t++){
    V acc=bins[0][t];
    if(r)acc=ADD(acc,stacks[ii/6][t]);
    if(r!=256)stacks[ii/6][t]=acc;
    else STORE(c+(i+t/2)*ORDER+j+(t%2)*8,acc);
   }
  }
 }
}
}
/* Upward-rounded unsigned cost in 1/256 units. For a normal x,
 * |x| = mantissa * 2^(exponent-150). No floating checks under DAZ. */
static __attribute__((cold,noinline)) int g4_admit(const float *a,const float *b){
 unsigned left[512]={0},sum=0;
 for(int i=0;i<512;i++)for(int k=0;k<512;k++){
  unsigned z=g4_bits(a+i*512+k)&0x7fffffffu;
  if(z>left[k])left[k]=z;
 }
 for(int k=0;k<512;k++){
  unsigned x=left[k],y=0;
  for(int j=0;j<512;j++){
   unsigned z=g4_bits(b+k*512+j)&0x7fffffffu;
   if(z>y)y=z;
  }
  if(x>=0x6f800000u||y>=0x6f800000u)return 0;
  if(x<0x800000u||y<0x800000u){sum++;continue;}
  int r=292-(int)(x>>23)-(int)(y>>23);
  if(r<=24)return 0;
  if(r>=54){sum++;continue;}
  unsigned q=(k&255)>>4;
  unsigned w=16-(k&15)+(q?16-q:15)+1;
  uint64_t p=(uint64_t)((x&0x7fffff)|0x800000)*((y&0x7fffff)|0x800000)*w;
  sum+=(unsigned)(1+((p-1)>>r));
  if(sum>4194304)return 0;
 }
 return sum<=4194304;
}
static __attribute__((cold,noinline)) void g4_recover(const float *a,const float *b,float *c){
 if(g4_admit(a,b))direct(a,b,c);
 else g4_fallback(a,b,c,512,512,512);
}

#endif
void challenge_gemm(const float *A,const float *B,float *C,int m,int n,int k){
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
if(m==ORDER && n==ORDER && k==ORDER){
float bound=0;uint32_t cap[2];
int ok=compatible(A,B,&bound,cap);
if(ok>0 && !panel_risk(A,B)&&!growth(A,B)){
if(outer512(A,B,C,bound,cap)==0)return;
}
g4_recover(A,B,C);return;
}
#endif
g4_fallback(A,B,C,m,n,k);
}
