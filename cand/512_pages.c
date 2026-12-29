/* Terry-Ding (MIT). From our own #33941. New: the private scratch arena is populated and
 * collapsed to 2 MiB pages once, before its first use, instead of only being hinted.
 * Hints stay on our own workspace; the caller's A, B and C pages are never touched. */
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
static __attribute__((noinline, cold)) void cj_n512_v6_fallback(
const float * restrict A, const float * restrict B, float * restrict C,
int M, int N, int K) {
if (M <= 0 || N <= 0) return;
if (K <= 0) {
for (size_t i = 0; i < (size_t)M * (size_t)N; ++i) C[i] = 0.0f;
return;
}
for (int i = 0; i < M; ++i) {
float *c_row = C + (size_t)i * (size_t)N;
for (int j = 0; j < N; ++j) c_row[j] = 0.0f;
for (int k = 0; k < K; ++k) {
float a = A[(size_t)i * (size_t)K + (size_t)k];
const float *b_row = B + (size_t)k * (size_t)N;
for (int j = 0; j < N; ++j) c_row[j] += a * b_row[j];
}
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
#define T31_ROW(I, OFF) do { \
const float *src = x + (I) * s + j; \
V v = _mm256_loadu_ps(src); if (neg) v -= _mm256_loadu_ps(neg+(I)*528+j); \
__asm__("" : "+x"(v)); \
V b = _mm256_loadu_ps(src + H * s); if (neg) b -= _mm256_loadu_ps(neg+((I)+H)*528+j); \
_mm256_store_ps(panel + (OFF), b); \
V u = _mm256_sub_ps(b, v); \
_mm256_store_ps(d + (OFF), u); \
_mm256_store_ps(y + (OFF), _mm256_sub_ps(v, _mm256_load_ps(y + (OFF)))); \
} while (0)
#define T31_PAIR(I, OFF, E, F, G) do { \
const float *src = x + (I) * s + j; \
V v0 = _mm256_loadu_ps(src), v1 = _mm256_loadu_ps(src + s); \
if (neg) { v0 -= _mm256_loadu_ps(neg+(I)*528+j); v1 -= _mm256_loadu_ps(neg+((I)+1)*528+j); } \
__asm__("" : "+x"(v0), "+x"(v1)); \
V b0 = _mm256_loadu_ps(src + H * s), b1 = _mm256_loadu_ps(src + (H + 1)*s); \
if (neg) { b0 -= _mm256_loadu_ps(neg+((I)+H)*528+j); b1 -= _mm256_loadu_ps(neg+((I)+H+1)*528+j); } \
_mm256_store_ps(panel + (OFF), b0); _mm256_store_ps(panel + (OFF) + 8, b1); \
__asm__("" : "+x"(b0), "+x"(b1)); \
(G) = _mm256_fnmadd_ps(b0, b1, (G)); \
V u0 = _mm256_sub_ps(b0, v0); \
V u1 = _mm256_sub_ps(b1, v1); \
(E) = _mm256_fnmadd_ps(u0, u1, (E)); \
_mm256_store_ps(d + (OFF), u0); _mm256_store_ps(d + (OFF) + 8, u1); \
V w0 = _mm256_sub_ps(v0, _mm256_load_ps(y + (OFF))); \
V w1 = _mm256_sub_ps(v1, _mm256_load_ps(y + (OFF) + 8)); \
(F) = _mm256_fnmadd_ps(w0, w1, (F)); \
_mm256_store_ps(y + (OFF), w0); _mm256_store_ps(y + (OFF) + 8, w1); \
} while (0)
static inline __attribute__((always_inline)) void t31_impl(
const float * restrict x, int ld, float *restrict panel, float * restrict y, float * restrict bias, const float *restrict neg) {
const ptrdiff_t s = ld;
for (int base=0; base<32; base+=16) {
V e0=_mm256_setzero_ps(),e1=e0,f0=e0,f1=e0,h0=e0,h1=e0;
float *restrict d=Bp;
_Pragma("GCC unroll 1")
for (int g=0; g<H/2; g+=2) {
int j=base;
T31_ROW(64+g,base); T31_ROW(65+g,64+base);
T31_PAIR(g,32+4*base,e0,f0,h0);
j+=8;
T31_ROW(64+g,8+base); T31_ROW(65+g,72+base);
T31_PAIR(g,48+4*base,e1,f1,h1);
d+=128; y+=128; panel+=128;
}
_mm256_store_ps(panel+base,h0); _mm256_store_ps(panel+base+8,h1);
_mm256_store_ps(ne_buf+base,e0); _mm256_store_ps(ne_buf+base+8,e1);
_mm256_store_ps(bias+base,f0); _mm256_store_ps(bias+base+8,f1);
y-=4096; panel-=4096;
}
}
static __attribute__((noinline, hot, aligned(64), optimize("Os"))) void prep_b_t31_save(
const float *x, int ld, float *panel, float *y, float *bias) {
t31_impl(x,ld,panel,y,bias,NULL);
}
#undef T31_ROW
#undef T31_PAIR
_Static_assert(PBUF % 16 == 0, "A panel alignment");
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
"addq $8, %[ap]\n\t" "testb $32, %b[ap]\n\t" "jz 1b\n\t" "addq $96, %[ap]\n\t" "decl %k[gc]\n\t" "jnz 1b\n\t"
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
"testb $32, %b[ap]\n\t" "jz 1b\n\t" "addq $96, %[ap]\n\t" "decl %k[gc]\n\t" "jnz 1b\n\t" \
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
PK_FIRST(first_copy,PK_COPY,PK_SEC,PK_NOTHING,PK_RAW_STEP,"",PK_NOTHING)
PK_FIRST(first_panel,PK_PANEL,PK_PANEL,PK_NOTHING,"","",PK_NOTHING)
#undef PK_FIRST
#define D16_FMA(B,C,D) \
"vfmadd231ps %%ymm" #B ", %%ymm12, %%ymm" #C "\n\t" \
"vfmadd231ps %%ymm" #B ", %%ymm13, %%ymm" #D "\n\t"
#define D16_PACK(O,B,T) \
"vmovaps %%ymm" #B ", " #O "(%[d])\n\t" \
"vsubps " #O "(%[y]), %%ymm" #B ", %%ymm" #T "\n\t" \
"vmovaps %%ymm" #T ", " #O "(%[y])\n\t"
#define D16_STD(O,B,T) \
"vmovaps %%ymm" #B ", " #O "(%[d],%[off])\n\t" \
"vsubps " #O "(%[y],%[off]), %%ymm" #B ", %%ymm" #T "\n\t" \
"vmovaps %%ymm" #T ", " #O "(%[y],%[off])\n\t"
#define D16_BCAST(O) \
"vbroadcastss " #O "(%[ap]), %%ymm12\n\t" \
"vbroadcastss 32+" #O "(%[ap]), %%ymm13\n\t"
#define D16_HALF(COL,S) do { \
const float *xp=src+(COL), *xs=xp+64*ld, *ap=a; \
float *d=Bp+32+4*(COL), *y=ydst+32+4*(COL); \
uint64_t gc=8; \
__asm__ __volatile__( \
"vxorps %%xmm0, %%xmm0, %%xmm0\n\t" \
"vxorps %%xmm1, %%xmm1, %%xmm1\n\t" \
"vxorps %%xmm2, %%xmm2, %%xmm2\n\t" \
"vxorps %%xmm3, %%xmm3, %%xmm3\n\t" \
"vxorps %%xmm4, %%xmm4, %%xmm4\n\t" \
"vxorps %%xmm5, %%xmm5, %%xmm5\n\t" \
"vxorps %%xmm6, %%xmm6, %%xmm6\n\t" \
"vxorps %%xmm7, %%xmm7, %%xmm7\n\t" \
".p2align 5\n\t1:\n\t" \
D16_BCAST(64) \
PK_RAW(0,xp,0,8) PK_RAW(32,xp,64,9) \
D16_FMA(8,0,2) D16_FMA(9,1,3) \
D16_PACK(0,8,10) D16_PACK(64,9,11) \
D16_BCAST(0) \
PK_RAW(0,xs,0,14) PK_RAW(32,xs,0,15) \
D16_FMA(14,0,2) D16_FMA(15,1,3) \
D16_STD(0,14,14) D16_STD(32,15,15) \
D16_BCAST(68) \
PK_RAW1(0,xp,0,14) PK_RAW1(32,xp,0,15) \
"vfnmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
"vfnmadd231ps %%ymm9, %%ymm15, %%ymm5\n\t" \
D16_FMA(14,0,2) D16_FMA(15,1,3) \
D16_PACK(32,14,14) D16_PACK(96,15,15) \
"vfnmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t" \
"vfnmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t" \
D16_BCAST(4) \
PK_RAW1(0,xs,0,14) PK_RAW1(32,xs,0,15) \
D16_FMA(14,0,2) D16_FMA(15,1,3) \
D16_STD(256,14,14) D16_STD(288,15,15) \
"addq $512, %[d]\n\t" "addq $512, %[y]\n\t" \
"leaq (%[xp],%[step],2), %[xp]\n\t" \
"leaq (%[xs],%[step],2), %[xs]\n\t" \
"addq $8, %[ap]\n\t" \
"testb $32, %b[ap]\n\t" "jz 1b\n\t" "addq $96, %[ap]\n\t" "decl %k[gc]\n\t" "jnz 1b\n\t" \
PK_ACC(0,0) PK_ACC(1,32) PK_ACC(2,128) PK_ACC(3,160) \
"vmovaps %%ymm4, 0(%[bias])\n\t" "vmovaps %%ymm5, 32(%[bias])\n\t" \
"vmovaps %%ymm6, 0(%[ybias])\n\t" "vmovaps %%ymm7, 32(%[ybias])\n\t" \
"vmovaps %%ymm0, 0(%[out])\n\t" "vmovaps %%ymm1, 32(%[out])\n\t" \
"vmovaps %%ymm2, 128(%[out])\n\t" "vmovaps %%ymm3, 160(%[out])\n\t" \
: [xp]"+&r"(xp),[xs]"+&r"(xs),[ap]"+&r"(ap),[d]"+&r"(d),[y]"+&r"(y),[gc]"+&r"(gc) \
: [off]"r"((ptrdiff_t)(S)),[out]"r"(out+(COL)),[bias]"r"(ne_buf+(COL)),[ybias]"r"(ybias+(COL)),[step]"r"((ptrdiff_t)ld*4) \
: "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7", \
"ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"); \
} while (0)
static __attribute__((noinline, hot, aligned(64))) void first_dual(float *out, const float *src, int ld,
const float *a, float *ydst, float *ybias) {
_Pragma("GCC unroll 1")
for (int col=0; col<32; col+=16)
D16_HALF(col,-128-12*col);
}
#define PFHD "prefetcht0 (%[pf])\n\t" "prefetcht0 (%[pf],%[pfstep])\n\t" "leaq (%[pf],%[pfstep],2), %[pf]\n\t"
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
A(6,0,5)A(5,3,5)A(7,2,4)A(4,1,4)F(14,4,6)L(4,V+128)A(2,2,4)L(6,V+160)A(3,3,6)A3(0,0,6)Ld(6,V-32)A3(1,1,4)Kd(4,W+4)F(10,7,5)F(15,1,0)F(11,2,3) \
L3(3,V+32)L(1,V-64)K(0,Y+96)K(5,W+36)L(7,V+0)F(12,5,1)F(8,4,1)F(9,4,6)F(13,5,6)F(10,4,7)K(1,Y+100)K(2,Y+68)F(14,5,7)F(15,5,3)F(11,4,3)Kd(3,Y+64)
#define Ga(V,W,Y) \
L3(4,V-192)L3(5,V-160)A(6,1,4)A(7,0,5)A(5,2,5)A(4,3,4)F(12,6,5)F(8,4,7)L(4,V-128)Lb(5,V-96)A3(6,0,5)A3(7,3,4)F(9,7,6)K(6,W+0)K(7,W+32)A3(5,2,5) \
A(4,1,4)F(13,4,5)L(4,V-256)F(14,7,4)F(10,6,4)L3(4,V-224)F(15,7,4)F(11,6,4)L3(4,V-288)L(5,V-320)F(8,6,5)F(12,7,5)F(13,7,4)F(9,6,4)Lb(4,V+96)A3(5,2,4) \
A3(4,0,4)L(6,V+64)A(7,3,6)A(6,1,6)F(10,7,4)F(14,6,5)L3(4,V+160)L(5,V+128)A3(3,3,5)A(0,0,4)K(6,W+36)Lb(7,V-64)A3(2,2,4)A(1,1,5)F(11,3,0)F(15,1,2) \
Lb(1,V-32)K(3,W+4)K(0,Y+64)L(4,V+32)F(9,3,1)F(8,3,7)F(12,6,7)F(13,6,1)K(1,Y+100)K(2,Y+96)Ld(5,V+0)F(10,3,5)F(14,6,5)F(11,3,4)F(15,6,4)K(3,Y+68)
#define Gz(V,W,Y) \
L3(4,V-192)L3(5,V-160)A3(6,3,4)A(4,0,4)A(7,1,5)A(5,2,5)F(12,4,7)Lb(4,V-128)Lb(7,V-96)F(8,6,5)A(5,3,4)A(6,2,7)F(9,5,6)A3(4,0,4)K(5,W+32)K(6,W+0) \
A3(7,1,7)F(13,4,7)L(4,V-256)F(14,5,4)F(10,6,4)L(4,V-224)F(15,5,4)F(11,6,4)L(4,V-288)L3(7,V-320)F(8,6,7)F(12,5,7)F(13,5,4)F(9,6,4)L(4,V+96)L(5,V+64) \
A3(6,1,4)A(4,2,4)A(7,0,5)A(5,3,5)F(14,7,6)L(6,V+160)L(7,V+128)F(10,5,4)A(4,0,7)A3(3,3,7)A(1,1,6)K(0,Y+100)L3(5,V-64)A3(2,2,6)F(15,4,1)F(11,3,2) \
L(2,V-32)L3(3,V+0)K(1,Y+96)K(4,W+36)Kd(6,W+4)F(9,6,2)F(8,6,5)F(12,4,5)F(13,4,2)L(2,V+32)F(10,6,3)F(14,4,3)F(15,4,2)F(11,6,2)K(2,Y+64)K(3,Y+68)
__asm__(".text\n"
".p2align 7\np128_store:\n"
"add $320,%rdi\n"X(0,0)X(1,4)N(4,0)U(8,4,0)U(12,4,1)N(4,32)U(9,4,0)U(13,4,1)N(4,64)U(10,4,0)U(14,4,1)N(4,96)U(11,4,0)U(15,4,1)".byte 0xe9\n.long 1f-.-4\n.fill 79,1,0xcc\n1:\nmovl $4,%eax\n"K(0,96)K(1,100)K(2,68)Kd(3,64)"2:\n"
Gs(0,0,8)Gs(512,8,16)Gs(1024,16,24)Gs(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n" Gs(0,0,8)Gs(512,8,16)Gs(1024,16,24)"decl %eax\nje 3f\n"Gs(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n""jmp 2b\n.fill 10,1,0x90\n3:\n"
L(4,1344)A3(5,2,4)L(6,1376)A(7,1,4)A(4,0,6)A(6,3,6)F(8,5,6)F(12,7,4)L(5,1408)A3(6,2,5)A(4,1,5)L3(7,1440)A3(5,0,7)F(13,4,5)Kd(4,24)A3(5,3,7)F(9,6,5)
L(7,1312)L(5,1280)Kd(6,56)F(10,4,5)F(14,6,5)"prefetcht0 320(%rdx)\n"F(15,6,7)L(5,1216)F(12,6,5)F(11,4,7)L(7,1248)F(13,6,7)F(9,4,7)L(6,1632)L(7,1600)
F(8,4,5)A(4,0,6)A3(5,2,7)A(6,3,6)F(10,5,6)A(5,1,7)L3(6,1696)L(7,1568)F(14,5,4)"prefetcht0 384(%rdx)\n"L3(4,1664)A3(5,3,6)A3(3,2,4)Kd(2,60)A3(0,0,6)
K(6,28)F(11,6,7)F(11,3,5)F(15,2,7)L3(3,1472)L3(5,1504)F(8,6,3)A3(7,1,4)Sb(11,96)L3(1,1536)F(14,2,1)Xd(4,8)F(9,6,5)S(14,192)F(12,2,3)S(12,128)N(3,0)
F(10,6,1)Sd(8,0)F(13,2,5)U(8,3,4)Xd(1,12)N3(6,96)Nd(2,64)S3(9,32)U3(12,3,1)U3(14,2,1)F(15,7,0)S(10,64)U(10,2,4)S(13,160)N3(5,32)U3(13,5,1)U(11,6,4)
S(15,224)U3(9,5,4)U(15,6,1)"add $-14336,%rdi\n""add $128,%rcx\n""add $8,%r8\n""add $256,%rdx\n""decl %r9d\njne 1b\nret\n"
".p2align 7\np128_add:\n"
"add $320,%rdi\n"X(0,0)X(1,4)N(4,0)U(8,4,0)U(12,4,1)N(4,32)U(9,4,0)U(13,4,1)N(4,64)U(10,4,0)U(14,4,1)N(4,96)U(11,4,0)U(15,4,1)".byte 0xe9\n.long 1f-.-4\n.fill 112,1,0xcc\n1:\nmovl $8,%eax\n"K(0,64)K(1,100)K(2,96)K(3,68)"2:\n"
Ga(0,0,8)Ga(512,8,16)Ga(1024,16,24)"decl %eax\nje 3f\n"Ga(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n""jmp 2b\n.fill 12,1,0x90\n3:\n"
L3(4,1344)L3(5,1376)A3(6,1,4)A3(7,3,4)A(4,2,5)F(12,6,4)L3(4,1408)L3(6,1440)"prefetcht0 256(%rdx)\n"A(5,0,5)"prefetcht0 384(%rdx)\n"F(8,7,5)A(5,1,4)
A3(7,2,6)A3(4,3,4)F(13,5,7)L(5,1312)Pb(8,0)A(7,0,6)Kd(6,24)F(9,4,7)L(4,1280)F(11,6,5)F(10,6,4)Kd(7,56)F(14,7,4)L3(4,1248)F(15,7,5)L(5,1216)F(9,6,4)
F(8,6,5)L(6,1632)F(12,7,5)A(5,0,6)A3(6,2,6)F(13,7,4)L3(4,1600)"prefetcht0 320(%rdx)\n"A(7,3,4)F(10,7,5)A3(5,1,4)F(14,5,6)L(7,1664)L3(4,1696)A(5,1,7)
A3(6,3,7)L(1,1504)P3(12,128)A(3,2,4)P(13,160)K(7,60)A3(2,0,4)L(0,1472)F(12,7,0)Kd(4,28)F(8,4,0)L3(0,1568)P(14,192)F(15,5,3)X(3,12)F(11,4,0)Nb(5,32)
P(10,64)Sd(8,0)Pd(9,32)F(9,4,1)F(13,7,1)Sb(9,32)N(1,0)S(12,128)F(15,7,0)F(11,6,2)Nd(0,64)L(2,1536)Xd(6,8)S(13,160)"prefetcht0 448(%rdx)\n"U(8,1,6)
U(9,5,6)F(10,4,2)F(14,7,2)U3(13,5,3)S(14,192)Sd(10,64)U(10,0,6)P(15,224)U(12,1,3)N(4,96)U3(14,0,3)P3(11,96)S(15,224)Sd(11,96)U3(11,4,6)U(15,4,3)
"add $-14336,%rdi\n""add $128,%rcx\n""add $8,%r8\n""add $256,%rdx\n""decl %r9d\njne 1b\nret\n"
".p2align 7\np128_u3:\n"
"add $320,%rdi\n"X(0,0)X(1,4)N(4,0)U(8,4,0)U(12,4,1)N(4,32)U(9,4,0)U(13,4,1)N(4,64)U(10,4,0)U(14,4,1)N(4,96)U(11,4,0)U(15,4,1)
"lea 136704(%rdx),%r10\n"".byte 0xe9\n.long 1f-.-4\n.fill 13,1,0xcc\n1:\nmovl $4,%eax\n"K(0,100)K(1,96)K(2,64)K(3,68)"2:\n"
Gz(0,0,8)Gz(512,8,16)Gz(1024,16,24)Gz(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n" Gz(0,0,8)Gz(512,8,16)Gz(1024,16,24)"decl %eax\nje 3f\n"Gz(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n""jmp 2b\n.fill 2,1,0x90\n3:\n"
"prefetchw 68608(%rdx)\n"L3(4,1344)A(5,3,4)L3(6,1376)A3(7,1,6)A3(6,2,6)A(4,0,4)F(8,5,6)F(12,4,7)L3(5,1440)L(6,1408)A(4,0,6)A(7,3,6)A(6,2,5)F(9,7,6)
L3(6,1280)Kd(7,24)A(5,1,5)F(13,4,5)L3(4,1216)F(10,7,6)K(5,56)F(14,5,6)F(8,7,4)F(12,5,4)L3(6,1312)L(4,1248)"prefetcht0 68672(%r10)\n"F(15,5,6)F(11,7,6)
L3(6,1632)F(13,5,4)A3(5,2,6)F(9,7,4)L3(4,1600)A3(7,3,4)A(6,1,6)F(10,7,5)A(5,0,4)L3(7,1696)K(4,60)F(14,5,6)K(5,28)A3(6,2,7)A(2,1,7)L3(1,1664)L(7,1504)
A(3,3,1)F(11,3,6)"prefetcht0 68800(%r10)\n"L3(3,1536)L3(6,1472)F(8,5,6)A3(0,0,1)F(15,0,2)L3(1,1568)F(11,5,1)F(14,4,3)F(9,5,7)Pd(8,0)F(13,4,7)F(12,4,6)
G(0,68352)G(2,68512)P(12,128)A(7,0,8)Qd(8,0)"prefetcht0 68608(%r10)\n"G(6,68384)F(10,5,3)G(3,68480)Td(8,0)A(5,0,8)Pb(9,32)A(0,3,12)T(5,68352)A(5,6,9)
Q(12,128)"prefetcht0 68736(%r10)\n"Q(9,32)T(12,128)A(6,6,9)P(13,160)T(6,68384)"prefetchw 68672(%rdx)\n"A(6,3,12)S3(0,68480)P(11,96)F(15,4,1)A(3,2,13)
G(0,68416)"prefetchw 64(%rdx)\n"P(10,64)S(7,68352)Q(13,160)T(9,32)A(1,0,10)T(6,68480)G(4,68448)Q(10,64)S3(1,68416)A(7,0,10)G(6,68544)A(1,2,13)
A(0,4,11)S3(5,68384)Nb(2,32)Q(11,96)"prefetcht0 576(%r10)\n"A(5,4,11)T(13,160)T(1,68512)P(15,224)S(3,68512)Xd(4,12)T(7,68416)P3(14,192)G(1,68576)
A(3,6,14)S(0,68448)A(7,1,15)Q(15,224)N3(0,0)T(5,68448)T(15,224)Q(14,192)"prefetcht0 320(%r10)\n"X(5,8)A(1,1,15)Td(11,96)S3(7,68576)U3(8,0,5)T(1,68576)
U3(13,2,4)T(14,192)T(10,64)N(7,96)U(11,7,5)Nd(1,64)U(12,0,4)S3(3,68544)A(0,6,14)U(10,1,5)U3(15,7,4)U3(9,2,5)U3(14,1,4)T(0,68544)"add $-14336,%rdi\n"
"add $128,%rcx\n""add $8,%r8\n""add $256,%rdx\n""add $256,%r10\n""decl %r9d\njne 1b\nret\n"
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
#define p128_u3(B,N,C,D,NX,LD) p128_u3a(B,N,C,A_str2,xi,64)
#define T32_LANE(O,C,D,EXTRA) \
"vmovaps " #O "(%[yp]), %%ymm14\n\t" \
"vmovaps " #O "(%[xp]), %%ymm15\n\t" \
D16_FMA(14,C,D) \
"vsubps %%ymm14, %%ymm15, %%ymm15\n\t" \
EXTRA \
"vmovaps %%ymm15, " #O "(%[yp])\n\t"
#define T32_BIAS(O,R) "vfnmadd231ps " #O "(%[yp]), %%ymm15, %%ymm" #R "\n\t"
#define T32_ROW(A,O,P,Q,R) \
D16_BCAST(A) \
T32_LANE(O,0,4,"") T32_LANE(P,1,5,"") \
T32_LANE(Q,2,6,"") T32_LANE(R,3,7,"")
static __attribute__((noinline,hot,aligned(64))) void tail_p5_t2(
float *out, const float *panel, float *py, float *bias, const float *ap) {
const float *xp=panel+32;
float *yp=py+32;
unsigned long gc=8;
__asm__ __volatile__(
"vxorps %%xmm0, %%xmm0, %%xmm0\n\t"
"vxorps %%xmm1, %%xmm1, %%xmm1\n\t"
"vxorps %%xmm2, %%xmm2, %%xmm2\n\t"
"vxorps %%xmm3, %%xmm3, %%xmm3\n\t"
"vxorps %%xmm4, %%xmm4, %%xmm4\n\t"
"vxorps %%xmm5, %%xmm5, %%xmm5\n\t"
"vxorps %%xmm6, %%xmm6, %%xmm6\n\t"
"vxorps %%xmm7, %%xmm7, %%xmm7\n\t"
"vxorps %%xmm8, %%xmm8, %%xmm8\n\t"
"vxorps %%xmm9, %%xmm9, %%xmm9\n\t"
"vxorps %%xmm10, %%xmm10, %%xmm10\n\t"
"vxorps %%xmm11, %%xmm11, %%xmm11\n\t"
".p2align 5\n\t1:\n\t"
T32_ROW(64,0,64,256,320)
T32_ROW(0,-128,-96,-64,-32)
D16_BCAST(68)
T32_LANE(32,0,4,T32_BIAS(0,8))
T32_LANE(96,1,5,T32_BIAS(64,9))
T32_LANE(288,2,6,T32_BIAS(256,10))
T32_LANE(352,3,7,T32_BIAS(320,11))
T32_ROW(4,128,160,192,224)
"addq $512, %[xp]\n\t" "addq $512, %[yp]\n\t"
"addq $8, %[ap]\n\t" "testb $32, %b[ap]\n\t" "jz 1b\n\t" "addq $96, %[ap]\n\t" "decl %k[gc]\n\t" "jnz 1b\n\t"
"vmovaps %%ymm8, 0(%[bias])\n\t" "vmovaps %%ymm9, 32(%[bias])\n\t"
"vmovaps %%ymm10, 64(%[bias])\n\t" "vmovaps %%ymm11, 96(%[bias])\n\t"
"vmovaps %%ymm0, 0(%[out])\n\t" "vmovaps %%ymm1, 32(%[out])\n\t"
"vmovaps %%ymm2, 64(%[out])\n\t" "vmovaps %%ymm3, 96(%[out])\n\t"
"vmovaps %%ymm4, 128(%[out])\n\t" "vmovaps %%ymm5, 160(%[out])\n\t"
"vmovaps %%ymm6, 192(%[out])\n\t" "vmovaps %%ymm7, 224(%[out])\n\t"
: [xp]"+&r"(xp),[yp]"+&r"(yp),[ap]"+&r"(ap),[gc]"+&r"(gc)
: [out]"r"(out),[bias]"r"(bias)
: "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
"ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory");
}
#undef T32_ROW
#undef T32_BIAS
#undef T32_LANE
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
static __attribute__((noinline,hot,aligned(64),optimize("O2"))) void sa_s312(
float *restrict a, float *restrict b, const float *restrict c) {
for (int r = 0; r < H; r += 2) {
V z = _mm256_setzero_ps(), p=z, q=z, t=z, d=z;
_Pragma("GCC unroll 1")
for (int i = r*H; i < (r+2)*H; i += 64) {
V x = _mm256_load_ps(c+i+16), y = _mm256_load_ps(c+i+24);
V u = _mm256_load_ps(b+i+16), v = _mm256_load_ps(b+i+24);
__asm__("" : "+x"(x), "+x"(y), "+x"(u), "+x"(v));
t = sa_dot(x,y,t);
V f = _mm256_add_ps(u,x), g = _mm256_add_ps(v,y);
V a0 = _mm256_load_ps(a+i+16), a1 = _mm256_load_ps(a+i+24);
V m = _mm256_sub_ps(a0,u), n = _mm256_sub_ps(a1,v);
_mm256_store_ps(b+i+16,m); _mm256_store_ps(b+i+24,n);
_mm256_store_ps(a+i+16,f); _mm256_store_ps(a+i+24,g);
p = sa_dot(m,n,p);
V s0 = _mm256_sub_ps(f,a0), s1 = _mm256_sub_ps(g,a1);
_mm256_store_ps(A_str2+i+16,s0);
_mm256_store_ps(A_str2+i+24,s1);
q = sa_dot(f,g,q);
d = sa_dot(s0,s1,d);
_Pragma("GCC unroll 2")
for (int h = i; h < i+16; h += 8) {
V w = _mm256_load_ps(b+h), x0 = _mm256_load_ps(a+h);
V s1 = _mm256_add_ps(w,_mm256_load_ps(c+h));
_mm256_store_ps(b+h,_mm256_sub_ps(x0,w));
_mm256_store_ps(a+h,s1);
_mm256_store_ps(A_str2+h,_mm256_sub_ps(s1,x0));
}
V x2 = _mm256_load_ps(c+i+48), y2 = _mm256_load_ps(c+i+56);
V u2 = _mm256_load_ps(b+i+48), v2 = _mm256_load_ps(b+i+56);
__asm__("" : "+x"(x2), "+x"(y2), "+x"(u2), "+x"(v2));
t = sa_dot(x2,y2,t);
V f2 = _mm256_add_ps(u2,x2), g2 = _mm256_add_ps(v2,y2);
V a02 = _mm256_load_ps(a+i+48), a12v = _mm256_load_ps(a+i+56);
V m2 = _mm256_sub_ps(a02,u2), n2 = _mm256_sub_ps(a12v,v2);
_mm256_store_ps(b+i+48,m2); _mm256_store_ps(b+i+56,n2);
_mm256_store_ps(a+i+48,f2); _mm256_store_ps(a+i+56,g2);
p = sa_dot(m2,n2,p);
V s02 = _mm256_sub_ps(f2,a02), s12 = _mm256_sub_ps(g2,a12v);
_mm256_store_ps(A_str2+i+48,s02);
_mm256_store_ps(A_str2+i+56,s12);
q = sa_dot(f2,g2,q);
d = sa_dot(s02,s12,d);
_Pragma("GCC unroll 2")
for (int h = i+32; h < i+48; h += 8) {
V w = _mm256_load_ps(b+h), x0 = _mm256_load_ps(a+h);
V s1 = _mm256_add_ps(w,_mm256_load_ps(c+h));
_mm256_store_ps(b+h,_mm256_sub_ps(x0,w));
_mm256_store_ps(a+h,s1);
_mm256_store_ps(A_str2+h,_mm256_sub_ps(s1,x0));
}
}
sa_twins(POOL.x7+r,POOL.x3+r,p,q);
sa_twins(xi+r,POOL.x4+r,d,t);
}
}
static __attribute__((noinline,hot,aligned(64),optimize("O2"))) void sa_tail(const float *restrict a12) {
for (int r=0; r<H; r+=2) {
V p[2]={0}, q[2]={0};
_Pragma("GCC unroll 1")
for(int j=r*H;j<(r+2)*H;j+=64) {
#define SA_TAIL_BLK(OFF,B) { int i=j+(OFF); \
V u=_mm256_load_ps(a12+i+16),v=_mm256_load_ps(a12+i+24); \
V f=u-_mm256_load_ps(A_str2+i+16),g=v-_mm256_load_ps(A_str2+i+24); \
_mm256_store_ps(A_str2+i+16,f); _mm256_store_ps(A_str2+i+24,g); \
p[B]=sa_dot(u,v,p[B]); q[B]=sa_dot(f,g,q[B]); \
for(int h=i; h<i+16; h+=8) \
_mm256_store_ps(A_str2+h,_mm256_load_ps(a12+h)-_mm256_load_ps(A_str2+h)); }
SA_TAIL_BLK(0,0)
SA_TAIL_BLK(32,1)
#undef SA_TAIL_BLK
}
sa_twins(POOL.x2+r,xi+r,(p[0]+p[1]),(q[0]+q[1]));
}
}
static __attribute__((noinline, noclone, hot, aligned(64), optimize("O2"))) void wino256(
float *A, const float *B, int lb, float *C,
const float *next_b, int next_lb, const float *p1xi) {
float *a11 = A, *a12 = A + SAQ;
float *a21 = A + 2*SAQ, *a22 = a21 + SAQ;
const float *b11 = B, *b12 = B + H, *b21 = B + H * lb;
float *c11 = C, *c12 = C + RT, *c21 = C + DN, *c22 = c21 + RT;
for (int j = H - 32; j >= 0; j -= 32) {
float *py = Y[j / 32], *pny = ny[j / 32];
first_copy(c11+CP(j/32), b11+j, lb, a11, py, pny, NULL, NULL);
p128_store(py, pny, c11+CP(j/32) + 2*PAD_STRIDE, j ? b11 + j - 32 : b12 + H - 32, lb, a11+2*H, p1xi+2, 63);
}
sa_s312(a11, a21, a22);
for (int j = H - 32; j >= 0; j -= 32) {
prep_b_t31_save(b12 + j, lb, POOL.saved22[j/32], Y[j / 32], ny[j / 32]);
p128_store(Bp, ne_buf, c21+CP(j/32), j > 0 ? b12 + j - 32 : Y[0], j > 0 ? lb : 32, a21, POOL.x7, 64);
}
for (int j = 0; j < H; j += 32) {
p128_store(Y[j/32], ny[j/32], c22+CP(j/32), POOL.saved22[j/32], 32, a11, POOL.x3, 63);
tail_p5_t2(c22+CP(j/32)+126*PAD_STRIDE, POOL.saved22[j/32], Y[j/32], ny[j/32], a11+126*H);
}
for (int j = H-32; j>=0; j-=32) {
p128_u3(Y[j/32], ny[j/32], c11+CP(j/32), c21+CP(j/32),
j ? Y[j/32-1] : a12, 32);
}
sa_tail(a12);
for (int j = 0; j<H; j+=32) {
float *panel = POOL.saved22[j/32];
p128_add(panel, panel+H*32, c12+CP(j/32),
j<96 ? POOL.saved22[j/32+1] : b21, j<96 ? 32 : lb, A_str2, xi, 64);
}
for (int j = 0; j<H; j+=32) {
first_dual(c11+CP(j/32), b21+j, lb, a12, Y[j/32], ny[j/32]);
p128_add(Bp, ne_buf, c11+CP(j/32) + 2*PAD_STRIDE, j + 32 < H ? b21 + j + 32 : Y[3], j + 32 < H ? lb : 32, a12+2*H, POOL.x2+2, 63);
}
for (int j = H - 32; j >= 0; j -= 32) {
p128_add(Y[j / 32], ny[j / 32], c21+CP(j/32), j > 0 ? Y[j / 32 - 1] : next_b, j > 0 ? 32 : next_lb, a22, POOL.x4, 64);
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
static inline int sa_base(int i,int h) {
return ((i>>7)*2+(h>>7))*SAQ+(i&126)*H+(i&1)*8+((h&64)?0:16);
}
static inline __attribute__((always_inline)) void put_sa(float (*S)[PBUF],int o,V a,V b,V c,V d) {
V u=c+d, v=u-a;
_mm256_store_ps(S[QA0]+o,u);
_mm256_store_ps(S[QA1]+o,v);
_mm256_store_ps(S[QA2]+o,a-c);
_mm256_store_ps(S[QA3]+o,(b-v)*0.5f);
_mm256_store_ps(S[QA4]+o,d);
_mm256_store_ps(S[QA5]+o,a);
_mm256_store_ps(S[QA6]+o,b);
}
static __attribute__((noinline, hot, noclone, aligned(64), optimize("O2"))) uint32_t packed_sums_a(
const float *restrict X, int ld, float (*restrict S)[PBUF]) {
__m256i top=_mm256_setzero_si256();
for (int i = 0; i < 256; i += 2) {
const int sums = i > 0 && i < H;
if (sums) {
V z = _mm256_setzero_ps(), acc[7] = {z,z,z,z,z,z,z};
_Pragma("GCC unroll 1")
for(int j=0;j<64;j+=8) {
const float *p=X+i*ld+j;
int off=i*H+4*j+16;
#define EMIT_PAIR(K,U,VV) do { \
_mm256_store_ps(S[QA##K]+off,U); _mm256_store_ps(S[QA##K]+off+8,VV); \
acc[K]=sa_dot(U,VV,acc[K]); \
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
V m=(b-v)*0.5f, Mv=(Bb-Vv)*0.5f;
EMIT_PAIR(3,m,Mv);
#undef EMIT_PAIR
}
sa_twins(POOL.x1[0]+i, POOL.x1[1]+i, acc[0], acc[1]);
sa_twins(POOL.x1[2]+i, POOL.x1[3]+i, acc[2], acc[3]);
sa_twins(POOL.x1[4]+i, POOL.x1[5]+i, acc[4], acc[5]);
sa_finish(POOL.x1[6]+i,acc[6],z);
}
for (int h = sums ? 64 : 0; h < 256; h += 64) {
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
put_sa(S, base + (j + t)*4 + r*8, a, b, c, d);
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
"cmpq $16640, %[i]\n\tjnz 1b\n\t"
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
sa_s312(a11,a21,a22);
for (int k=3; k>=0; --k) {
float *t=b12+k*PANEL;
first_panel(c22+CP(k),t,0,a11,t,ny[k],NULL,NULL);
p128_store(t,ny[k],c22+CP(k)+2*PAD_STRIDE,k?t-PANEL:b22,32,a11+2*H,POOL.x3+2,63);
}
for (int k=0; k<4; ++k) {
packed_t23(b22+k*PANEL,b12+k*PANEL,B+k*PANEL,ny[k],a21,c21+CP(k));
p128_store(B+k*PANEL,ne_buf,c21+CP(k)+2*PAD_STRIDE,k<3?b22+(k+1)*PANEL:b12+3*PANEL,32,a21+2*H,POOL.x7+2,63);
}
for (int k=3; k>=0; --k)
p128_u3(b12+k*PANEL,ny[k],C+CP(k),c21+CP(k),k?b12+(k-1)*PANEL:a12,32);
sa_tail(a12);
for (int k=0; k<4; ++k) {
float *p=b22+k*PANEL;
p128_add(p,p+4096,c12+CP(k),k<3?p+PANEL:b21,32,A_str2,xi,64);
}
for (int k=0; k<4; ++k) {
float *p=b21+k*PANEL;
first_panel_dual(C+CP(k),p,b12+k*PANEL,ny[k],a12);
p128_add(p,p+4096,C+CP(k)+2*PAD_STRIDE,k<3?p+PANEL:b12+3*PANEL,32,a12+2*H,POOL.x2+2,63);
}
for (int k=3; k>=0; --k)
p128_add(b12+k*PANEL,ny[k],c21+CP(k),k?b12+(k-1)*PANEL:next_b,k?32:next_lb,a22,POOL.x4,64);
}
static inline __attribute__((always_inline)) __m256i pack_t1_pair(
const float *x, float (*S)[PBUF], int o, __m256i top,float *restrict Z) {
const size_t q=256*512;
V a=_mm256_loadu_ps(x), b=_mm256_loadu_ps(x+256);
V c=_mm256_loadu_ps(x+q), d=_mm256_loadu_ps(x+q+256);
V t1=b-a, t2=d-t1;
_mm256_store_ps(S[QB0]+o,t1);
_mm256_store_ps(S[QB1]+o,t2);
_mm256_store_ps(S[QB2]+o,d-b);
_mm256_store_ps(S[QB3]+o,(t2-c)*0.5f);
_mm256_store_ps(S[QB4]+o,a);
_mm256_store_ps(S[QB5]+o,c);
_mm256_store_ps(Z+o,d);
V e=_mm256_loadu_ps(x+128), f=_mm256_loadu_ps(x+384), g=_mm256_loadu_ps(x+q+128), h=_mm256_loadu_ps(x+q+384);
TOP4(e,f,g,h);
e-=a; f-=b; g-=c; h-=d;
__asm__("" : "+x"(e), "+x"(f), "+x"(g), "+x"(h));
o+=4*PANEL;
V u1=f-e, u2=h-u1;
_mm256_store_ps(S[QB0]+o,u1);
_mm256_store_ps(S[QB1]+o,u2);
_mm256_store_ps(S[QB2]+o,h-f);
_mm256_store_ps(S[QB3]+o,(u2-g)*0.5f);
_mm256_store_ps(S[QB4]+o,e);
_mm256_store_ps(S[QB5]+o,g);
_mm256_store_ps(Z+o,h);
TOP4(a,b,c,d);
return top;
}
static __attribute__((noinline,hot,aligned(64))) uint32_t pack_right(const float *restrict X, float (*restrict S)[PBUF],float *restrict Z) {
const ptrdiff_t s = 512, q = (ptrdiff_t)256 * s;
__m256i top=_mm256_setzero_si256();
for (int i=0; i<H; ++i) {
const float *x=X+i*s;
int off=((i&63)/2)*128;
for (int k=0; k<4; ++k) {
_Pragma("GCC unroll 1")
for (int h=0; h<32; h+=8) {
int j=k*32+h;
int z=j+2*s+(h&8)*(s/8)-(h&8);
for (int m=0; m<512; m+=128) {


}
if (i<64) {
int d=off+k*PANEL+32+(h&16)*4+(h&8)*2;
top=pack_t1_pair(x+j,S,d,top,Z);
top=pack_t1_pair(x+j+s,S,d+8,top,Z);
} else {
top=pack_t1_pair(x+j,S,off+k*PANEL+(i&1)*64+h,top,Z);
}
}
}
if (i<64) ++i;
}
for (int i = H; i < 256; i++) {
const float *x11 = X + (size_t)i * s, *x12 = x11 + 256, *x21 = x11 + q, *x22 = x21 + 256;
const int pfr = (i + 1 < 256);
{
int off = (i / H) * 8 * PANEL + ((i & 63) / 2) * 128;
if (!(i & 64)) {
for (int k = 0; k < 8; ++k) {
_Pragma("GCC unroll 1")
for (int h = 0; h < 32; h += 8) {
int j = k*32+h;
int z = j + 2*s + (h & 8) * (s/8) - (h & 8);




int d = off + k*PANEL + 32 + (h & 16)*4 + (h & 8)*2;
V u = _mm256_loadu_ps(x12+j), v = _mm256_loadu_ps(x12+j+s);
V l = _mm256_loadu_ps(x11+j), r = _mm256_loadu_ps(x11+j+s);
V a = _mm256_sub_ps(u,l);
V b = _mm256_sub_ps(v,r);
_mm256_store_ps(S[QB0]+d,a); _mm256_store_ps(S[QB0]+d+8,b);
V w = _mm256_loadu_ps(x22+j), x = _mm256_loadu_ps(x22+j+s);
_mm256_store_ps(Z+d,w);_mm256_store_ps(Z+d+8,x);
_mm256_store_ps(S[QB4]+d,l); _mm256_store_ps(S[QB4]+d+8,r);
V g = _mm256_loadu_ps(x21+j), y = _mm256_loadu_ps(x21+j+s);
_mm256_store_ps(S[QB5]+d,g); _mm256_store_ps(S[QB5]+d+8,y);
V c = _mm256_sub_ps(w,a), e = _mm256_sub_ps(x,b);
_mm256_store_ps(S[QB1]+d,c); _mm256_store_ps(S[QB1]+d+8,e);
_mm256_store_ps(S[QB2]+d,_mm256_sub_ps(w,u));
_mm256_store_ps(S[QB2]+d+8,_mm256_sub_ps(x,v));
_mm256_store_ps(S[QB3]+d,_mm256_sub_ps(c,g)*0.5f);
_mm256_store_ps(S[QB3]+d+8,_mm256_sub_ps(e,y)*0.5f);
TOP4(l,r,u,v); TOP4(g,y,w,x);
}
}
++i;
continue;
}
off += (i & 1) * 64;
for (int k = 0; k < 8; ++k) {
int j = k * 32;
if (pfr) for (int z = j; z < j + 32; z += 16) {




}
#define PACK_T(J,D) do { \
V b11 = _mm256_loadu_ps(x11+j+(J)), b12 = _mm256_loadu_ps(x12+j+(J)); \
V b21 = _mm256_loadu_ps(x21+j+(J)), b22 = _mm256_loadu_ps(x22+j+(J)); \
V t1 = _mm256_sub_ps(b12,b11), t2 = _mm256_sub_ps(b22,t1); \
_mm256_store_ps(S[QB4]+k*PANEL+off+(D),b11); \
_mm256_store_ps(Z+k*PANEL+off+(D),b22); _mm256_store_ps(S[QB5]+k*PANEL+off+(D),b21); \
_mm256_store_ps(S[QB0]+k*PANEL+off+(D),t1); \
_mm256_store_ps(S[QB1]+k*PANEL+off+(D),t2); \
_mm256_store_ps(S[QB2]+k*PANEL+off+(D),_mm256_sub_ps(b22,b12)); \
_mm256_store_ps(S[QB3]+k*PANEL+off+(D),_mm256_sub_ps(t2,b21)*0.5f); \
TOP4(b11,b12,b21,b22); \
} while (0)
PACK_T(0,0); PACK_T(8,8); PACK_T(16,16); PACK_T(24,24);
#undef PACK_T
}
}
}
return top_lane(top);
}
__attribute__((hot, aligned(64))) static int outer512(const float *A, const float *B, float *C,float bound) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
static int hp; if(!hp){hp=1; madvise(&POOL4M,sizeof POOL4M,MADV_HUGEPAGE);madvise(&POOL4M,sizeof POOL4M,23);madvise(&POOL4M,sizeof POOL4M,25);}
#endif
const int ldb = 512;
float *Z=C+(((0-(uintptr_t)C)&63)/sizeof(float))+176;
_Static_assert(176+16+16*PANEL<=512*512,"panel allocation");
const uint32_t a=packed_sums_a(A,512,POOL.q),b=pack_right(B,POOL.q,Z);
if (__builtin_expect(a-1u>=0x7f7fffffu || b-1u>=0x7f7fffffu, 0)) return 1;
if((a-b+0x400000u)>0x800000u)return 1;
const float *b21 = B+256*512;
packed256(POOL.q[QA0], POOL.q[QB0], POOL.q[Q_P], POOL.q[QB1]+3*PANEL, 32, POOL.x1[0]);
packed256(POOL.q[QA1], POOL.q[QB1], POOL.q[QA0], POOL.q[QB2]+3*PANEL, 32, POOL.x1[1]);
packed256(POOL.q[QA2], POOL.q[QB2], POOL.q[QB0], Z+3*PANEL, 32, POOL.x1[2]);
packed256(POOL.q[QA3], Z, POOL.q[QA1], POOL.q[QB3]+3*PANEL, 32, POOL.x1[3]);
packed256(POOL.q[QA4], POOL.q[QB3], POOL.q[QA3], POOL.q[QB4]+3*PANEL, 32, POOL.x1[4]);
packed256(POOL.q[QA5], POOL.q[QB4], POOL.q[QA2], POOL.q[QB5]+3*PANEL, 32, POOL.x1[5]);
packed256(POOL.q[QA6], POOL.q[QB5], POOL.q[QB2], POOL.q[QA2],       32, POOL.x1[6]);
const float * restrict P1 = POOL.q[QA2], * restrict P2 = POOL.q[QB2], * restrict P3 = POOL.q[QA1];
const float * restrict P4 = POOL.q[QA3], * restrict P5 = POOL.q[Q_P],  * restrict P6 = POOL.q[QA0], * restrict P7 = POOL.q[QB0];
const ptrdiff_t sc = 512, q_c = 256 * sc;
__m256i top=_mm256_setzero_si256();
for(int j=0;j<256;j+=32)for(int i=0;i<256;i+=1){
int off=CIDX(i,j);
if(i%128+2<=128){
int v=off+32;
for(int l=0;l<32;l+=16){
__builtin_prefetch(P1+v+l);
float *p=C+(i+1+l/32)*512+j+l%32;
__builtin_prefetch(p,1);__builtin_prefetch(p+256,1);__builtin_prefetch(p+q_c,1);__builtin_prefetch(p+q_c+256,1);
}}
_Pragma("GCC unroll 4")
for(int t=0;t<32;t+=8){
int k=off+t;
float *o=C+(i+t/32)*512+j+t%32;
V x=_mm256_load_ps(P1+k),b=_mm256_load_ps(P5+k);
V v=x+_mm256_load_ps(P6+k),w=v+_mm256_load_ps(P7+k);
V a=_mm256_load_ps(P3+k),d=_mm256_load_ps(P4+k);
V f=x+_mm256_load_ps(P2+k);
V g=(v+b)+(a+a);
V h=w-(d+d);
V y=w+b;
_mm256_storeu_ps(o,f);
_mm256_storeu_ps(o+256,g);
_mm256_storeu_ps(o+q_c,h);
_mm256_storeu_ps(o+q_c+256,y);
TOP4(f,g,h,y);
}
}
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
HOT int correlated(const float *c,float bound){
V mask=_mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
V peak[4]={ZERO,ZERO,ZERO,ZERO};
for(int j=0;j<ORDER*ORDER;j+=32){
#pragma GCC unroll 4
for(int w=0;w<4;w++){
V x=_mm256_and_ps(LOAD(c+j+w*8),mask);
peak[w]=_mm256_max_ps(x,peak[w]);
}
}
V m=_mm256_max_ps(_mm256_max_ps(peak[0],peak[1]),_mm256_max_ps(peak[2],peak[3]));
return _mm256_movemask_ps(_mm256_cmp_ps(m,_mm256_set1_ps(bound),_CMP_GT_OQ));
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
HOT int compatible(const float *a,const float *b,float *bound){
float u,v;if(!survey(a,&u)||!survey(b,&v))return 0;
*bound=.16f*ORDER*u*v;return u<=1.2f*v&&v<=1.2f*u;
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
#endif
void challenge_gemm(const float *A,const float *B,float *C,int m,int n,int k){
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
if(m==ORDER && n==ORDER && k==ORDER){
float bound=0;
int ok=compatible(A,B,&bound);
if(ok>0 && !panel_risk(A,B)){
if(outer512(A,B,C,bound)==0)return;
}
direct(A,B,C);return;
}
#endif
cj_n512_v6_fallback(A,B,C,m,n,k);
}
