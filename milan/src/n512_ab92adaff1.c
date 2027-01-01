/* Terry-Ding MIT. Match signed quarter energies across all nine
 * products with at least 36 direct expansion terms, including P7(P6).
 * Both unseeded P6 leaves of the middle outer pair use shorter sums.
 * Signed prefix estimates exclude any carried corrections. */
/* Terry-Ding MIT. B checks on 16-column strips before packing.
 * The A packer still incorporates all its checks in one pass. */
/* Terry-Ding MIT. The doubly transformed P6 uses four independent
 * sums followed by a balanced join to reduce losses on large prefixes. */
/* Terry-Ding MIT. Relative signed energy and effective line length
 * from all raw entries while packing, with parity energy for A.
 * S2, S3, S4 and seven deferred A projections in one traversal.
 * Related corrections from our row.py and the N1024/N2048 team,
 * credit kamenlevi, Fieldnote Research #30364 and aviad12g #34328.
 * The K permutation is given beside packed_sums_a. */
/* Terry-Ding, MIT, based on Atreides #61672 (MIT).
 * Check the complete raw operand peaks and both signed energies of
 * every K-panel pair. Widen unbalanced, concentrated and coherent inputs.
 * Preserve all upstream credits. Earlier descriptions are historical.
 * Co-produce S2, S3, S4 and five paired corrections. S3 occupies C12 until P6.
 * Both inputs use the same permutation of contiguous 16-term K blocks.
 */
/* Atreides (MIT, 2026). Full-input energy check: split norm in adcb order. Compare squared scale ratios conservatively; use FP64 for numerically ill-balanced data. Inspired by RiverLinen #61511 (MIT). */
/* Atreides, MIT. Adapted from AutoPrize #47645.
 * Workspace-only page setup. Earlier versions used magnitude maxima, replaced here by energy.
 * Use FP64 recovery for disproportionate scales.
 * Prior changelog follows for attribution; earlier implementation notes may be obsolete.
 */
/* staccoverflow (MIT, 2026): L490 F(10,4,6) swap on #45953 (MIT). */
/* isultanov (v79, MIT): #45689/#44430 Wave 35b exact hot layout + const K=512 fallback. */
/* SPDX-License-Identifier: MIT | Derived from autoprize #44430 by SohaibAli9 (MIT); 20 VEX3->VEX2 A() operand swaps in p128_d150d epilogues by staccoverflow (Dec 2026). */
/* SohaibAli9 (MIT, 2026), Wave 35b. Identical to n512_w35_blk.c except once-only Call #1 huge_abc512 (!hp_done, matching #38717) to avoid timed-loop MADV_COLLAPSE stalls on rotating buffers. */
/* SohaibAli9 (MIT, 2026), Wave 35. Our n512_w32_defer_abc.c; all credits and licenses below are kept. New here: the last groups of the raw p128_add, p128_add1
 * and p128_u3/p128_u31 tiles have their own instruction order (timed in whole calls on Milan), and the page advice for A, B and C goes by 2 MiB blocks
 * as in saatvik-viniak #38500 (MIT). Same arithmetic, same exact OR4 scale guard. */
/* SohaibAli9 (MIT, 2026), Wave 32. Our n512_w34_hugeabc.c; all credits and licenses below are kept. New here: P1, P6 and P7 are stored without row and
 * column corrections, which the products that finish C apply (idea: kamenlevi, MIT). */
/* SohaibAli9 (MIT, 2026), Wave 34. Built on our Wave 26 n512_w26_nl.c (#37912, all credits and MIT notices preserved below). Adds one-time cold coalesced-span MADV_HUGEPAGE+MADV_COLLAPSE on caller A, B, C (1 MiB each, preserving errno, credited to saatvik-viniak #34635 & coroutinely #37965, MIT) while keeping the full exact OR4 scale guard. */
/* SohaibAli9 (MIT, 2026), Wave 26. Built on our n512_w22_tail.c; all credits and licenses below are kept. New here, outside the 2x32 tiles:
 * the A21 slot is packed as S1 = A21 + A22 and its row sums are taken while packing; S2 and S3 are then made in place in one pass, so the
 * 64 KiB side buffer for S2 is gone; packed_t23 and first_panel_dual fetch their panels ahead (1024 and 1536 bytes); the next B21 panel
 * is fetched to L2 before each tile run. The tiles are unchanged. */
/* SohaibAli9 (MIT, 2026), Wave 22. Built on our n512_j11.c; all credits and licenses below are kept. New here: instruction order,
 * FMA/add operand order and VEX prefix placement of the last group of the store, add and two-output 2x32 tiles, and small changes to Gs, Ga and Gz.
 * Found on Milan by timing eight copies of each tile against each other inside whole calls. Same arithmetic, same tile sizes and
 * hot function offsets, bit-identical output. Whole-call tile timing follows tcb_dna. */
/* SohaibAli9 (MIT), Wave 20. Violet_Turner #35378 peak and repair on stwo two-page layout.
 * isultanov #35399 inspired the adjacency test. Packed A hints credit saatvik-viniak #35262.
 * Pack B one row pair at a time instead of two. Increase its trailing filler by 128 bytes
 * to hold subsequent GCC 12 hot offsets. Advise only the 4 MiB private pool and restore errno.
 * No caller advice or extra A prefetch in this variant. */
/* SohaibAli9 (MIT). PBUF 68368, q starts at float 0. Compact scratch to two 2 MiB pages and keep nS in the pool (#34328). Direct edit of Alerdd #33802 (#31744, #30362).
Use tiled FP64 for unsupported dimensions and failed OR4 checks. Preserve errno on workspace advice.
DP coloring and older FMA operand first. Write prefetch at 320 and 384. Hoist pool hints.
Related MIT entries: Lexovian #34323, aviad12g #34328, isultanov #34239, kamenlevi #34571
 (Fieldnote Research, Copyright (c) 2026, #29520), Violet_Turner #34357 and #34581, saatvik-viniak #34635.
 */
/* Violet Turner, MIT. From saatvik-viniak #35282. Four parallel
 * chains for exact peak reduction. Keep an eight-vector FP64 tile
 * live across K during a scale repair. */
/* Derived from autoprize entry #33802 by Alerdd; changes by saatvik-viniak: unequal or unusable scales of A and B use plain multiply-add loops instead of power-of-two rebalancing. MIT. */
/*! Changes by Alerdd: the workspace is also collapsed into large pages (MADV_COLLAPSE), as in autoprize #30721 by saatvik-viniak (MIT). */
/*! Changes by Alerdd: autoprize #31744 (Praveen, MIT), after #30362 (kamenlevi, MIT), with the size of every entry checked by one OR per vector while packing, in place of 16 samples. */
/*! Wave 11: sa_tail unrolled by 4 and pack_right built with O2,no-unroll-loops, as in #30521 by saatvik-viniak (MIT); hot loops kept at their page offsets. */
/*! Based on autoprize #30362 by kamenlevi (MIT). Change: the workspace is advised and populated once per process (as in #30364 by Fieldnote Research, MIT) and outer512 starts a page. */

/*! kamenlevi: 512 x 512 without a combining pass. The seven 256 products run in the order P1 P6 P7 P5 P3 P4 P2, and from the second on the tiles that finish a quarter of a product
 * add the waiting partial result themselves: P6 + P1 = U2, P7 + U2 = U3, P5 + U3 = C22, P3 + U2 + P5 = C12, P4 + U3 = C21, P2 + P1 = C11. The quarters of C are streamed from those
 * tiles. So 11 of the 32 blocks of 256 x 256 that the passes between the products moved are gone. All 14 operands are packed; no factor 1/2 in the sums. Base and credits below. */
/*! Changes by kamenlevi, December 2026: scale guard for A and B of different magnitude; both packing passes in new line orders, B22 packed for product 4 too (as in our 1024 entry, on #28125 by tcb_dna, MIT). Direct source: autoprize #27654 by saatvik-viniak, MIT; credits follow. */
/*! Derived from autoprize entry #26395 by tcb_dna; changes by saatvik-viniak: second panel loop of the 256-level Winograd step runs in ascending column order with its next-B prefetch pointer moved to match. */
/*! Derived from autoprize entry #16797 by saatvik-viniak, MIT-licensed. */
/*! tcb_dna: compact T31, stream A pairs and use 2 correction chains. */
/*! tcb_dna: instructions of the ordinary 2x32 tiles reordered by an automatic search on Zen 3; arithmetic unchanged. */
/*! tcb_dna: packed sums and products placed in memory so that packed A and packed B do not clash in the L1 cache. */
/*! tcb_dna: the three 2x32 tile loops in new instruction orders and byte forms, found by a search that times them inside the whole call; the last group of a tile merged with the change to the next tile (rolling tiles, as in SohaibAli9 #26133 and #26112 and saatvik-viniak #26208) */
/*! The search started from the tile loops of our N=2048 kernel, on #24440 by SohaibAli9 and #24976 by saatvik-viniak, MIT-licensed. */
/*! tcb_dna: 2x32 leaves from entry #24930 by SohaibAli9; last combine fetches both lines of each product row. */
/*! The leaves are taken from #24930 by SohaibAli9, on #23870 by tugay, #23933 by tcb_dna, #22567 by SohaibAli9 and #14386 by apullin (via saatvik-viniak), MIT-licensed. */
/*! MIT License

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
/*! Derived from autoprize entry #13562 by apullin; changes by saatvik-viniak: adopt c6a-s3 frame (sa_s312 x2, PFHD next-row, packed_sums_a 1st-loop x2, sa_tail x2); t31_impl g-loop unrolled x2; packed_sums_a 2nd-loop PF-ahead j+8; packed_t23 DOT7_GROUP asm loop unrolled x4 (a/j/i schedule preserved); sa_tail further unrolled to j+=256 with 8 independent p/q dot chains (pairwise final sum, load/store order unchanged) */

__asm__(".section .text.hot,\"ax\",@progbits\n.p2align 12\n.skip 3264,0xcc\n.text\n.p2align 12\n.skip 512,0xcc\n");
#include <errno.h>
#include <stddef.h>
#include <string.h>
#include <stdint.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <sys/mman.h>
#endif

/* Recover exact binary32 operands even under DAZ. Round a tiny
* binary64 result in units of the least binary32 subnormal. */
static inline double wread(const float *p){
unsigned u;memcpy(&u,p,4);unsigned m=u&0x7fffffff;
if(m>=0x800000)return *p;
return (u>>31?-(double)m:m)*0x1p-149;
}
static inline float wround(double x){
if(__builtin_fabs(x)>=0x1p-126)return (float)x;
#if defined(__x86_64__)
int i=_mm_cvtsd_si32(_mm_set_sd(x*0x1p149));
unsigned u=i<0?0x80000000u|(unsigned)-i:(unsigned)i;
float t;memcpy(&t,&u,4);return t;
#else
return (float)x;
#endif
}
static __attribute__((noinline,optimize("O3,no-associative-math")))
void wide(const float *a,const float *b,float *c,int m,int n,int k){
if(m<=0||n<=0)return;
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
if(m==512&&n==512&&k==512){
_Alignas(64) double panel[512][8];
for(int j=0;j<512;j+=8){
for(int l=0;l<512;l++)for(int h=0;h<8;h++)panel[l][h]=wread(b+l*512+j+h);
for(int i=0;i<512;i+=4){
__m256d rows[8]={0};
for(int l=0;l<512;l++){
__m256d p=_mm256_load_pd(panel[l]),q=_mm256_load_pd(panel[l]+4);
_Pragma("GCC unroll 4")
for(int r=0;r<4;r++){
__m256d v=_mm256_set1_pd(wread(a+(i+r)*512+l));
rows[2*r]=_mm256_fmadd_pd(v,p,rows[2*r]);
rows[2*r+1]=_mm256_fmadd_pd(v,q,rows[2*r+1]);
}}
for(int r=0;r<8;r++)for(int u=0;u<4;u++)
c[(i+r/2)*512+j+4*(r&1)+u]=wround(rows[r][u]);
}}
return;
}
#endif
for(int i=0;i<m;i++)for(int j=0;j<n;j++){
double s=0;for(int l=0;l<k;l++)s+=wread(a+(size_t)i*k+l)*wread(b+(size_t)l*n+j);
c[(size_t)i*n+j]=wround(s);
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
#define PBUF 68368
_Static_assert(2*DN <= PBUF, "C panel guard");
#define BUF __attribute__((aligned(64)))
#define ESZ 1040
typedef __m256 V;

enum { Q_P=2, QA0=6, QA1=5, QA2=10, QA3=8, QA4=3, QA5=11, QA6=7, QB0=1, QB1=0, QB2=9, QB3=4, QB4=12, QB5=13 };
static union {
struct {
float q[14][PBUF] BUF;
float qpad[240] BUF;
float q14[PBUF] BUF;
float gap_a[208] BUF;
float x31[7][H+16] BUF;
float a_pad[H*H+64-7*(H+16)] BUF;
float xi[H+8] BUF;
float ne_buf[32] BUF;
float ny[H/32][32] BUF;
float x1[7][H+16] BUF;
float x2[H+8] BUF,x4[H+8] BUF,x3u[H+8] BUF,x7[H+8] BUF;
float saved[4][32] BUF;
} s;
char _hp[4194304];
} POOL4M __attribute__((aligned(2097152)));
#define POOL   (POOL4M.s)
#define xi     (POOL4M.s.xi)
#define ne_buf (POOL4M.s.ne_buf)
#define ny     (POOL4M.s.ny)
static float Eflat[5*ESZ] BUF;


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
"prefetcht0 1536(%[xp])\n\t""prefetcht0 1600(%[xp])\n\t""prefetcht0 1536(%[yp])\n\t""prefetcht0 1600(%[yp])\n\t""prefetcht0 1536(%[xs])\n\t""prefetcht0 1792(%[xs])\n\t""prefetcht0 1536(%[ys])\n\t""prefetcht0 1792(%[ys])\n\t"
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
__asm__ volatile("jmp 1f\n\t.skip 880,0xcc\n1:");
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
static __attribute__((noinline, hot, aligned(64), unused)) void NAME(float *out, const float *src, int ld, const float *ap, \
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
#define M(d,a,b) "vmulps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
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
#define S3(d,o) "{vex3} vmovaps %ymm" #d "," #o "(%rdx)\n"
#define Sb(d,o) "{vex3} {disp32} vmovaps %ymm" #d "," #o "(%rdx)\n"
#define Sd(d,o) "{disp32} vmovaps %ymm" #d "," #o "(%rdx)\n"
#define Td(d,o) "{disp32} vmovaps %ymm" #d "," #o "(%r10)\n"
#define U3(d,a,b) "{vex3} vsubps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
#define Xd(d,o) "{disp32} vbroadcastss " #o "(%r8),%ymm" #d "\n"
#define O(d) "vxorps %xmm" #d ",%xmm" #d ",%xmm" #d "\n"
#define Gs(V,W,Y) \
L(4,V-192)L(5,V-160)A(6,5,3)A3(7,2,4)F(8,6,7)A(5,0,5)A(4,1,4)Lb(6,V-128)L(7,V-96)F(12,5,4)A3(4,6,2)A(5,3,7)F(9,5,4)Kd(5,W+0)K(4,W+32)A3(6,1,6)A3(7,7,0)F(13,6,7) \
L3(6,V-256)F(10,5,6)F(14,6,4)L(7,V-224)F(11,5,7)F(15,7,4)L(6,V-320)L(7,V-288)F(12,4,6)F(8,5,6)F(9,5,7)F(13,4,7)L3(7,V+64)L(6,V+96)A3(5,1,7)A3(4,7,2)A(7,3,6)A(6,0,6) \
F(14,6,5)L(5,V+128)A(1,1,5)L3(6,V+160)A3(0,0,6)A(3,3,6)Kd(6,W+4)A3(2,2,5)Ld(5,V-32)F(10,7,4)F(15,1,0)F(11,3,2)L(3,V+32)L3(1,V-64)K(4,W+36)K(0,Y+96)F(8,1,6)F(12,4,1) \
F(9,5,6)F(13,4,5)L(7,V+0)F(10,7,6)K(1,Y+100)K(2,Y+68)F(14,4,7)F(15,4,3)F(11,6,3)Kd(3,Y+64) \

#define Ga(V,W,Y) \
L(4,V-192)L3(5,V-160)A3(6,1,4)A3(7,5,3)A(5,0,5)A3(4,2,4)F(12,4,5)Ld(4,V-128)L3(5,V-96)F(8,7,6)A3(6,3,5)A(7,4,1)F(9,6,7)K(6,W+0)K(7,W+32)A(5,0,5)A(4,2,4)F(13,4,5) \
L(5,V-256)F(14,5,7)F(10,6,5)L3(4,V-224)F(15,4,7)F(11,4,6)L3(5,V-320)L(4,V-288)F(8,5,6)F(12,5,7)F(13,4,7)F(9,4,6)Ld(7,V+96)A(4,0,7)A(5,7,3)Lb(6,V+64)A(7,1,6)A3(6,2,6) \
F(10,5,7)L(5,V+160)L(7,V+128)A3(3,3,5)A3(5,0,5)A(1,1,7)K(0,Y+96)F(14,6,4)A3(2,7,2)L3(4,V-64)F(15,5,2)F(11,1,3)Lb(2,V-32)K(3,W+4)K(5,W+36)K(1,Y+68)L(6,V+0)F(9,3,2)F(8,3,4) \
F(12,4,5)F(13,5,2)K(2,Y+100)F(10,3,6)F(14,5,6)L(4,V+32)F(15,4,5)F(11,4,3)K(3,Y+64) \

#define Gz(V,W,Y) \
L3(4,V-192)L(5,V-160)A(6,1,4)A3(7,5,0)A3(5,3,5)A(4,2,4)F(12,6,7)Lb(6,V-128)Lb(7,V-96)F(8,5,4)A(4,2,6)A3(5,7,3)F(9,5,4)K(5,W+0)K(4,W+32)A(6,1,6)A(7,0,7)F(13,7,6)L(6,V-256) \
F(14,6,4)F(10,6,5)L(7,V-224)F(15,4,7)F(11,5,7)L(6,V-320)L(7,V-288)F(8,6,5)F(12,6,4)F(13,4,7)F(9,7,5)Ld(5,V+64)L(4,V+96)A3(6,1,5)A(7,3,4)A3(4,4,0)A(5,2,5)F(14,4,6) \
L(4,V+128)L3(6,V+160)F(10,5,7)A(2,4,2)A(3,6,3)Lb(5,V-64)A(1,1,4)A3(4,0,6)K(0,Y+96)F(11,3,2)F(15,1,4)L(2,V-32)Ld(3,V+0)K(1,Y+100)K(4,W+36)Kd(6,W+4)F(9,6,2)F(8,6,5) \
F(12,5,4)F(13,4,2)L(5,V+32)K(2,Y+68)F(15,4,5)F(14,4,3)F(10,6,3)F(11,5,6)K(3,Y+64) \

/*! kamenlevi: how a finished quarter leaves the tile. FS0: into the product. FS1: + partial result, into the product. FS2: into the product, then + partial result, streamed into C.
* FS3: + two partial results, streamed. FS4: + one, streamed. The partial results have the layout of the product: r11 points at the lines that belong to those of rdx. */
#define ZA(d,z) "vaddps " #z "(%r11),%ymm" #d ",%ymm" #d "\n"
#define ZB(d,z) "vaddps " XZ2 "+" #z "(%r11),%ymm" #d ",%ymm" #d "\n"
#define NT(d,o) "vmovntps %ymm" #d "," #o "(%rbx)\n"
#define FS0(x,d,a,r,z,o) x "vmovaps %ymm" #d "," #a #r "\n"
#define FS1(x,d,a,r,z,o) ZA(d,z) "vmovaps %ymm" #d "," #a #r "\n"
#define FS2(x,d,a,r,z,o) "vmovaps %ymm" #d "," #a #r "\n" ZA(d,z) NT(d,o)
#define FS3(x,d,a,r,z,o) ZA(d,z) ZB(d,z) NT(d,o)
#define FS4(x,d,a,r,z,o) ZA(d,z) NT(d,o)

#define UP(d,o) "vmovups %ymm" #d "," #o "(%rbx)\n"
#define FS5(x,d,a,r,z,o) "vmovaps %ymm" #d "," #a #r "\n" ZA(d,z) UP(d,o)
#define FS6(x,d,a,r,z,o) ZA(d,z) ZB(d,z) UP(d,o)
#define FS7(x,d,a,r,z,o) ZA(d,z) UP(d,o)
#define INU INZ
#define PRZ "mov 8(%rsp),%r11\npush %rbx\nmov 24(%rsp),%rbx\n"
#define INZ "add $256,%r11\nadd $4096,%rbx\n"
#define POZ "pop %rbx\n"
#define XZ2 "-273472"
#define P128ADD(NM,PRE,FL,FS,INC,POP) ".p2align 7\n" NM ":\n" PRE \
"add $320,%rdi\n"X(0,0)X(1,4)N(4,0)U(8,4,0)U(12,4,1)N(4,32)U(9,4,0)U(13,4,1)N(4,64)U(10,4,0)U(14,4,1)N(4,96)U(11,4,0)U(15,4,1)".byte 0xe9\n.long 1f-.-4\n.fill " FL ",1,0xcc\n1:\nmovl $8,%eax\n"K(0,96)K(1,68)K(2,100)K(3,64)"2:\n" \
Ga(0,0,8)Ga(512,8,16)Ga(1024,16,24)"decl %eax\nje 3f\n"Ga(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n""jmp 2b\n.fill 10,1,0x90\n3:\n" L3(4,1344)L(5,1376)A(6,3,5)A(7,5,0)A3(5,4,2)A3(4,1,4)F(8,4,6)L(4,1408)L3(6,1440)F(12,5,7)A(5,2,4)A3(7,0,6)A(6,3,6)"prefetchw 384(%rdx)\n"A3(4,4,1)F(9,4,6)F(13,7,5) \
L(5,1312)Kd(4,24)L(7,1280)Pb(8,0)Kd(6,56)F(10,7,4)F(11,4,5)F(15,5,6)L(5,1248)F(14,6,7)L3(7,1216)F(12,7,6)F(8,4,7)L(7,1632)F(9,5,4)A(4,3,7)F(13,6,5)L3(5,1600) \
"prefetcht0 448(%rdx)\n"A(6,1,5)F(10,6,4)L(4,1664)A(6,2,4)A(2,2,5)"prefetcht0 256(%rdx)\n"A3(5,1,4)L(1,1696)A3(4,0,7)A3(7,3,1)F(14,2,4)P3(12,128)L3(3,1504)L(2,1472) \
A(4,0,1)Kd(0,28)K(1,60)F(8,2,0)P(13,160)P(14,192)F(12,1,2)L3(2,1568)F(15,4,6)L(4,1536)F(11,0,2)P(10,64)Pb(9,32)F(9,0,3)F(13,1,3)Nb(6,32)FS("{disp32} ",8,0,(%rdx),0,0) \
FS("",12,128,(%rdx),128,2048)N(3,0)F(10,0,4)FS("{vex3} {disp32} ",9,32,(%rdx),32,32)Nd(0,64)F(11,5,7)F(14,1,4)Xd(5,8)FS("{disp32} ",10,64,(%rdx),64,64) \
"prefetchw 320(%rdx)\n"U(9,6,5)F(15,1,2)U(8,3,5)X(7,12)U(12,3,7)FS("",13,160,(%rdx),160,2080)FS("",14,192,(%rdx),192,2112)U3(10,0,5)P3(11,96)U3(14,0,7)N(4,96)U3(13,6,7) \
P(15,224)FS("",15,224,(%rdx),224,2144)U(15,4,7)FS("{disp32} ",11,96,(%rdx),96,96)U(11,4,5)"add $-14336,%rdi\n""add $8,%r8\n""add $256,%rdx\n"INC "add $128,%rcx\n" \
"decl %r9d\njne 1b\n" POP "ret\n"
#define UC(a,b) a
#define UZ(a,b) b
#define ZZ8 O(8)O(12)O(9)O(13)O(10)O(14)O(11)O(15)
#define P128U3(NM,PRE,FL,FS,INC,POP,Y) ".p2align 7\n" NM ":\n" PRE \
"add $320,%rdi\n"Y(X(0,0)X(1,4)N(4,0)U(8,4,0)U(12,4,1)N(4,32)U(9,4,0)U(13,4,1)N(4,64)U(10,4,0)U(14,4,1)N(4,96)U(11,4,0)U(15,4,1),ZZ8) \
"lea 136704(%rdx),%r10\n"".byte 0xe9\n.long 1f-.-4\n.fill " FL ",1,0xcc\n1:\nmovl $8,%eax\n"K(0,96)K(1,100)K(2,68)K(3,64)"2:\n" \
Gz(0,0,8)Gz(512,8,16)Gz(1024,16,24)"decl %eax\nje 3f\n"Gz(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n""jmp 2b\n.fill 1,1,0x90\n3:\n"Y("prefetchw 68672(%rdx)\n"L3(4,1344)A3(5,1,4)A(4,2,4)L3(6,1376)A3(7,0,6)A3(6,3,6)F(12,7,5)F(8,4,6)L3(5,1440)L(7,1408)A(4,2,7)A(6,1,7)A3(7,0,5)A(5,3,5)F(9,4,5)L(4,1216) \
K(5,24)F(13,6,7)K(6,56)L(7,1280)F(10,5,7)F(14,7,6)F(12,4,6)F(8,4,5)L3(4,1248)F(13,4,6)L3(7,1312)"prefetcht0 68672(%r10)\n"F(11,5,7)F(15,6,7)F(9,5,4)L3(5,1632)A3(7,3,5) \
L(4,1600)A3(6,2,4)F(10,6,7)A3(6,4,1)L(7,1696)A3(4,3,7)A3(3,0,7)K(7,28)A(0,0,5)K(5,60)F(14,0,6)"prefetcht0 68608(%r10)\n"L3(0,1664)A(6,2,0)L3(2,1536)F(14,5,2)F(11,4,6) \
L3(6,1472)A3(4,1,0)F(8,6,7)L3(1,1504)L(0,1568)Pd(8,0)F(12,6,5)F(9,7,1)F(15,3,4)F(15,0,5)F(13,5,1)G(4,68512)G(3,68352)P(12,128)G(6,68384)A(1,8,3)"prefetcht0 68800(%r10)\n" \
G(5,68480)F(10,2,7)Pb(9,32)Q(8,0)A(2,8,3)FS("",2,68352,(%r10),0,0)"prefetcht0 68736(%r10)\n"A(2,9,6)Q(9,32)A(3,12,5)Q(12,128)A(6,9,6)T(9,32)Td(8,0)P(13,160) \
FS("",6,68384,(%r10),32,32)"prefetchw 68608(%rdx)\n"P(10,64)S(1,68352)A(5,12,5)S3(3,68480)A(6,13,4)Q(13,160)F(11,0,7)"prefetchw 64(%rdx)\n"P(11,96)P3(15,224)G(3,68416) \
A(0,10,3)FS("",5,68480,(%r10),128,2048)S(0,68416)A3(1,13,4)G(7,68448)T(12,128)A3(4,11,7)Q(10,64)S(4,68448)G(5,68544)"prefetcht0 576(%r10)\n"A3(4,10,3)Nb(0,32)Q(11,96) \
A(3,11,7)T(13,160)FS("",3,68448,(%r10),96,96)S(6,68512)FS("",1,68512,(%r10),160,2080)P3(14,192)G(3,68576)A3(6,15,3)Xd(7,12)FS("",4,68416,(%r10),64,64)Q(15,224)A3(4,14,5) \
X(1,8)"prefetcht0 320(%r10)\n"S3(2,68384)T(15,224)S3(6,68576)Nb(2,0)Td(11,96)U(12,2,7)Q(14,192)U(8,2,1)A(6,14,5)Nd(5,96)U3(9,0,1)S3(4,68544)T(10,64)U(13,0,7)U(11,5,1) \
A(2,15,3)T(14,192)U3(15,5,7)Nd(4,64)U3(14,4,7)U(10,4,1)FS("",2,68576,(%r10),224,2144)"add $128,%rcx\n""add $8,%r8\n""add $256,%rdx\n"FS("",6,68544,(%r10),192,2112) \
, \
L3(4,1344)A3(5,1,4)A(4,2,4)L3(6,1376)A3(7,0,6)A3(6,3,6)F(12,7,5)F(8,4,6)L3(5,1440)L(7,1408)A(4,2,7)A(6,1,7)A3(7,0,5)A(5,3,5)F(9,4,5)L(4,1216)K(5,24)F(13,6,7)K(6,56)L(7,1280)F(10,5,7)F(14,7,6)F(12,4,6)F(8,4,5) \
L3(4,1248)F(13,4,6)L3(7,1312)"prefetcht0 68672(%r10)\n"F(11,5,7)F(15,6,7)F(9,5,4)L3(5,1632)A3(7,3,5)L(4,1600)A3(6,2,4)F(10,6,7)A3(6,4,1)L(7,1696)A3(4,3,7)A3(3,0,7)K(7,28)A(0,0,5)K(5,60)F(14,0,6)"prefetcht0 68608(%r10)\n" \
L3(0,1664)A(6,2,0)L3(2,1536)F(14,2,5)F(11,4,6)L3(6,1472)A3(4,1,0)F(8,6,7)L3(1,1504)L(0,1568)Pd(8,0)F(15,0,5)F(12,6,5)F(9,7,1)F(15,3,4)F(13,5,1)G(4,68512)G(3,68352)P(12,128)G(6,68384)A(1,8,3)"prefetcht0 68800(%r10)\n" \
G(5,68480)F(10,2,7)Pb(9,32)Q(8,0)A(2,8,3)J(2,0)T(2,68352)"prefetcht0 68736(%r10)\n"A(2,9,6)Q(9,32)A(3,12,5)Q(12,128)A(6,9,6)T(9,32)Td(8,0)J(5,128)P(13,160)J(6,32)T(6,68384)"prefetchw 68608(%rdx)\n"P(10,64) \
S(1,68352)A(5,12,5)S3(3,68480)A(6,13,4)Q(13,160)F(11,0,7)"prefetchw 64(%rdx)\n"P(11,96)P3(15,224)G(7,68416)A(0,10,7)T(5,68480)S(0,68416)A3(1,13,4)G(5,68448)A3(4,11,5)Q(10,64)S(4,68448)G(4,68544)"prefetcht0 576(%r10)\n" \
A3(7,10,7)Q(11,96)A(3,11,5)T(13,160)J(3,96)S(6,68512)J(1,160)T(1,68512)P3(14,192)G(0,68576)A3(6,15,0)T(3,68448)J(7,64)T(7,68416)Q(15,224)"prefetcht0 320(%r10)\n"A3(1,14,4)S3(2,68384)T(12,128)T(15,224)S3(6,68576) \
Td(11,96)O(12)"prefetchw 68672(%rdx)\n"Q(14,192)O(8)A(6,14,4)O(9)S3(1,68544)T(10,64)O(13)O(11)A(2,15,0)T(14,192)O(15)O(14)O(10)J(2,224)T(2,68576)"add $128,%rcx\n""add $8,%r8\n""add $256,%rdx\n"J(6,192) \
T(6,68544)) \
"add $-14336,%rdi\n""add $256,%r10\n"INC  \
"decl %r9d\njne 1b\n" POP "ret\n"
__asm__(".text\n"
".p2align 7\np128_store:\n"
"add $320,%rdi\n"O(8)O(12)O(9)O(13)O(10)O(14)O(11)O(15)".byte 0xe9\n.long 1f-.-4\n.fill 46,1,0xcc\n1:\nmovl $8,%eax\n"K(0,96)K(1,100)K(2,68)Kd(3,64)"2:\n"
Gs(0,0,8)"4:\n"Gs(512,8,16)Gs(1024,16,24)"decl %eax\nje 3f\n"Gs(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n""jmp 2b\n.fill 5,1,0x90\n3:\n"
L(4,1344)L(5,1376)A3(6,3,5)A(7,4,2)F(8,7,6)A(5,0,5)A(4,1,4)L3(7,1440)Lb(6,1408)F(12,4,5)A3(4,2,6)A(5,3,7)F(9,4,5)A(7,0,7)Kd(4,24)K(5,56)A(6,1,6)F(13,6,7)L3(6,1280)F(10,4,6)F(14,5,6)L(6,1312)F(11,4,6)F(15,5,6)
L3(6,1216)L3(7,1248)F(8,4,6)F(12,5,6)F(13,5,7)F(9,4,7)L3(4,1600)L(5,1632)A(6,1,4)A(4,2,4)A(7,3,5)A3(5,5,0)F(14,6,5)L(5,1664)A3(1,1,5)L3(6,1696)A(0,6,0)A3(3,3,6)Kd(6,28)A3(2,5,2)Ld(5,1504)F(10,4,7)F(15,1,0)
F(11,3,2)K(4,60)L(1,1472)L3(3,1568)K(0,224)F(8,6,1)F(12,4,1)L(7,1536)K(2,196)F(13,4,5)F(9,6,5)F(10,7,6)K(1,228)F(15,4,3)F(11,6,3)Kd(3,192)F(14,4,7)L(4,-14528)L(5,-14496)"add $-14336,%rdi\n"A3(7,2,4)A3(6,3,5)
S(8,0)A(5,5,0)M(8,7,6)A(4,1,4)"add $128,%rcx\n"Lb(6,-128)L(7,-96)S(12,128)"add $256,%rdx\n"M(12,4,5)A(5,3,7)"movl $8,%eax\n"A(4,2,6)S3(9,-224)M(9,4,5)Kd(4,0)K(5,32)A3(6,1,6)A(7,0,7)S(13,-96)M(13,6,7)L(6,-256)
S3(14,-64)S(10,-192)M(10,4,6)M(14,5,6)L3(7,-288)L(6,-224)S3(11,-160)M(11,4,6)S(15,-32)M(15,5,6)L3(6,-320)F(8,4,6)F(12,5,6)F(13,5,7)F(9,7,4)L(5,96)L3(4,64)A(7,3,5)A(6,1,4)A3(4,2,4)A(5,0,5)F(14,6,5)L(5,128)
L(6,160)A(2,2,5)A(1,1,5)A3(0,0,6)A(3,6,3)Kd(6,4)Ld(5,-32)F(10,7,4)F(11,2,3)F(15,1,0)L3(3,32)L(1,-64)K(4,36)K(0,104)F(8,6,1)F(12,4,1)L(7,0)F(9,5,6)F(13,5,4)F(11,6,3)F(15,4,3)F(14,4,7)F(10,6,7)K(1,108)K(2,76)
Kd(3,72)
"decl %r9d\njne 4b\nret\n"
".p2align 7\np128_add:\n"
"add $320,%rdi\n"O(8)O(12)O(9)O(13)O(10)O(14)O(11)O(15)".byte 0xe9\n.long 1f-.-4\n.fill 46,1,0xcc\n1:\nmovl $8,%eax\n"K(0,96)K(1,100)K(2,68)Kd(3,64)"2:\n"
Gs(0,0,8)"4:\n"Gs(512,8,16)Gs(1024,16,24)"decl %eax\nje 3f\n"Gs(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n""jmp 2b\n.fill 5,1,0x90\n3:\n"
L(4,1344)L(5,1376)A3(6,3,5)A(7,4,2)F(8,7,6)A3(5,5,0)A(4,1,4)L3(7,1440)Lb(6,1408)F(12,4,5)A3(4,2,6)A(5,3,7)F(9,4,5)A(7,0,7)Kd(4,24)K(5,56)A3(6,6,1)F(13,6,7)L3(6,1280)F(10,6,4)F(14,5,6)L(6,1312)F(11,4,6)
F(15,5,6)L3(6,1216)L3(7,1248)F(8,4,6)F(12,6,5)F(13,5,7)F(9,4,7)L(4,1600)L(5,1632)A(7,1,4)A(4,2,4)A(6,3,5)A3(5,5,0)F(14,7,5)L(5,1664)A3(1,1,5)L3(7,1696)A(0,7,0)A3(3,3,7)Kd(7,28)A3(2,5,2)Ld(5,1504)F(10,4,6)
F(15,1,0)F(11,3,2)K(4,60)L(1,1472)L3(3,1568)K(0,224)F(8,7,1)F(12,4,1)L(6,1536)K(2,196)F(13,4,5)F(9,7,5)F(10,7,6)K(1,228)F(15,4,3)F(11,7,3)Kd(3,192)F(14,4,6)L(4,-14528)L(5,-14496)"add $-14336,%rdi\n"A3(7,2,4)
A3(6,3,5)P(8,0)S(8,0)A(5,0,5)M(8,7,6)A3(4,4,1)"add $128,%rcx\n"Lb(6,-128)L(7,-96)P(12,128)S(12,128)"add $256,%rdx\n"P(10,-192)M(12,4,5)"movl $8,%eax\n"A(4,6,2)P(9,-224)S3(9,-224)A(5,3,7)M(9,4,5)Kd(5,0)
K(4,32)A3(6,1,6)A(7,0,7)P(13,-96)S(13,-96)M(13,6,7)L(6,-256)P(14,-64)S3(14,-64)S(10,-192)M(10,5,6)M(14,4,6)L3(7,-288)L(6,-224)P(11,-160)S3(11,-160)P(15,-32)M(11,6,5)S(15,-32)M(15,4,6)L3(6,-320)F(8,5,6)
F(12,4,6)F(13,4,7)F(9,7,5)L(5,96)L3(4,64)A(7,3,5)A(6,1,4)A3(4,2,4)A(5,0,5)F(14,6,5)L(5,128)L(6,160)A(2,2,5)A(1,1,5)A(0,0,6)A3(3,3,6)Kd(6,4)Ld(5,-32)F(10,4,7)F(11,2,3)F(15,1,0)L3(3,32)L(1,-64)K(4,36)K(0,104)
F(8,6,1)F(12,4,1)L(7,0)F(9,5,6)F(13,5,4)F(11,6,3)F(15,4,3)F(14,4,7)F(10,6,7)K(1,108)K(2,76)Kd(3,72)
"decl %r9d\njne 4b\nret\n"
".p2align 7\np128_add1:\n""mov 8(%rsp),%r11\n"
"add $320,%rdi\n"O(8)O(12)O(9)O(13)O(10)O(14)O(11)O(15)".byte 0xe9\n.long 1f-.-4\n.fill 46,1,0xcc\n1:\nmovl $8,%eax\n"K(0,96)K(1,100)K(2,68)Kd(3,64)"2:\n"
Gs(0,0,8)"4:\n"Gs(512,8,16)Gs(1024,16,24)"decl %eax\nje 3f\n"Gs(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n""jmp 2b\n.fill 5,1,0x90\n3:\n"
L(4,1344)L(5,1376)A3(6,3,5)A(7,4,2)F(8,7,6)A(5,0,5)A(4,1,4)L3(7,1440)Lb(6,1408)F(12,4,5)A3(4,2,6)A3(5,3,7)F(9,4,5)A(7,0,7)Kd(4,24)K(5,56)A(6,1,6)F(13,6,7)L3(6,1280)F(10,4,6)F(14,5,6)L(6,1312)F(11,4,6)F(15,5,6)
L3(6,1216)L3(7,1248)F(8,4,6)F(12,5,6)F(13,5,7)F(9,4,7)L3(4,1600)L(5,1632)A(6,1,4)A(4,2,4)A(7,3,5)A3(5,5,0)F(14,6,5)L(5,1664)A3(1,1,5)L3(6,1696)A(0,6,0)A3(3,3,6)K(6,28)A3(2,5,2)Ld(5,1504)F(10,4,7)F(15,1,0)
F(11,2,3)K(4,60)L(1,1472)L3(3,1568)K(0,224)F(8,6,1)F(12,4,1)L(7,1536)K(2,196)F(13,4,5)F(9,6,5)K(1,228)F(10,6,7)F(15,4,3)F(11,6,3)Kd(3,192)F(14,7,4)L(4,-14528)L(5,-14496)"add $-14336,%rdi\n"A3(7,2,4)A(6,3,5)
P(8,0)ZA(8,0)S(8,0)A(5,5,0)M(8,7,6)A(4,1,4)"add $128,%rcx\n"Lb(6,-128)L(7,-96)P(12,128)ZA(12,128)S(12,128)"add $256,%rdx\n""add $256,%r11\n"ZA(11,-160)M(12,4,5)A(4,6,2)"movl $8,%eax\n"P(9,-224)ZA(9,-224)
S3(9,-224)A(5,3,7)M(9,4,5)Kd(4,0)K(5,32)A3(6,1,6)A(7,0,7)P(13,-96)ZA(13,-96)S(13,-96)M(13,6,7)L(6,-256)P(14,-64)ZA(14,-64)P(10,-192)ZA(10,-192)S(10,-192)S3(14,-64)M(10,4,6)M(14,5,6)L3(7,-288)L(6,-224)P(15,-32)
P(11,-160)S3(11,-160)M(11,4,6)ZA(15,-32)S(15,-32)M(15,5,6)L3(6,-320)F(8,4,6)F(12,5,6)F(13,5,7)F(9,7,4)L(5,96)L3(4,64)A(7,3,5)A(6,1,4)A3(4,2,4)A(5,0,5)F(14,6,5)L(5,128)L(6,160)A(2,2,5)A(1,1,5)A3(0,0,6)A3(3,3,6)
Kd(6,4)Ld(5,-32)F(10,7,4)F(11,2,3)F(15,1,0)L3(3,32)L(1,-64)K(4,36)K(0,104)F(8,6,1)F(12,4,1)L(7,0)F(9,5,6)F(13,5,4)F(11,6,3)F(14,4,7)F(15,4,3)F(10,6,7)K(1,108)K(2,76)Kd(3,72)
"decl %r9d\njne 4b\nret\n"
#define J(d,z)
P128U3("p128_u3","","12",FS0,"","",UZ)
#undef J
#define J ZA
P128U3("p128_u31",PRZ,"1",FS1,INZ,POZ,UZ)
P128ADD("p128_add2",PRZ,"111",FS2,INZ,POZ) P128U3("p128_u32",PRZ,"1",FS2,INZ,POZ,UC)
P128ADD("p128_add3",PRZ,"111",FS3,INZ,POZ) P128U3("p128_u33",PRZ,"1",FS3,INZ,POZ,UC)
P128ADD("p128_add4",PRZ,"111",FS4,INZ,POZ) P128U3("p128_u34",PRZ,"1",FS4,INZ,POZ,UC)
P128ADD("p128_add5",PRZ,"111",FS5,INU,POZ) P128U3("p128_u35",PRZ,"1",FS5,INU,POZ,UC)
P128ADD("p128_add6",PRZ,"111",FS6,INU,POZ) P128U3("p128_u36",PRZ,"1",FS6,INU,POZ,UC)
P128ADD("p128_add7",PRZ,"111",FS7,INU,POZ) P128U3("p128_u37",PRZ,"1",FS7,INU,POZ,UC)
);
/* Only P6 of P6 sees two three-term expansions on both sides.
 * Start a fresh sum every 32 K terms and merge four partials in pairs.
 * Compute C12, C21, C22 while P5 still occupies the fourth quadrant. */
static float qpart[3*64] BUF;
void p128_q4(const float*,float*,float*,const float*,const float*,unsigned long,const float*);
#define QSAVE(d,o) "vmovaps %ymm" #d "," #o "(%rsi)\n"
#define QJOIN(d,o) "vmovaps -768+" #o "(%rsi),%ymm0\n" \
"vaddps -512+" #o "(%rsi),%ymm0,%ymm0\n" \
"vaddps -256+" #o "(%rsi),%ymm" #d ",%ymm" #d "\n" \
A(d,d,0) P(d,o) G(1,68352+o) A(2,d,1) S(2,68352+o) \
Q(d,o) T(d,o) A(1,d,1) ZA(1,o) T(1,68352+o)
#define AT8(fn) fn(8,0)fn(9,32)fn(10,64)fn(11,96)fn(12,128)fn(13,160)fn(14,192)fn(15,224)
__asm__(".text\n.p2align 7\np128_q4:\n"
"mov 8(%rsp),%r11\nadd $320,%rdi\nlea 136704(%rdx),%r10\n"
"1:\nmov $8,%eax\n"K(0,96)K(1,100)K(2,68)K(3,64)
"4:\n"ZZ8 ".p2align 5\n2:\n"
Gz(0,0,8)Gz(512,8,16)Gz(1024,16,24)Gz(1536,24,128)
"add $128,%rcx\nadd $2048,%rdi\ndec %eax\ntest $1,%al\njnz 2b\ntest %eax,%eax\njz 3f\n"
AT8(QSAVE) "add $256,%rsi\njmp 4b\n"
"3:\n"AT8(QJOIN)
"sub $768,%rsi\nsub $16384,%rdi\nadd $256,%rdx\nadd $256,%r10\nadd $256,%r11\n"
"dec %r9d\njne 1b\nret\n");
#undef QSAVE
#undef QJOIN
#undef AT8
#undef L
#undef N
#undef G
#undef K
#undef X
#undef A
#undef U
#undef F
#undef P
#undef M
#undef Q
#undef S
#undef T
#undef R
#undef Gs
#undef O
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
#undef S3
#undef Sb
#undef Sd
#undef Td
#undef U3
#undef Xd
#undef J
void p128_storea(const float*B,const float*ne,float*C,const float*a,const float*x,unsigned long ic) __asm__("p128_store");
void p128_adda(const float*B,const float*ne,float*C,const float*a,const float*x,unsigned long ic) __asm__("p128_add");
void p128_u3a(const float*B,const float*ne,float*C,const float*a,const float*x,unsigned long ic) __asm__("p128_u3");
void p128_add1(const float*B,const float*ne,float*C,const float*a,const float*x,unsigned long ic,const float*Z,float*O);
void p128_u31(const float*B,const float*ne,float*C,const float*a,const float*x,unsigned long ic,const float*Z,float*O);
void p128_add2(const float*B,const float*ne,float*C,const float*a,const float*x,unsigned long ic,const float*Z,float*O);
void p128_u32(const float*B,const float*ne,float*C,const float*a,const float*x,unsigned long ic,const float*Z,float*O);
void p128_add3(const float*B,const float*ne,float*C,const float*a,const float*x,unsigned long ic,const float*Z,float*O);
void p128_u33(const float*B,const float*ne,float*C,const float*a,const float*x,unsigned long ic,const float*Z,float*O);
void p128_add4(const float*B,const float*ne,float*C,const float*a,const float*x,unsigned long ic,const float*Z,float*O);
void p128_u34(const float*B,const float*ne,float*C,const float*a,const float*x,unsigned long ic,const float*Z,float*O);
#define TILE(F) void F(const float*,const float*,float*,const float*,const float*,unsigned long,const float*,float*);
TILE(p128_add5) TILE(p128_u35) TILE(p128_add6) TILE(p128_u36) TILE(p128_add7) TILE(p128_u37)
#define p128_store(B,N,C,NX,LD,A,X,I) p128_storea(B,N,C,A,X,I)
#define p128_add(B,N,C,NX,LD,A,X,I) p128_adda(B,N,C,A,X,I)

#define SAQ (H * H + 176)
_Static_assert(SAQ % 16 == 0, "A quadrant alignment");
_Static_assert(3*SAQ + H*H + 32 <= PBUF, "packed panel guard");
_Static_assert(sizeof POOL <= sizeof POOL4M._hp, "hugepage storage");
static inline __attribute__((always_inline)) void sa_finish(float *dst, V a, V b) {
V t = _mm256_add_ps(a,b);
__m128 l = _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t,1));
_mm_storel_pi((__m64 *)dst, _mm_add_ps(_mm_shuffle_ps(l,l,0x88),_mm_shuffle_ps(l,l,0xdd)));
}

static inline __attribute__((always_inline)) void sa_twins(float *dst, float *other, V p, V q) {
__m128 a = _mm_add_ps(_mm256_castps256_ps128(p), _mm256_extractf128_ps(p,1));
__m128 b = _mm_add_ps(_mm256_castps256_ps128(q), _mm256_extractf128_ps(q,1));
__m128 sums = _mm_add_ps(_mm_shuffle_ps(a,b,0x88),_mm_shuffle_ps(a,b,0xdd));
_mm_storel_pi((__m64 *)dst,sums);
_mm_storeh_pi((__m64 *)other,sums);
}
static inline __attribute__((always_inline)) V sa_dot(V a, V b, V c) {
return _mm256_fmadd_ps(_mm256_shuffle_ps(a,b,0x88),_mm256_shuffle_ps(a,b,0xdd),c);
}
/* After P5, C12 is dead until P6. Store S3 there for P7.
* A11 becomes S2, S1 becomes S4. Keep their biases separate. */
_Static_assert(RT>=H*H+32,"packed S3, including speculative loads");
static __attribute__((noinline,hot,aligned(64),optimize("O2,no-associative-math")))
void sa_all(float *restrict a,float *restrict b,const float *restrict d,
const float *restrict h,float *restrict s3) {
for(int r=0;r<H;r+=2){
V x={0},y={0},p={0},q={0},t={0},u1={0},u5={0};
_Pragma("GCC unroll 1")
for(int j=r*H;j<(r+2)*H;j+=32){
_Pragma("GCC unroll 2")
for(int i=j;i<j+32;i+=16){
V va=_mm256_load_ps(a+i),vb=_mm256_load_ps(a+i+8);
V vc=_mm256_load_ps(b+i),vd=_mm256_load_ps(b+i+8);
if(i!=j){u1=sa_dot(va,vb,u1);u5=sa_dot(vc,vd,u5);}
V l=vc-va,u=vd-vb;
_mm256_store_ps(a+i,l); _mm256_store_ps(a+i+8,u);
if(i!=j)x=sa_dot(l,u,x);
V c=_mm256_load_ps(d+i),f=_mm256_load_ps(d+i+8);
V w=c-l,v=f-u;
_mm256_store_ps(s3+i,w); _mm256_store_ps(s3+i+8,v);
if(i!=j){y=sa_dot(c,f,y);p=sa_dot(w,v,p);}
V m=_mm256_load_ps(h+i),n=_mm256_load_ps(h+i+8);
V e=m-l,g=n-u;
_mm256_store_ps(b+i,e); _mm256_store_ps(b+i+8,g);
if(i!=j){q=sa_dot(m,n,q);t=sa_dot(e,g,t);}
}
}
if(!r)u1=u5=p=_mm256_setzero_ps();
sa_twins(POOL.x1[0]+r,POOL.x31[0]+r,u1,u5);
sa_twins(xi+r,POOL.x4+r,x,y);
sa_twins(POOL.x7+r,POOL.x2+r,p,q);
sa_finish(POOL.x3u+r,t,_mm256_setzero_ps());
}
}
static inline int sa_base(int i,int h) {
return ((i>>7)*2+(h>>7))*SAQ+(i&126)*H+(i&1)*8+((h&64)?0:16);
}
/*! kamenlevi: the A sums in the order of the packed lines, next rows fetched into L2 */
/* e+,e- inspect coherence of two complete 128-wide subpanels.
 * The absolute sum gives an independent check for concentrated lines.
 * For one 256-value line, effective length = 2*l1^2/(e+ + e-). */
#define AI static inline __attribute__((always_inline))
typedef struct {V p,m,l;} Meter;
AI V see(Meter *s,V z,V x,V y){
V mask=_mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
V a=_mm256_and_ps(x,mask),b=_mm256_and_ps(y,mask);
s->p=_mm256_fmadd_ps(x+y,x+y,s->p);
s->m=_mm256_fmadd_ps(x-y,x-y,s->m);
s->l+=a+b;
return _mm256_max_ps(z,_mm256_max_ps(a,b));
}
AI float sum8(V x){
__m128 a=_mm_add_ps(_mm256_castps256_ps128(x),_mm256_extractf128_ps(x,1));
a=_mm_add_ps(a,_mm_movehl_ps(a,a));return _mm_cvtss_f32(_mm_add_ss(a,_mm_shuffle_ps(a,a,85)));
}
AI float peak8(V v){
__m128 a=_mm_max_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1));
a=_mm_max_ps(a,_mm_movehl_ps(a,a));return _mm_cvtss_f32(_mm_max_ss(a,_mm_shuffle_ps(a,a,85)));
}
AI float safe_scale(V z,float lo,float hi){
float f=peak8(z);
return f>=0x1p-44f&&f<0x1p44f&&lo>=32*f*f&&hi<=158*f*f?f:0;
}
AI void meter_row(Meter s,float *lo,float *hi){
float p=sum8(s.p),m=sum8(s.m),a=sum8(s.l);
V sg=_mm256_setr_ps(1,-1,1,-1,1,-1,1,-1);
float g=__builtin_fabsf(sum8((s.p+s.m)*sg));
float weak=(p+m-g)*.5f;
*lo=*lo<p?*lo:p;*lo=*lo<m?*lo:m;*lo=*lo<weak?*lo:weak;
*hi=*hi>p?*hi:p;*hi=*hi>m?*hi:m;
if(a*a<64*(p+m))*lo=0;
}
/* Collect three measures for each eight-column group in registers.
 * Consecutive groups use one 64-byte segment of each original row. */
AI void inspect_cols(Meter w,V *lo,V *hi){
V small=_mm256_cmp_ps(w.l*w.l,64*(w.p+w.m),_CMP_LT_OQ);
*lo=_mm256_andnot_ps(small,_mm256_min_ps(*lo,_mm256_min_ps(w.p,w.m)));
*hi=_mm256_max_ps(*hi,_mm256_max_ps(w.p,w.m));
}
static __attribute__((noinline,hot,optimize("O3,no-unroll-loops")))
float column_scale(const float *restrict b){
V z0={0},z1={0},lo=_mm256_set1_ps(0x1p125f),hi={0};
for(int i=0;i<512;i+=256)for(int j=0;j<512;j+=16){
Meter u={0},v={0};
_Pragma("GCC unroll 1")
for(int k=0;k<128;k++){
const float *p=b+512*(i+k)+j;
z0=see(&u,z0,_mm256_loadu_ps(p),_mm256_loadu_ps(p+65536));
z1=see(&v,z1,_mm256_loadu_ps(p+8),_mm256_loadu_ps(p+65544));
}
inspect_cols(u,&lo,&hi);inspect_cols(v,&lo,&hi);
}
return safe_scale(_mm256_max_ps(z0,z1),-peak8(-lo),peak8(hi));
}
/* Logical K maps to (k&15)+4*(k&16)+8*(k&32)+((k&192)>>2)+((k&256)>>1).
 * A quartet always consists of two physical K128 pairs. B uses the same map. */
static __attribute__((noinline,noclone,hot,aligned(64),optimize("O3")))
float packed_sums_a(const float *restrict X,float (*restrict S)[PBUF]){
V peak={0};float lo=0x1p125f,hi=0;
for(int i=0;i<256;i++)for(int g=0;g<2;g++){
Meter xy={0},zw={0};
for(int n=0;n<4;n++){
int h=(n^1)*64,base=sa_base(i,h)+g*128;
const float *p=X+i*512+g*256+(h>>2);
_Pragma("GCC unroll 2")
for(int t=0;t<32;t+=8){
const float *w=p+(t&15)+4*(t&16);int k=base+4*t;
V a=_mm256_loadu_ps(w),b=_mm256_loadu_ps(w+128);
peak=see(&xy,peak,a,b);
V c=_mm256_loadu_ps(w+131072),d=_mm256_loadu_ps(w+131200);
peak=see(&zw,peak,c,d);
if(i>=H&&h<H){
a+=_mm256_loadu_ps(w+32);b+=_mm256_loadu_ps(w+160);
c+=_mm256_loadu_ps(w+131104);d+=_mm256_loadu_ps(w+131232);
}
V u=c+d,v=u-a;
_mm256_store_ps(S[QA0]+k,u);_mm256_store_ps(S[QA1]+k,v);
_mm256_store_ps(S[QA2]+k,a-c);_mm256_store_ps(S[QA3]+k,b-v);
_mm256_store_ps(S[QA4]+k,d);_mm256_store_ps(S[QA5]+k,a);_mm256_store_ps(S[QA6]+k,b);
}}
meter_row(xy,&lo,&hi);meter_row(zw,&lo,&hi);
}
return safe_scale(peak,lo,hi);
}
#define PANEL 4240
_Static_assert(PANEL >= 4128 && PANEL % 16 == 0, "panel correction and alignment");
_Static_assert(16 * PANEL <= PBUF, "packed operand exceeds TB");

#define DOT7_LOAD(O,I) \
"prefetcht0 1024+" #O "(%[x],%[" #I "])\n\tprefetcht0 1024+" #O "(%[y],%[" #I "])\n\tprefetcht0 1024+" #O "(%[p],%[" #I "])\n\t" \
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

/*! kamenlevi: raw stores. The first three products of a leaf are kept without their row and column corrections; the tiles that add to them later carry the sums. */
static inline __attribute__((always_inline)) void vplus(float *d, const float *a, int n) { for (int i = 0; i < n; i += 8) _mm256_store_ps(d+i, _mm256_add_ps(_mm256_load_ps(d+i), _mm256_load_ps(a+i))); }
static inline __attribute__((always_inline)) void vminus(float *d, const float *a, int n) { for (int i = 0; i < n; i += 8) _mm256_store_ps(d+i, _mm256_sub_ps(_mm256_load_ps(d+i), _mm256_load_ps(a+i))); }
#define ROW2(F,c,n) do { F(c, n, 32); F((c)+32, n, 32); } while (0)
#define nS (POOL4M.s.saved)
/*! SohaibAli9: the products P1, P6 and P7 are kept without row and column corrections. E carries their sums (rows 4 x 128, columns 4 x 4 x 32; c12 and c21 relative to c22)
* to the products that finish C. EO: own sums plus those of the partial result added here. */
static inline __attribute__((always_inline)) void EO(float *e, const float *v, int n) { for (int i = 0; i < n; i += 8) _mm256_store_ps(e+i, _mm256_add_ps(_mm256_load_ps(e+i-ESZ), _mm256_load_ps(v+i))); }
#define ER(q) (e+(q)*128)
#define EN(q) (e+512+(q)*128+32*k)
static __attribute__((noinline,noclone,hot,aligned(64),optimize("O2"))) void packed256(
float *A, float *B, float *C, const float *next_b, int next_lb, int ai, float *e) {
float *a11=A, *a12=A+SAQ, *a21=A+2*SAQ, *a22=A+3*SAQ;
float *b12=B+4*PANEL, *b21=B+8*PANEL, *b22=B+12*PANEL;
float *c12=C+RT, *c21=C+DN, *c22=c21+RT, *x1=POOL.x1[0],*x3=POOL.x31[0];(void)ai; (void)next_b; (void)next_lb; x1[0]=x1[1]=0;
for (int k=3; k>=0; --k) {
float *p=B+k*PANEL;
first_panel(C+CP(k),p,0,a11,p,p+4096,NULL,NULL); ROW2(vminus,C+CP(k),p+4096);
p128_store(p,p+4096,C+CP(k)+2*PAD_STRIDE,k?p-PANEL:b12+3*PANEL,32,a11+2*H,x1+2,63);
}
x3[0]=x3[1]=0;
for (int k=3; k>=0; --k) {
float *t=b12+k*PANEL;
first_panel(c22+CP(k),t,0,a21,t,ny[k],NULL,NULL); ROW2(vminus,c22+CP(k),ny[k]); vplus(__builtin_memset(nS[k],0,128),ny[k],32);
p128_store(t,ny[k],c22+CP(k)+2*PAD_STRIDE,k?t-PANEL:b22,32,a21+2*H,x3+2,63);
}
sa_all(a11,a21,a22,a12,c12); POOL.x7[0]=POOL.x7[1]=0;
for (int k=0; k<4; ++k) {
packed_t23(b22+k*PANEL,b12+k*PANEL,B+k*PANEL,ny[k],c12,c21+CP(k)); ROW2(vminus,c21+CP(k),ne_buf); vplus(ny[k],B+k*PANEL+4096,32); vplus(ny[k],nS[k],32); vplus(ny[k],ne_buf,32); vminus(b22+k*PANEL+4096,ne_buf,32);
p128_store(B+k*PANEL,ne_buf,c21+CP(k)+2*PAD_STRIDE,k<3?b22+(k+1)*PANEL:b12+3*PANEL,32,c12+2*H,POOL.x7+2,63);
}
vplus(xi,x1,H); vplus(xi,x3,H); vplus(xi,POOL.x7,H); EO(ER(3),xi,H); for (int k=3; k>=0; --k)
{ EO(EN(3),ny[k],32); p128_u3a(b12+k*PANEL,ny[k],C+CP(k),a11,xi,64); }
vminus(POOL.x3u,POOL.x7,H); vplus(POOL.x2,x1,H); vminus(POOL.x4,x3,H); POOL.x2[0]=POOL.x2[1]=0; EO(ER(1),POOL.x3u,H); EO(ER(0),POOL.x2,H); EO(ER(2),POOL.x4,H);
for (int k=0; k<4; ++k) {
float *p=b22+k*PANEL; EO(EN(1),p+4096,32);
p128_add(p,p+4096,c12+CP(k),k<3?p+PANEL:b21,32,a21,POOL.x3u,64);
}
for (int k=0; k<4; ++k) {
float *p=b21+k*PANEL;
first_panel_dual(C+CP(k),p,b12+k*PANEL,ny[k],a12); ROW2(vminus,C+CP(k),p+4096); vplus(p+4096,B+k*PANEL+4096,32); vminus(ny[k],nS[k],32); EO(EN(0),p+4096,32); EO(EN(2),ny[k],32);
if(k<3)for(int i_=0;i_<4128;i_+=16)_mm_prefetch((const char*)(p+PANEL+i_),_MM_HINT_T1); p128_add(p,p+4096,C+CP(k)+2*PAD_STRIDE,k<3?p+PANEL:b12+3*PANEL,32,a12+2*H,POOL.x2+2,63);
}
for (int k=3; k>=0; --k)
p128_add(b12+k*PANEL,ny[k],c21+CP(k),k?b12+(k-1)*PANEL:next_b,k?32:next_lb,a22,POOL.x4,64); __asm__ volatile("jmp 1f\n.skip 24,0xcc\n1:");
}
#define Z2 (-68368)

static inline __attribute__((always_inline)) void two_rows(float *c, const float *z, float *o, const int kind) {
for (int r = 0; r < 2; ++r) for (int x = 0; x < 32; x += 8) { const int k = r * 32 + x; V v = _mm256_add_ps(_mm256_load_ps(c + k), _mm256_load_ps(z + k));
if (kind == 3 || kind == 6) v = _mm256_add_ps(v, _mm256_load_ps(POOL.q[QA2]+(z-POOL.q[QA5])+k));
if (kind == 1) _mm256_store_ps(c + k, v); else if (kind > 4) _mm256_storeu_ps(o + r * 512 + x, v); else _mm256_stream_ps(o + r * 512 + x, v); }
}
/* Signed prefix bound for the four unseeded P6 of P6 sums.
 * For sign s, direct 2sxy <= x^2+y^2. For paired (a,b),(c,d),
 * (a+sb)^2+(c+sd)^2-2s(a+d)(b+c)=(a-sc)^2+(b-sd)^2.
 * Match the same sign and the same quarter on both operands. */
static float peak6;
static __attribute__((noinline,hot,optimize("O3,no-unroll-loops")))
float guard6(const float *left,const float *right){
float high=0;
for(int t=0;t<4;t++){
float ap=0,am=0;
for(int i=0;i<128;i++){
const float *a=left+(i&126)*128+(i&1)*8+64*t;
V h=_mm256_load_ps(a),k=_mm256_load_ps(a+32);
V v=_mm256_load_ps(a+16),w=_mm256_load_ps(a+48);
V x=_mm256_shuffle_ps(v,w,136),y=_mm256_shuffle_ps(v,w,221);
V d=h*h+k*k;
float p=sum8(d+(x+y)*(x+y)),m=sum8(d+(x-y)*(x-y));
ap=ap>p?ap:p;am=am>m?am:m;
}
V bp={0},bm={0};
for(int j=0;j<128;j+=8){
const float *b=right+(j/32)*PANEL+1024*t;
int u=j&24,z=32+4*(j&16)+2*(j&8);
V d={0},p={0},m={0};
_Pragma("GCC unroll 2")
for(int r=0;r<8;r++){
const float *q=b+128*r;
V h=_mm256_load_ps(q+u),k=_mm256_load_ps(q+u+64);
V x=_mm256_load_ps(q+z),y=_mm256_load_ps(q+z+8);
d+=h*h+k*k;p+=(x+y)*(x+y);m+=(x-y)*(x-y);
}
bp=_mm256_max_ps(bp,d+p);bm=_mm256_max_ps(bm,d+m);
}
float p=ap+peak8(bp),m=am+peak8(bm);
high=high>p?high:p;high=high>m?high:m;
}
return high;
}
AI void record6(const float *a,const float *b){
float x=guard6(a,b);peak6=peak6>x?peak6:x;
}
#define LEAF_AT hot,
#define EE(K,e,v,n) do { if(K==1) EO(e,v,n); else vplus(v,e,n); } while(0)
#define LEAF(K) static __attribute__((noinline,noclone,LEAF_AT aligned(64),optimize("O2"))) void packed256_##K( \
float *A, float *B, float *C, const float *next_b, int next_lb, int ai, const float *Z, float *O, float *e) { \
float *a11=A, *a12=A+SAQ, *a21=A+2*SAQ, *a22=A+3*SAQ; \
float *b12=B+4*PANEL, *b21=B+8*PANEL, *b22=B+12*PANEL; \
float *c12=C+RT, *c21=C+DN, *c22=c21+RT, *x1=POOL.x1[0],*x3=POOL.x31[0];(void)ai; (void)next_b; (void)next_lb; x1[0]=x1[1]=0; \
for (int k=3; k>=0; --k) { \
float *p=B+k*PANEL; \
first_panel(C+CP(k),p,0,a11,p,p+4096,NULL,NULL); ROW2(vminus,C+CP(k),p+4096); \
p128_store(p,p+4096,C+CP(k)+2*PAD_STRIDE,k?p-PANEL:b12+3*PANEL,32,a11+2*H,x1+2,63); \
} \
x3[0]=x3[1]=0; \
for (int k=3; k>=0; --k) { \
float *t=b12+k*PANEL; \
first_panel(c22+CP(k),t,0,a21,t,ny[k],NULL,NULL); ROW2(vminus,c22+CP(k),ny[k]); vplus(__builtin_memset(nS[k],0,128),ny[k],32); \
p128_store(t,ny[k],c22+CP(k)+2*PAD_STRIDE,k?t-PANEL:b22,32,a21+2*H,x3+2,63); \
} \
if(K==1&&ai==1)record6(a21,b12); sa_all(a11,a21,a22,a12,c12); POOL.x7[0]=POOL.x7[1]=0; \
for (int k=0; k<4; ++k) { \
packed_t23(b22+k*PANEL,b12+k*PANEL,B+k*PANEL,ny[k],c12,c21+CP(k)); ROW2(vminus,c21+CP(k),ne_buf); vplus(ny[k],B+k*PANEL+4096,32); vplus(ny[k],nS[k],32); vplus(ny[k],ne_buf,32); vminus(b22+k*PANEL+4096,ne_buf,32); \
p128_store(B+k*PANEL,ne_buf,c21+CP(k)+2*PAD_STRIDE,k<3?b22+(k+1)*PANEL:b12+3*PANEL,32,c12+2*H,POOL.x7+2,63); \
} \
if(ai<5)record6(a11,b12); if(K==1&&ai==1){record6(c12,B);record6(a21,b22);} vplus(xi,x1,H); vplus(xi,x3,H); vplus(xi,POOL.x7,H); EE(K,ER(3),xi,H); for (int k=3; k>=0; --k) { EE(K,EN(3),ny[k],32); \
if(K==1)p128_q4(b12+k*PANEL,qpart,C+CP(k),a11,xi,64,Z+DN+RT+CP(k));else p128_u3##K(b12+k*PANEL,ny[k],C+CP(k),a11,xi,64,Z+DN+RT+CP(k),O+128*512+128+32*k); } \
vminus(POOL.x3u,POOL.x7,H); vplus(POOL.x2,x1,H); vminus(POOL.x4,x3,H); POOL.x2[0]=POOL.x2[1]=0; EE(K,ER(1),POOL.x3u,H); EE(K,ER(0),POOL.x2,H); EE(K,ER(2),POOL.x4,H); \
for (int k=0; k<4; ++k) { \
float *p=b22+k*PANEL; EE(K,EN(1),p+4096,32); \
p128_add##K(p,p+4096,c12+CP(k),a21,POOL.x3u,64,Z+RT+CP(k),O+128+32*k); \
} \
for (int k=0; k<4; ++k) { \
float *p=b21+k*PANEL; \
first_panel_dual(C+CP(k),p,b12+k*PANEL,ny[k],a12); if(K==1) ROW2(vminus,C+CP(k),p+4096); vplus(p+4096,B+k*PANEL+4096,32); vminus(ny[k],nS[k],32); if(K>1){ vplus(B+k*PANEL+4096,EN(0),32); ROW2(vplus,C+CP(k),B+k*PANEL+4096); } EE(K,EN(0),p+4096,32); EE(K,EN(2),ny[k],32); \
two_rows(C+CP(k),Z+CP(k),O+32*k,K); if(k<3)for(int i_=0;i_<4128;i_+=16)_mm_prefetch((const char*)(p+PANEL+i_),_MM_HINT_T1); p128_add##K(p,p+4096,C+CP(k)+2*PAD_STRIDE,a12+2*H,POOL.x2+2,63,Z+CP(k)+2*PAD_STRIDE,O+32*k+1024); \
} \
if(K==1&&ai==1)record6(a22,b12); for (int k=3; k>=0; --k) \
p128_add##K(b12+k*PANEL,ny[k],c21+CP(k),a22,POOL.x4,64,Z+DN+CP(k),O+128*512+32*k); if(K==4) __asm__ volatile("jmp 1f\n.skip 124,0xcc\n1:"); else if(K==2||K==3) __asm__ volatile("jmp 1f\n.skip 60,0xcc\n1:"); \
}
LEAF(1)
LEAF(2)
LEAF(3)
LEAF(4)

/*! kamenlevi: packing B in sweeps: 2 whole records of each of the 8 panels are written in one run, while the rows of the next sweep come into L2 in row order. */
static __attribute__((noinline,noclone,hot,aligned(64),optimize("O3,no-unroll-loops"))) void pack_right(const float *restrict X, float (*restrict S)[PBUF]) {
__asm__ volatile("jmp 1f\n\t.skip 4608,0xcc\n1:");
enum {s=512,q=128*s,SW=1};
float *restrict o0 = S[QB0], *restrict o1 = S[QB1], *restrict o2 = S[QB2], *restrict o3 = S[QB3], *restrict o4 = S[QB4], *restrict o5 = S[QB5], *restrict o6 = POOL.q14;
#define ST6(o, a, b, c, d) do { const int k_ = (o); V t1 = _mm256_sub_ps(b, a), t2 = _mm256_sub_ps(d, t1); _mm256_store_ps(o0+k_, t1); _mm256_store_ps(o1+k_, t2); \
_mm256_store_ps(o2+k_, _mm256_sub_ps(d, b)); _mm256_store_ps(o3+k_, _mm256_sub_ps(c, t2)); _mm256_store_ps(o4+k_, a); _mm256_store_ps(o5+k_, c); _mm256_store_ps(o6+k_, d); } while (0)
for (int m = 0; m < 2; ++m) for (int i0 = 0; i0 < 64; i0 += 2 * SW) {
const int nx = i0 + 2 * SW, pf = nx < 64 || !m; const float *N = X + (size_t)(nx < 64 ? m*32+(nx&15)+4*(nx&16)+8*(nx&32) : 32) * s; int n = 0;
for (int c = 0; c < 4; ++c) for (int i = i0; i < nx; i += 2, ++n) {
const float *x = X + (size_t)(m*32+(i&15)+4*(i&16)+8*(i&32)) * s + c * 32, *y = x + 16 * s, *f = N + (size_t)(n < 2 * SW ? n : 16 - 2 * SW + n) * s;
for (int g = 0; g < 2; ++g) _Pragma("GCC unroll 8") for (int e = 0; e < 8; ++e) {
const float *p = e < 4 ? y + g * s + 8 * e : x + g * 16 + (e & 1) * s + (e & 2) * 4; const int l = g * 64 + 8 * e, o = m * 8 * PANEL + i * 64 + c * PANEL + l;
if (pf) _Pragma("GCC unroll 2") for (int u = 0; u < 32; u += 16) { _mm_prefetch((const char *)(f + l * 4 + u), _MM_HINT_T1); _mm_prefetch((const char *)(f + l * 4 + u + q), _MM_HINT_T1); }
V a = _mm256_loadu_ps(p), b = _mm256_loadu_ps(p + 256), d = _mm256_loadu_ps(p + q), t = _mm256_loadu_ps(p + q + 256); 
ST6(o, a, b, d, t); p += H;
V a2 = _mm256_loadu_ps(p), b2 = _mm256_loadu_ps(p + 256), d2 = _mm256_loadu_ps(p + q), e2 = _mm256_loadu_ps(p + q + 256); 
if (!m) { a2 = _mm256_sub_ps(a2, a); b2 = _mm256_sub_ps(b2, b); d2 = _mm256_sub_ps(d2, d); e2 = _mm256_sub_ps(e2, t); }
ST6(o + 4 * PANEL, a2, b2, d2, e2);
}
}
}

__asm__ volatile("jmp 1f\n\t.skip 3968,0xcc\n1:");
#undef ST6
}
#undef LEAF_AT
#define LEAF_AT section(".text.kl_unaligned"),
LEAF(5)
LEAF(6)
LEAF(7)
_Static_assert((offsetof(__typeof__(POOL4M.s), q14) - offsetof(__typeof__(POOL4M.s), q) - 13 * sizeof POOL.q[0]) % 4096 == 0, "place of q14");

__attribute__((hot, noinline, aligned(4096))) static int outer512(const float *A, const float *B, float *C) {
float aa=packed_sums_a(A,POOL.q),bb=column_scale(B);
if(__builtin_expect(!(aa>0&&bb>0&&aa<=1.25f*bb&&bb<=1.25f*aa),0))return 1;

pack_right(B,POOL.q);
float (*q)[PBUF] = POOL.q; const int al = ((uintptr_t)C & 63) == 0;
packed256(q[QA5], q[QB4], q[Q_P], q[QB1]+3*PANEL, 32, 5, (Eflat+1*ESZ));
peak6=0;
packed256_1(q[QA1], q[QB1], q[QA5], q[QB2]+3*PANEL, 32, 1, q[Q_P], C, (Eflat+2*ESZ));
if(__builtin_expect(!(peak6<=508*aa*bb),0))return 1;
packed256_1(q[QA2], q[QB2], q[QB4], q[QB0]+3*PANEL, 32, 2, q[QA5], C, (Eflat+3*ESZ));
if(__builtin_expect(!(peak6<=508*aa*bb),0))return 1;
for (int i = 0; i < 1024; i += 8) _mm256_store_ps((Eflat+4*ESZ)+i, _mm256_sub_ps(_mm256_load_ps((Eflat+2*ESZ)+i), _mm256_load_ps((Eflat+3*ESZ)+i)));
if (__builtin_expect(al, 1)) {
packed256_2(q[QA0], q[QB0], q[QA2], POOL.q14+3*PANEL, 32, 0, q[QB4], C + 256 * 512 + 256, (Eflat+3*ESZ));
packed256_3(q[QA3], POOL.q14, q[QB2], q[QB3]+3*PANEL, 32, 3, q[QA5], C + 256, (Eflat+4*ESZ));
packed256_4(q[QA4], q[QB3], q[QA3], q[QB5]+3*PANEL, 32, 4, q[QB4], C + 256 * 512, (Eflat+3*ESZ));
packed256_4(q[QA6], q[QB5], q[QA4], q[QA2], 32, 6, q[Q_P], C, (Eflat+1*ESZ));
_mm_sfence();
} else {
packed256_5(q[QA0], q[QB0], q[QA2], POOL.q14+3*PANEL, 32, 0, q[QB4], C + 256 * 512 + 256, (Eflat+3*ESZ));
packed256_6(q[QA3], POOL.q14, q[QB2], q[QB3]+3*PANEL, 32, 3, q[QA5], C + 256, (Eflat+4*ESZ));
packed256_7(q[QA4], q[QB3], q[QA3], q[QB5]+3*PANEL, 32, 4, q[QB4], C + 256 * 512, (Eflat+3*ESZ));
packed256_7(q[QA6], q[QB5], q[QA4], q[QA2], 32, 6, q[Q_P], C, (Eflat+1*ESZ));
}
return !(peak6<=508*aa*bb);
}

#endif

__attribute__((hot, aligned(64)))
void kl_fast(const float * restrict A, const float * restrict B, float * restrict C,
int M, int N, int K) {
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
if (__builtin_expect(((M ^ 512) | (N ^ 512) | (K ^ 512)) == 0, 1)) {
if(outer512(A,B,C))wide(A,B,C,M,N,K);
return;
}
#endif
wide(A, B, C, M, N, K);
}

__attribute__((hot, aligned(64))) void challenge_gemm(const float *A, const float *B, float *C, int M, int N, int K) {
if (__builtin_expect(((M ^ 512) | (N ^ 512) | (K ^ 512)) != 0, 0)) { kl_fast(A, B, C, M, N, K); return; }
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
#if defined(__linux__) && defined(MADV_HUGEPAGE)
static int hp_done;
if (__builtin_expect(!hp_done,0)) { hp_done=1; int saved=errno; madvise(&POOL4M, sizeof POOL4M, MADV_HUGEPAGE); madvise(&POOL4M, sizeof POOL4M, 23); madvise(&POOL4M, sizeof POOL4M, 25);  errno=saved; }
#endif
if (__builtin_expect(outer512(A, B, C), 0)) wide(A, B, C, M, N, K);
#else
kl_fast(A, B, C, M, N, K);
#endif
}

