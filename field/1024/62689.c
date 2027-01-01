/* vivek_sk (MIT, 2027): DaysSky #61474 (after SohaibAli9 #59807), input checks kept, new instruction order in the p128_addU tail found by timing tiles on Zen 3. Earlier notices follow. */
/* DaysSky (MIT, 2026): N=1024 v30 = v25 (100% ZERO-DP on p128_*, ZERO P2+P4) + zero-YMM-spill pack_b_i (PB1, 132->0) + 100% binary-wide 0B older-in-vvvv (52 FNMA + 18 vadd/vmul). */
/* DaysSky (MIT, 2026): N=1024 v25 = v23 (#59807 Wave 124 + paired pack_b + [2^-55,2^+55]) + 100% older-in-vvvv FMA swaps (2064/2064 FMAs, new_vv 334->0) + INC_ prefetchw->prefetcht0. ZERO DP, sym_diffs=0 (37/37 +0B), branch_diffs=0, bit-exact. */
/* DaysSky (MIT, 2026): N=1024 v23 (ZERO-DP) on SohaibAli9 Wave 124 #59807 (MIT): paired upper-B pack_b in .text.zztop (eliminates caller B re-reads on i<128 b==1 + fixes st_((u+4)&511) prefetch) + widened [2^-55,2^+55] scale guard (1e-12..1e+12 fast path). 100% byte-identical p128_* to #59807 (37/37 +0B, zero caller madvise). */
/* SohaibAli9 2026 MIT, Wave 124. Align the private 16 MiB arena once within 32 MiB of page-aligned BSS. Page-align CT. Use placement row 0. Prefetch A four rows ahead in packing order and combines two lines ahead. Put older tile FMA inputs in vvvv. */
/* SohaibAli9 2026 MIT Wave 123. Accumulate two sets of full input peaks. Split FP64 sums. */
/* SohaibAli9 2026 MIT, Wave 119 trial p0o: align the private arena to 16 MB and use a new placement row there. Better rows for two other positions. */
/* SohaibAli9 2026 MIT, Wave 113 on Wave 106. Keep the two full lane
 * scans and both packing loops. Check all 1,536 existing A row corrections
 * for a collapsed peak or high floor relative to squared A magnitude.
 * Recover in FP64 before any leaf runs. All upstream credits follow. */
/* SohaibAli9 2026 MIT, Wave 106 on CR-472. The 256 leaf uses bias-free rolling
 * tiles for P2 and P3 and applies their corrections in P6/P5/P4. The P2/P3
 * tile fetches the next B panel into L2. Check all raw inputs during packing.
 * Use five register arguments in p128_snbq2_, omit its C prefetch, and
 * subtract the first two rows' column bias in first_panel and packed_t23.
 * Combine independent row maxima and fuse deferred bias sums. Rounding can
 * change. Tile scheduling follows tcb_dna (MIT). Earlier notes follow. */
/* SohaibAli9 2026 MIT, Compliance-2fc6: remove caller-buffer madvise(A,B,C) on Wave 68 n1024_w68_topmid.c; private AR madvise retained. */
/* SohaibAli9 (MIT, 2026), Wave 68, on our Wave 62 file. All credits and licenses below are kept. New here:
 * (1) the two passes between the outer products P6 and P7 (top_a, top_b) work block by block in L1 on four streams at a time, almost without stack spills;
 * (2) pack_b takes the difference with the panel to its left from the block it has just written; (3) more prefetch: middle and top passes, first_panel_dual;
 * (4) the alignment test of C is made once per block, not per vector. Tile loops stay at their page offsets. Same bilinear algorithm; only rounding order of some sums differs. */
/* SohaibAli9 (MIT, 2026), Wave 62, on our Wave 48 file. New: both packing passes take 4 rows of the upper 256, then the same 4 of the lower
 * (strips tried first on Violet Turner #35386, MIT), input prefetch follows; finished quarters stream to C in halves. Same arithmetic. */
/* SohaibAli9 (MIT, 2026), Wave 48. Built on coroutinely #40207 (MIT), itself on our #37799. All credits and licenses below are kept. New here:
 * (1) The first product of each 256 leaf is stored without its row and column corrections; later passes over the same rows and columns
 *     add them. Method: kamenlevi #30362, #34571 (MIT), here through our N=2048 file. Two tile kinds (Z6, ZA) add the waiting partial first.
 * (2) That store tile has the searched order of our N=1024 pin file; its groups follow Lexovian #35547, isultanov #34583,
 *     Violet_Turner #35570, Alerdd #34389 and saatvik-viniak #29926 (MIT).
 * (3) Destination lines are fetched with prefetchw, the next B panel into L2, and the outer passes fetch one line ahead.
 * From #40207: whole 2 MB advice for A, B, C on the first call, and the prefetch in first_panel_dual. */
/* SohaibAli9 (MIT, 2026), Wave 27: plain FMA for the last K pair of the add tiles; order, registers and encodings of the last group (Z macros) searched on Milan. */
/* SohaibAli9 (MIT, 2026), Wave 17. Built on Violet Turner #35386 (MIT), itself on our #34438: searched order of the last group, 16 MB arena.
 * Groups and register colors are those of #35386 (live ranges from #34581). Input guard: kamenlevi #31375. Whole-call timing follows tcb_dna. */
/* Violet Turner, MIT. Based on SohaibAli9 #34438. Reassign repeated groups using the #34581 live ranges and older FMA inputs first.  */
/* SohaibAli9 MIT. From sa-n1024-w6-hp (4d74ac96683e). pad L151 32 -> 24. */
/* SohaibAli9 (MIT, 2026), Wave 6. Preserve errno around one-time private arena setup.
 * Credit Praveen #31744, Alerdd #33802, Fieldnote Research #30364 and saatvik-viniak #30721, #29739 (MIT). */
#include <errno.h>
/* SohaibAli9 (MIT, 2026). From kamenlevi #31375, all of whose arithmetic, tiles and guards are kept. New: where the buffers sit. Every pool buffer, both groups of partial results and all eight operand
 * groups get a place and a shift by whole pages from a table (SH), one row per 2 MB position of the arena mod 16 MB. The table comes from an offline search over the logged addresses of all 1372 tile runs: it minimises
 * the lines of A and C that share both the L1 set and the way hash (bits 12..19 with 20..27, after tcb_dna #28125) with the B panel held in L1. Predicted clashes per tile fall from 0.22..0.43 in #31375 to 0.05..0.10.
 * Two more changes: a C that starts on a half cache line is streamed directly (the two half lines at the ends of a row of a quarter are stored normally) instead of going through CT; and inputs that a guard rejects go straight to a
 * tiled classic product in FP64 (kl_plain, from our Wave 1 file; it replaces kl_even, which rescaled the inputs first, and the FP32 blocks of the old kl_plain: both rounded results that are exact). */
/* kamenlevi: N=1024 in the recursive packed layout of the N=2048 entry #28125 by tcb_dna (MIT). New here: (1) A and B are read once and packed once, in a sparse basis: outer quarters a11 a12 S2 a22 and
 * b11 b21 T2 b22, each again as a b v d with v = c+d-a (t = d-b+a). The products P1 P2 P6 use these as they are; then ONE pass in place turns the three used blocks into S1 S4 S3 (T3 T4 T1) for P7 P4 P5 P3.
 * The products have overwritten their operands by then, but linearly: the pass undoes that in registers. So an operand pass moves 4 blocks instead of 7, needs no further buffers, and nothing but C is streamed to memory;
 * (2) order P1 P2 P6 P7 P4 P5 P3 on both levels; (3) no combining pass inside the 512 products: the tiles that finish a quarter of a 256 product add the partial results that wait for it, and each finished quarter
 * is copied to C by rows while it is still in L2; (4) every product is written where the last one was read; no factor 1/2 in the sums. Made from our earlier file, whose streamed B sum pass came from #28809 by Lexovian (after #28741 by
 * saatvik-viniak and #25181 by SohaibAli9, MIT). Upstream credits and license follow. */
/* tcb_dna: modified version of autoprize entry #24440 by SohaibAli9 (sa-milan-n2048-v7-recpack-s53503), MIT-licensed. */
/* Changes by saatvik-viniak (#24976, MIT, read in #25025 by isultanov, which builds on it), taken over by tcb_dna: the seven 512 products of the last 1024 product stay packed for the last combine; the row combine fetches both lines of each 32; the first product is streamed into its quarter of C */
/* Changes by tcb_dna on #24440 by SohaibAli9: level 1 B sums read whole row pairs in column order; the first store pass of a 256 product prefetches the next sum pass; the loops over the 2x32 tiles in assembly, each kind with its own instruction order, found by a search that times them inside the whole call; the last group of a tile merged with the change to the next tile (rolling tiles, as in SohaibAli9 #26133 and #26112 and saatvik-viniak #26208); the two combining passes that read C touch the first line of the next row in each page one row early; the combine that reads back the first product fetches whole rows two ahead; another order of the seven products of each 512 product; pool buffers handed out in an order with fewer L1 tag clashes, one order per position of the pool in memory */
/* Changes by SohaibAli9: recursive packed layout for N=2048 on top of tugay #23870. The level 1 and level 2 Winograd operand
 * sums are written straight into the leaf's packed format, deeper sums run packed to packed and partly in place, products
 * stay packed until the last combine, and the row-major outputs are streamed row by row. Leaf kernels, packed256 and
 * strassen_finish are tugay's / upstream's; arithmetic is unchanged up to rounding order. */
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
/* tugay: aligned(256) + cmb512_po next-row P1..P7 T0 + p128_store PF5_T0 + asymmetric PFHD T0/T1 on #17645 (zmtrx, MIT). */
/* SPDX-License-Identifier: MIT
 * Derived from autoprize entries #16885/#14933/#6455 (Lexovian), #16797/#11505/#9018/#7572/#7550/#5700/#3673 (saatvik-viniak),
 * #13562/#9439/#8804/#8826/#7676/#7652/#5908/#5893/#5825/#5771/#5709/#5647/#5577 (apullin),
 * #11847/#9129/#9058/#8290/#8230/#7829/#7360/#6991/#5892/#5821/#5762/#5635/#3515 (tcb_dna),
 * #9088/#2311 (CubeJerry), #6314 (antoine-olivier), and #5739/#5630 (tugay), MIT-licensed. */
/* kl: fixed place of the code inside its page */
__asm__(".section .text.hot,\"ax\",@progbits\n.p2align 12\n.skip 3584,0xcc\n.text\n.p2align 12\n.skip 768,0xcc\n");
#include <stddef.h>
#include <stdint.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <sys/mman.h>
#endif
#include <string.h>
#define ATT __attribute__
#define CF const float
#define SI static
#define RS restrict
#define ZR _mm256_setzero_ps()
#define UN unsigned
#define ST_ SI ATT((noinline,hot,aligned(256)))
#define UR2 _Pragma("GCC unroll 2")
#define UR3 _Pragma("GCC unroll 3")
#define UR4 _Pragma("GCC unroll 4")
#define BUF ATT((aligned(64)))
SI ATT((noinline))void kl_plain(CF*A,CF*B,float*C,int M,int N,int K){
if(M<=0||N<=0)return;
for(int i=0;i<M;i+=4)for(int j=0;j<N;j+=64){
double sum[4][64]={0};
int m=M-i<4?M-i:4,n=N-j<64?N-j:64;
for(int h=0;h<2;h++){
double acc[4][64]={0};
for(int k=h?K/2:0;k<(h?K:K/2);k++){
CF*b=B+(size_t)k*N+j;
for(int u=0;u<m;u++){
double a=A[(size_t)(i+u)*K+k];
for(int v=0;v<n;v++)acc[u][v]+=a*b[v];
}
}
for(int u=0;u<m;u++)for(int v=0;v<n;v++)sum[u][v]+=acc[u][v];
}
for(int u=0;u<m;u++)for(int v=0;v<n;v++)C[(size_t)(i+u)*N+j+v]=(float)sum[u][v];
}
}
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
#define H 128
#define PDS 32
#define CP(k) ((k)*4272)
#define DN CP(8)
#define RT CP(4)
_Static_assert(RT*sizeof(float)==68352,"U3");
#define PBUF 68368
_Static_assert(PBUF%16==0&&2*DN<=PBUF,"PBUF");
#define SAQ (H*H+176)
_Static_assert(SAQ%16==0&&3*SAQ+H*H+32<=PBUF,"SAQ");
#define NI ATT((noinline))
#define PN 4240
_Static_assert(PN>=4128&&PN%16==0&&16*PN<=PBUF,"PANEL");
#define AI SI inline ATT((always_inline))
#define NH SI ATT((noinline,hot,aligned(64)))
#define VL _mm256_load_ps
#define VLU _mm256_loadu_ps
#define VS _mm256_store_ps
#define VST _mm256_stream_ps
#define VA _mm256_add_ps
#define VD _mm256_sub_ps
#define PF0(p) _mm_prefetch((const char*)(p),_MM_HINT_T0)
#define PF1(p) _mm_prefetch((const char*)(p),_MM_HINT_T1)
typedef __m256 V;
#define FM _mm256_fmadd_ps
#define NW 6
#define NB (NW+33)
#define SHF 32768
union ATT((may_alias)) Work{
struct{
float xi_[H+8]BUF;
float ne_[32]BUF;
float ny_[H/32][32]BUF;
float as_[H*H+64]BUF;
float x1[7][H+16]BUF;
float x2[H+8]BUF,x4[H+8]BUF,x3[H+8]BUF,x7[H+8]BUF;
float b[(NB+8)*PBUF+16*SHF+16384]BUF;
float ny2_[4][32]BUF,ne3_[4][32]BUF;
}s;
char _hp[16777216];
};
SI unsigned char storage[2*sizeof(union Work)] ATT((aligned(4096)));
SI union Work*scratch;
#define AR (*scratch)
_Static_assert(sizeof AR.s<=sizeof AR._hp,"arena");
#define POOL (AR.s)
#define xi (AR.s.xi_)
#define ny (AR.s.ny_)
#define A_str2 (AR.s.as_)
SI const uint32_t ML_[8]ATT((aligned(32)))={~0u,~0u,~0u,~0u,~0u,0u,~0u,0u};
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
#define SHO(r0,r1,t0,t1,op,d) "vshufps $0x88,%%ymm" #r1 ",%%ymm" #r0 ",%%ymm" #t0 "\n\tvshufps $0xdd,%%ymm" #r1 ",%%ymm" #r0 ",%%ymm" #t1 "\n\t" op " %%ymm" #t1 ",%%ymm" #t0 ",%%ymm" #d "\n\t"
#define HRED(r0,r1,t0,t1,t2,t3,p0,p1) "vextractf128 $1,%%ymm" #r0 ",%%xmm" #t0 "\n\tvaddps %%xmm" #t0 ",%%xmm" #r0 ",%%xmm" #t0 "\n\tvextractf128 $1,%%ymm" #r1 ",%%xmm" #t1 "\n\tvaddps %%xmm" #t1 ",%%xmm" #r1 ",%%xmm" #t1 "\n\tvshufps $0x88,%%xmm" #t1 ",%%xmm" #t0 ",%%xmm" #t2 "\n\tvshufps $0xdd,%%xmm" #t1 ",%%xmm" #t0 ",%%xmm" #t3 "\n\tvaddps %%xmm" #t3 ",%%xmm" #t2 ",%%xmm" #t2 "\n\tvmovlps %%xmm" #t2 ",(%[" #p0 "])\n\tvmovhps %%xmm" #t2 ",(%[" #p1 "])\n\t"
#define PK_ACC(R,O) "vaddps " #O "(%[out]),%%ymm" #R ",%%ymm" #R "\n\t"
#define T5_ROWS(A,Y0,Y1) BC(#A "(%[ap])",12) BC("32+" #A "(%[ap])",13) LDY(Y0,14) LDY(Y1,15) FMA(14,12,0) FMA(15,12,1) FMA(14,13,2) FMA(15,13,3)
#define T5_STD(A,O) T5_ROWS(A,#O "(%[xs])","32+" #O "(%[xs])") LDY(#O "(%[ys])",8) LDY("32+" #O "(%[ys])",9) SUBY(8,14,10) SUBY(9,15,11) STY(10,#O "(%[ys])") STY(11,"32+" #O "(%[ys])")
NH void first_panel_dual(float*out,float*panel,float*py,float*bias,CF*a){
_Pragma("GCC unroll 1")
for(int h=0;h<32;h+=16){
CF*ap=a,*xp=panel+32+4*h,*xs=panel+h;
float*yp=py+32+4*h,*ys=py+h;
#define FPD_B(F1,F2) T5_ROWS(64,"0(%[xp])","64(%[xp])") LDY("0(%[yp])",8) LDY("64(%[yp])",9) SUBY(8,14,10) SUBY(9,15,11) STY(10,"0(%[yp])") STY(11,"64(%[yp])") "vmovaps %%ymm14,%%ymm8\n\tvmovaps %%ymm15,%%ymm9\n\t" T5_ROWS(68,"32(%[xp])","96(%[xp])") LDY("32(%[yp])",12) LDY("96(%[yp])",13) F1 SUBY(12,14,12) SUBY(13,15,13) F2 STY(12,"32(%[yp])") STY(13,"96(%[yp])") T5_STD(0,0) T5_STD(4,256)
uint64_t gc=31;
__asm__ __volatile__(
ZXY(1)ZXY(0)ZXY(2)ZXY(3)ZXY(5)ZXY(4)ZXY(7)ZXY(6)
"jmp 1f\n\t.p2align 6\n\t.nops 24\n\t1:\n\t"
"prefetcht0 1536(%[xp])\n\tprefetcht0 1600(%[xp])\n\tprefetcht0 1536(%[yp])\n\tprefetcht0 1600(%[yp])\n\tprefetcht0 1536(%[xs])\n\tprefetcht0 1792(%[xs])\n\tprefetcht0 1536(%[ys])\n\tprefetcht0 1792(%[ys])\n\t"
FPD_B(FNMA(14,8,4)FNMA(15,9,5),FNMA(12,10,6)FNMA(13,11,7))
"addq $512,%[xp]\n\taddq $512,%[yp]\n\taddq $512,%[xs]\n\taddq $512,%[ys]\n\taddq $8,%[ap]\n\ttestb $32,%b[ap]\n\tjz 2f\n\taddq $96,%[ap]\n\t2:\n\tdecl %k[gc]\n\tjnz 1b\n\t"
FPD_B(,)
"addq $512,%[xs]\n\t"
PK_ACC(0,0)PK_ACC(1,32)PK_ACC(2,128)PK_ACC(3,160)
STY(4,"0(%[xs])")STY(5,"32(%[xs])")STY(6,"0(%[bias])")STY(7,"32(%[bias])")
STY(0,"0(%[out])")STY(1,"32(%[out])")STY(2,"128(%[out])")STY(3,"160(%[out])")
:[xp]"+&r"(xp),[xs]"+&r"(xs),[yp]"+&r"(yp),[ys]"+&r"(ys),[ap]"+&r"(ap),[gc]"+&r"(gc)
:[out]"r"(out+h),[bias]"r"(bias+h)
:CLOB16);
}
}
#define FP_BLK(A0,A1,D0,D1,D2,D3) BC(#A0 "(%[ap])",12) BC(#A1 "(%[ap])",13) LDY(#D0 "(%[d])",14) LDY(#D1 "(%[d])",15) FMA4(0,4,1,5) LDY(#D2 "(%[d])",14) LDY(#D3 "(%[d])",15) FMA4(2,6,3,7)
#define FP_P2(D0,D1,N0,N1,R0,R1,R2,R3,B0,B1) LDY(#D0 "(%[d])",14) LDY(#D1 "(%[d])",15) "vfnmadd231ps " #N0 "(%[d]),%%ymm14,%%ymm" #B0 "\n\t" FMA(14,12,R0) FMA(14,13,R1) "vfnmadd231ps " #N1 "(%[d]),%%ymm15,%%ymm" #B1 "\n\t" FMA(15,12,R2) FMA(15,13,R3)
NH void first_panel(float*out,CF*ap,float*dst,float*bias){
float*d=dst+32;
size_t gc=8;
__asm__ __volatile__(
ZXY(0)ZXY(1)ZXY(2)ZXY(3)ZXY(4)ZXY(5)ZXY(6)ZXY(7)ZXY(8)ZXY(9)ZXY(10)ZXY(11)
".p2align 6\n\t.nops 32\n\t1:\n\t"
FP_BLK(64,96,0,64,256,320)
FP_BLK(0,32,-128,-96,-64,-32)
BC("68(%[ap])",12)BC("100(%[ap])",13)
FP_P2(32,96,0,64,0,4,1,5,8,9)
FP_P2(288,352,256,320,2,6,3,7,10,11)
FP_BLK(4,36,128,160,192,224)
"addq $512,%[d]\n\taddq $8,%[ap]\n\ttestb $32,%b[ap]\n\tjz 1b\n\taddq $96,%[ap]\n\tdecl %k[gc]\n\tjnz 1b\n\t"
SUBY(8,0,0)SUBY(9,1,1)SUBY(10,2,2)SUBY(11,3,3)SUBY(8,4,4)SUBY(9,5,5)SUBY(10,6,6)SUBY(11,7,7)
STY(8,"0(%[bias])")STY(9,"32(%[bias])")STY(10,"64(%[bias])")STY(11,"96(%[bias])")
STY(0,"0(%[out])")STY(1,"32(%[out])")STY(2,"64(%[out])")STY(3,"96(%[out])")
STY(4,"128(%[out])")STY(5,"160(%[out])")STY(6,"192(%[out])")STY(7,"224(%[out])")
:[ap]"+&r"(ap),[d]"+&r"(d),[gc]"+&r"(gc)
:[out]"r"(out),[bias]"r"(bias)
:CLOB16);
}
#define l(o,r) "vmovaps " #o "(%rdi),%ymm" #r "\n"
#define b(o,r) "vbroadcastss " #o "(%rcx),%ymm" #r "\n"
#define t(o,r) "vmovaps %ymm" #r "," #o "(%rdx)\n"
#define m(a,b,c) "vfmadd231ps %ymm" #a ",%ymm" #b ",%ymm" #c "\n"
#define a(a,b,c) "vaddps %ymm" #a ",%ymm" #b ",%ymm" #c "\n"
#define x(a,b,c) "vmulps %ymm" #a ",%ymm" #b ",%ymm" #c "\n"
#define z(d) "vxorps %xmm" #d ",%xmm" #d ",%xmm" #d "\n"
#define v "{vex3} "
#define d "{disp32} "
#define g(X,Y,V) l(X-192,4)l(X-160,5)a(5,3,6)v a(4,2,7)m(7,6,8)a(5,0,5)a(4,1,4)v d l(X-128,6)l(X-96,7)m(4,5,12)v a(6,2,4)a(7,3,5)m(5,4,9)d b(Y,5)b(Y+32,4)v a(6,1,6)v a(7,0,7)m(7,6,13)v l(X-256,6)m(6,5,10)m(6,4,14)l(X-224,7)m(7,5,11)m(7,4,15)l(X-320,6)l(X-288,7)m(6,4,12)m(6,5,8)m(7,5,9)m(7,4,13)v l(X+64,7)l(X+96,6)v a(7,1,5)v a(7,2,4)a(6,3,7)a(6,0,6)m(6,5,14)l(X+128,5)a(5,1,1)v l(X+160,6)v a(6,0,0)a(6,3,3)d b(Y+4,6)v a(5,2,2)d l(X-32,5)m(7,4,10)m(0,1,15)m(2,3,11)l(X+32,3)v l(X-64,1)b(Y+36,4)b(V+104,0)m(1,6,8)m(4,1,12)m(5,6,9)m(4,5,13)l(X,7)m(7,6,10)b(V+108,1)b(V+76,2)m(7,4,14)m(4,3,15)m(3,6,11)d b(V+72,3)
__asm__(".text\n"
".p2align 7\np128_snbq_:\nadd $320,%rdi\nmov 8(%rsp),%r10\nmov 16(%rsp),%r11\n"z(8)z(12)z(9)z(13)z(10)z(14)z(11)z(15)".byte 0xe9\n.long 1f-.-4\n.fill 36,1,0xcc\n1:\nmovl $8,%eax\n"b(96,0)b(100,1)b(68,2)d b(64,3)"2:\n"g(0,0,0)"4:\n"g(512,8,8)g(1024,16,16)"decl %eax\nje 3f\n"g(1536,24,120)"add $128,%rcx\nadd $2048,%rdi\njmp 2b\n.fill 5,1,0x90\n3:\n"l(1344,4)l(1376,5)v a(5,3,6)a(4,2,7)m(7,6,8)a(5,0,5)a(4,1,4)"prefetcht1 256(%r11)\n" v l(1440,7)v d l(1408,6)m(4,5,12)v a(6,2,4)a(7,3,5)m(5,4,9)a(7,0,7)d b(24,4)b(56,5)"prefetcht1 0(%r11)\n" v a(6,1,6)m(6,7,13)v l(1280,6)m(6,4,10)m(6,5,14)l(1312,6)m(6,4,11)m(6,5,15)v l(1216,6)v l(1248,7)m(6,4,8)m(6,5,12)l(1632,6)m(7,5,13)m(7,4,9)v l(1600,4)a(4,1,7)a(4,2,4)a(6,3,5)v a(6,0,6)m(6,7,14)l(1664,6)"prefetcht1 128(%r11)\n" v a(6,1,1)v l(1696,7)a(7,0,0)v a(7,3,3)d b(28,7)v a(6,2,2)d l(1504,6)m(5,4,10)m(0,1,15)m(2,3,11)b(60,4)l(1472,1)v l(1568,3)b(224,0)m(1,7,8)m(1,4,12)l(1536,2)b(196,5)t(0,8)m(4,6,13)m(6,7,9)m(2,7,10)b(228,1)m(3,4,15)m(3,7,11)d b(192,7)m(2,4,14)l(-14528,4)l(-14496,6)"add $-14336,%rdi\n" v a(4,5,3)v a(6,7,2)a(6,0,6)x(2,3,8)a(4,1,4)"add $128,%rcx\n" v d l(-128,2)l(-96,3)t(128,12)"add $256,%rdx\n" x(4,6,12)"movl $8,%eax\n" a(2,5,4)v t(-224,9)"prefetcht1 384(%r11)\n" a(3,7,6)x(6,4,9)d b(0,4)b(32,6)t(-192,10)v a(2,1,2)a(3,0,3)t(-96,13)x(3,2,13)l(-256,2)v t(-64,14)x(2,4,10)x(2,6,14)v l(-288,3)t(-32,15)l(-224,2)v t(-160,11)x(2,4,11)x(2,6,15)v l(-320,2)m(2,4,8)m(2,6,12)"prefetcht0 0(%r10)\n" m(3,6,13)m(3,4,9)v l(64,4)l(96,6)a(6,7,3)a(4,1,2)v a(4,5,4)a(6,0,6)m(6,2,14)l(128,6)l(160,2)a(6,5,5)a(6,1,1)v a(2,0,0)v a(2,7,7)d b(4,6)d l(-32,2)m(4,3,10)m(7,5,11)m(0,1,15)l(32,3)l(-64,1)"prefetcht0 128(%r10)\n" b(36,4)m(1,6,8)m(4,1,12)l(0,7)m(2,6,9)m(4,2,13)b(104,0)m(3,6,11)m(4,3,15)m(7,6,10)m(7,4,14)b(108,1)b(76,2)d b(72,3)"add $512,%r11\nadd $256,%r10\ndecl %r9d\njne 4b\nret\n"
);
__asm__(".text\n"
".p2align 7\np128_snbq2_:\nadd $320,%rdi\n"z(8)z(12)z(9)z(13)z(10)z(14)z(11)z(15)".byte 0xe9\n.long 1f-.-4\n.fill 46,1,0xcc\n1:\nmovl $8,%eax\n"b(96,0)b(100,1)b(68,2)d b(64,3)"2:\n"g(0,0,0)"4:\n"g(512,8,8)g(1024,16,16)"decl %eax\nje 3f\n"g(1536,24,120)"add $128,%rcx\nadd $2048,%rdi\njmp 2b\n.fill 5,1,0x90\n3:\n"l(1344,4)l(1376,5)v a(5,3,6)a(4,2,7)m(7,6,8)a(5,0,5)a(4,1,4)"" v l(1440,7)v d l(1408,6)m(4,5,12)v a(6,2,4)a(7,3,5)m(5,4,9)a(7,0,7)d b(24,4)b(56,5)"" v a(6,1,6)m(6,7,13)v l(1280,6)m(6,4,10)m(6,5,14)l(1312,6)m(6,4,11)m(6,5,15)v l(1216,6)v l(1248,7)m(6,4,8)m(6,5,12)l(1632,6)m(7,5,13)m(7,4,9)v l(1600,4)a(4,1,7)a(4,2,4)a(6,3,5)v a(6,0,6)m(6,7,14)l(1664,6)"" v a(6,1,1)v l(1696,7)a(7,0,0)v a(7,3,3)d b(28,7)v a(6,2,2)d l(1504,6)m(5,4,10)m(0,1,15)m(2,3,11)b(60,4)l(1472,1)v l(1568,3)b(224,0)m(1,7,8)m(1,4,12)l(1536,2)b(196,5)t(0,8)m(4,6,13)m(6,7,9)m(2,7,10)b(228,1)m(3,4,15)m(3,7,11)d b(192,7)m(2,4,14)l(-14528,4)l(-14496,6)"add $-14336,%rdi\n" v a(4,5,3)v a(6,7,2)a(6,0,6)x(2,3,8)a(4,1,4)"add $128,%rcx\n" v d l(-128,2)l(-96,3)t(128,12)"add $256,%rdx\n" x(4,6,12)"movl $8,%eax\n" a(2,5,4)v t(-224,9)"" a(3,7,6)x(6,4,9)d b(0,4)b(32,6)t(-192,10)v a(2,1,2)a(3,0,3)t(-96,13)x(3,2,13)l(-256,2)v t(-64,14)x(2,4,10)x(2,6,14)v l(-288,3)t(-32,15)l(-224,2)v t(-160,11)x(2,4,11)x(2,6,15)v l(-320,2)m(2,4,8)m(2,6,12)"prefetcht1 0(%rsi)\n" m(3,6,13)m(3,4,9)v l(64,4)l(96,6)a(6,7,3)a(4,1,2)v a(4,5,4)a(6,0,6)m(6,2,14)l(128,6)l(160,2)a(6,5,5)a(6,1,1)v a(2,0,0)v a(2,7,7)d b(4,6)d l(-32,2)m(4,3,10)m(7,5,11)m(0,1,15)l(32,3)l(-64,1)"prefetcht1 128(%rsi)\n" b(36,4)m(1,6,8)m(4,1,12)l(0,7)m(2,6,9)m(4,2,13)b(104,0)m(3,6,11)m(4,3,15)m(7,6,10)m(7,4,14)b(108,1)b(76,2)d b(72,3)"add $256,%rsi\ndecl %r8d\njne 4b\nret\n"
);
#undef l
#undef g
#undef b
#undef t
#undef m
#undef a
#undef x
#undef z
#undef v
#undef d
void p128_snbq_(const float*,const float*,float*,const float*,const float*,size_t,const float*,const float*);
void p128_snbq2_(CF*,CF*,float*,CF*,size_t);
#define p128_snbq2(b,ne,c,nx,l,a,x,i) p128_snbq2_(b,nx,c,a,i)
#define p128_snbq(b,ne,c,qq,nx,l,a,x,i) p128_snbq_(b,ne,c,a,x,i,nx,qq)
#define COMMA_ ,
#define w "%{vex3%} "
#define W4 "%{disp32%} "
/* tcb_dna: tile loops with fixed registers: b rax, a rdx, x rdi, c rsi, ne rcx, next panel r8 (step r11), second output or second fetch rbx,
 * tiles r9, turns r10; accumulators 8..15. The last of the 32 groups is merged with the change to the next tile. */
#define L(B,o,r) "vmovaps " #B "+" #o "(%%rax),%%ymm" #r "\n\t"
#define B(O,o,r) "vbroadcastss " #O "+" #o "(%%rdx),%%ymm" #r "\n\t"
#define BL(O,o,r) BL1(O) B(O,o,r)
#define BL1(O) BL_##O
#define l(o,r) L(1024,o,r)
#define y(o,r) B(24,o,r)
#define n(o,r) R(o,%%rcx,r)
#define f(o) F(t0,o(%%rsi))
#define G_ F(H,(%%r8,%%r11))
#define H_ F(H,(%%r8))
#define BL_0 ""
#define BL_8 W4
#define BL_16 W4
#define BL_24 W4
#define BL_128 W4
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
#define INC_ "prefetcht0 (%%rsi)\n\t" "prefetcht0 64(%%rsi)\n\t" "prefetcht0 128(%%rsi)\n\t" "prefetcht0 192(%%rsi)\n\t"
#define T4Z_(PAD,G,G0,Z) "movl $8,%%r10d\n\tjmp 1f\n\t.p2align 8\n\t.nops 128+" #PAD "\n\t1:\n\t" G0(-512,0) "2:\n\t" G(-512,0,0,8) G(0,8,512,16) G(512,16,1024,24) "decl %%r10d\n\tjz 3f\n\t" G(1024,24,1536,128) "addq $128,%%rdx\n\taddq $2048,%%rax\n\tjmp 2b\n\t.p2align 4,0x90\n\t3:\n\t" Z(1024,24)
#define T4_(PAD,G,G0,Z) T4Z_(PAD,G,G0,Z) "addq $-14336,%%rax\n\taddq $128,%%rdx\n\t" EN_(8)
#define EN_(n) "addq $8,%%rdi\n\taddq $256,%%rsi\n\t" QS_ "leaq (%%r8,%%r11,2),%%r8\n\tmovl $" #n ",%%r10d\n\tdecl %%r9d\n\tjnz 1b\n\t"
#define TF_(NAME,INI,LOOP,QA,QV) ST_ void NAME(CF *b,CF *ne,float *c,QA CF *next,int ldb,CF *a,CF *x,size_t ic) {register CF *pf __asm__("r8")=next?next:b;register size_t st __asm__("r11")=next?(size_t)ldb * 4:0,n __asm__("r9")=ic,gc __asm__("r10");CF *q=QV;b+=160;__asm__ __volatile__(INI LOOP : "+a"(b), "+d"(a), "+D"(x), "+S"(c), "+b"(q), "+r"(pf), "+r"(n), "=&r"(gc) : "c"(ne), "r"(st):CLOB16); }
#define AD(n) "addq $256,%%r" #n "\n\t"
#define QP "prefetcht0 0(%%r12)\n\tprefetcht0 64(%%r12)\n\tprefetcht0 128(%%r12)\n\tprefetcht0 192(%%r12)\n\t"
#define N(o,r) P(o,%%rsi,r)
#define T(o,r) S(o,%%rsi,r)
#define I(o,r) P(o,%%rbx,r)
#define J(o,r) S(o,%%rbx,r)
#define E(o,r) R(68352+o,%%rbx,r)
#define NN_ N(0,8)N(32,9)N(64,10)N(96,11)N(128,12)N(160,13)N(192,14)N(224,15)
#define O(o,r) S(68352+o,%%rsi,r)
#define Su(o,r) S(68352+o,%%rbx,r)
#define Pz(o,r) P(o,%%r12,r)
#define So(o,r) S(o,%%r13,r)
#define G2(X,Y,U,V) L(X,0,5)L(X,32,7)A(5,1,4)A(7,3,6)M(6,4,8)A(5,2,5)A(7,0,4)L(X,64,6)L(X,96,7)M(4,5,12)A(7,3,5)A(6,1,4)M(4,5,9)B(Y,0,4)B(Y,32,5)A(7,0,7)A(6,2,6)M(6,7,13)L(X,-64,6)L(X,-32,7)M(6,5,14)M(6,4,10)M(7,5,15)M(7,4,11)L(X,-128,6)L(X,-96,7)M(6,5,12)M(6,4,8)M(7,4,9)M(7,5,13)L(X,256,5)A(5,2,4)A(5,1,7)L(X,288,6)w A(6,3,5)A(6,0,6)M(6,4,14)M(5,7,10)L(X,352,5)L(X,320,6)w A(5,0,7)A(6,2,0)B(Y,36,4)L(X,128,2)A(6,1,1)A(5,3,6)M(6,1,11)M(0,7,15)L(X,160,5)B(Y,4,6)B(V,96,0)B(V,68,1)L(X,192,7)M(6,2,8)M(2,4,12)M(6,5,9)M(5,4,13)M(7,4,14)M(7,6,10)B(V,100,2)L(X,224,7)M(7,6,11)M(7,4,15)B(V,64,3)
#define H2(X,Y) B(Y,96,0)B(Y,68,1)B(Y,100,2)B(Y,64,3)
#undef H
#define H t1
#define QS_
#define Z2(X,Y) l(0,6)f(320)w l(64,4)w l(320,5)w l(256,7)M(4,0,13)f(256)M(6,3,8)M(5,0,15)N(160,13)M(4,3,9)M(5,3,11)l(32,5)w l(96,4)M(7,0,14)w N(0,8)M(6,0,12)M(7,3,10)l(352,0)M(5,2,12)N(192,14)M(5,1,8)w N(128,12)M(4,1,9)f(384)M(4,2,13)w N(32,9)l(288,4)M(4,1,10)M(0,2,15)y(0,3)w l(-128,7)y(36,6)y(32,5)M(7,3,8)G_ M(0,1,11)y(4,1)f(448)w N(64,10)w l(-96,0)H_ M(5,7,12)w l(-32,7)M(7,3,11)M(0,5,13)M(0,3,9)l(-64,0)M(7,5,15)M(0,3,10)w l(224,7)M(0,5,14)w l(160,0)w l(128,5)M(5,6,12)N(96,11)M(0,6,13)N(224,15)M(5,1,8)w l(192,5)M(5,1,10)Q(8,3)M(7,6,15)M(5,6,14)w n(0,6)M(7,1,11)M(0,1,9)w n(96,5)T(32,9)n(64,7)w n(32,0)T(128,12)T(64,10)Q(12,1)D(3,0,9)w T(96,11)T(224,15)D(3,5,11)w D(1,6,12)w T(160,13)T(0,8)M(4,2,14)w D(1,5,15)w D(3,6,8)w T(192,14)D(3,7,10)D(1,0,13)w D(1,7,14)
TF_(p128_addU0,IN_ INC_,T4_(13,G2,H2,Z2),,0)
/* kamenlevi: finishing tiles. No combining pass is left inside the 512 products: the tile that finishes a quarter of a 256 product adds the partial results that wait for it.
*r12: partial result of the same 512 product, r15: one level up, both in the layout of the product. U:+partial (P6+P1 = U2, P7+U2 = U3; P2+P1 and P4+U3 are finished quarters);
 * 5: kept, + U3, to r13; 3: + U2 + P5; a: nothing, b: + the partial result one level up. Adding partial results in the tiles comes from our 512 kernel of the same day. */
#define TG_(NAME,INI,LOOP,QA,QV) ST_ void NAME(CF *b,CF *ne,float *c,QA CF *next,int ldb,CF *a,CF *x,size_t ic,CF *z,CF *rr,float *o) {register CF *pf __asm__("r8")=next?next:b;register size_t st __asm__("r11")=next?(size_t)ldb * 4:0,n __asm__("r9")=ic,gc __asm__("r10");CF *q=QV;b+=160;register CF *z_ __asm__("r12")=z,*r_ __asm__("r15")=rr;register float *o_ __asm__("r13")=o;__asm__ __volatile__(INI LOOP : "+a"(b), "+d"(a), "+D"(x), "+S"(c), "+b"(q), "+r"(pf), "+r"(n), "=&r"(gc), "+r"(z_), "+r"(r_), "+r"(o_) : "c"(ne), "r"(st):CLOB16); }
#undef QS_
#define QS_ AD(12) QP "nop\n\t"
#define Z5q(X,Y) w l(64,6)l(0,7)f(384)M(6,0,13)M(7,0,12)l(320,4)w l(-64,5)M(7,3,8)w N(160,13)l(256,7)Pz(0,8)f(256)M(4,3,11)M(7,3,10)M(6,3,9)l(32,3)N(128,12)M(3,2,12)N(32,9)w l(96,6)M(6,2,13)M(4,0,15)y(0,4)M(6,1,9)M(7,0,14)l(288,6)M(6,2,14)M(3,1,8)Pz(128,12)Pz(160,13)M(6,1,10)N(0,8)l(352,6)f(448)M(6,1,11)N(64,10)H_ l(-96,3)w N(192,14)Pz(32,9)Pz(64,10)W4 y(32,7)W4 y(36,0)M(3,4,9)w l(-128,1)f(320)M(6,2,15)Pz(192,14)Pz(224,15)y(4,6)M(7,3,13)M(1,7,12)M(7,5,14)M(1,4,8)M(4,5,10)l(128,5)Pz(96,11)w N(96,11)l(-32,3)G_ M(5,0,12)l(160,1)w N(224,15)M(3,4,11)M(1,6,9)Q(12,2)T(32,9)w n(0,4)M(1,0,13)w l(192,1)M(5,6,8)w T(160,13)M(1,6,10)M(3,7,15)Q(8,5)l(224,7)T(0,8)n(64,3)T(64,10)M(7,6,11)M(1,0,14)w n(32,6)w n(96,1)D(5,6,9)w T(128,12)T(96,11)w T(192,14)D(5,4,8)w D(5,1,11)M(7,0,15)D(2,3,14)w D(5,3,10)w D(2,6,13)D(2,4,12)w T(224,15)D(2,1,15)"addq $-14336,%%rax\naddq $128,%%rdx\naddq $8,%%rdi\naddq $256,%%rsi\naddq $256,%%r12\nprefetcht0 0(%%r12)\nprefetcht0 64(%%r12)\nprefetcht0 128(%%r12)\nprefetcht0 192(%%r12)\nnop\nleaq (%%r8,%%r11,2),%%r8\nmovl $8,%%r10d\ndecl %%r9d\njnz 1b\n"
TG_(p128_addU,IN_ INC_,T4Z_(13,G2,H2,Z5q),,0)
#undef QS_
#define QS_ AD(12)AD(13) QP
#define Z8(X,Y) w l(256,5)l(64,6)f(320)w l(0,7)M(7,3,8)M(6,3,9)l(320,4)M(6,0,13)f(256)l(32,6)M(7,0,12)l(96,7)w N(128,12)M(5,3,10)M(4,3,11)M(7,1,9)M(4,0,15)M(6,2,12)M(7,2,13)w l(352,3)N(0,8)l(288,4)N(32,9)w N(160,13)y(32,7)M(4,1,10)M(4,2,14)f(384)W4 y(0,4)f(448)N(64,10)w N(192,14)M(5,0,14)y(36,5)M(3,1,11)l(-96,0)M(3,2,15)M(6,1,8)y(4,3)G_ H_ l(-128,6)w l(-64,2)M(0,4,9)M(0,7,13)l(160,1)l(-32,0)M(6,7,12)M(6,4,8)M(2,7,14)M(2,4,10)w N(96,11)l(128,2)M(1,3,9)M(2,3,8)w N(224,15)Q(8,6)M(1,5,13)M(0,7,15)M(2,5,12)w l(224,7)l(192,1)M(1,5,14)M(1,3,10)w T(0,8)M(7,5,15)w n(32,1)M(0,4,11)W4 Q(12,5)Pz(0,8)Pb(0,8)n(0,4)So(0,8)T(128,12)Pz(128,12)T(32,9)Pz(32,9)Pb(128,12)Pb(32,9)M(7,3,11)T(160,13)Pz(160,13)w D(6,4,8)So(32,9)Pb(160,13)n(96,3)n(64,0)So(128,12)So(160,13)w T(64,10)Pz(64,10)T(224,15)T(192,14)Pb(64,10)Pb(192,14)w D(5,1,13)w T(96,11)Pz(96,11)D(6,1,9)So(64,10)Pb(96,11)D(5,4,12)Pz(192,14)So(96,11)So(192,14)w D(5,0,14)Pb(224,15)Pz(224,15)D(6,3,11)So(224,15)D(6,0,10)D(5,3,15)
#undef Pa
#undef Ra
#undef Pb
#define Pb(o,r)
TG_(p128_add5a,IN_ INC_,T4_(13,G2,H2,Z8),,0)
#undef QS_
#define QS_ AD(12)AD(13) QP
#define Z7(X,Y) Ra(0,4)Pz(0,4)l(64,5)M(5,0,13)l(0,6)f(384)M(6,0,12)Pb(0,4)l(256,7)M(5,3,9)N(160,13)Ra(128,5)M(7,3,10)M(6,3,8)l(320,6)A(4,8,8)M(7,0,14)Ra(32,7)Pz(128,5)M(6,3,11)M(6,0,15)Ra(160,0)Pb(160,0)Pz(160,0)N(96,11)N(128,12)N(0,8)l(96,3)l(288,6)Pz(32,7)M(3,2,13)Pb(128,5)l(32,4)M(3,1,9)Ra(64,3)w A(5,12,12)M(4,2,12)Ra(192,5)w A(0,13,13)Pb(192,5)l(352,0)Pb(32,7)Pb(64,3)Pz(192,5)M(6,2,14)f(448)M(0,2,15)M(4,1,8)N(64,10)Pz(64,3)w A(7,9,9)M(0,1,11)y(32,4)N(224,15)Ra(224,7)w N(192,14)Pz(224,7)w l(-128,0)Ra(96,2)Pb(224,7)A(14,5,14)M(6,1,10)y(0,1)w l(-96,5)f(256)M(5,1,9)M(5,4,13)Pz(96,2)y(36,5)y(4,6)N(32,9)Pb(96,2)H_ M(1,0,8)A(2,11,11)f(320)w A(3,10,10)l(-64,2)M(0,4,12)M(2,4,14)w l(160,3)A(15,7,15)l(192,0)M(3,5,13)M(2,1,10)G_ l(-32,7)l(128,2)M(2,6,8)M(7,1,11)Q(8,1)T(0,8)M(3,6,9)T(160,13)M(2,5,12)w n(0,2)l(224,3)M(7,4,15)w T(128,12)Q(12,7)n(32,4)M(0,5,14)w D(1,2,8)M(0,6,10)T(32,9)M(3,6,11)n(64,6)D(1,4,9)w T(192,14)M(3,5,15)D(7,4,13)w T(64,10)w n(96,3)T(96,11)D(7,6,14)D(7,2,12)D(1,3,11)w D(1,6,10)w T(224,15)D(7,3,15)
#undef Pa
#undef Ra
#undef Pb
#define Pa(o,r) P(o,%%r13,r)
#define Ra(o,r) R(o,%%r13,r)
#define Pb(o,r)
TG_(p128_add3a,IN_ INC_,T4_(13,G2,H2,Z7),,0)
#undef QS_
#define QS_ AD(12)AD(15) QP
#undef Pa
#undef Ra
#undef Pb
#define Pa(o,r) P(o,%%r15,r)
#define Ra(o,r) R(o,%%r15,r)
#define Pb(o,r)
TG_(p128_add2b,IN_ INC_,T4_(13,G2,H2,Z7),,0)
#undef QS_
#define QS_ AD(12)AD(15)AD(13) QP "nop\n\t"
#undef Pa
#undef Ra
#undef Pb
#define Pb(o,r) P(o,%%r15,r)
TG_(p128_add5b,IN_ INC_,T4_(13,G2,H2,Z8),,0)
#undef QS_
#define QS_ AD(12)AD(15)AD(13) QP "nop\n\t"
#undef Pa
#undef Ra
#undef Pb
#define Pa(o,r) P(o,%%r15,r)
#define Ra(o,r) R(o,%%r15,r)
#define Pb(o,r) P(o,%%r13,r)
TG_(p128_add3b,IN_ INC_,T4_(13,G2,H2,Z7),,0)
#undef H
#undef QS_
#define G3(X,Y,U,V) w L(X,0,6)w L(X,32,4)A(6,1,5)w A(4,3,7)A(4,0,4)A(6,2,6)M(7,5,8)w L(X,64,7)L(X,96,5)M(6,4,12)A(5,3,4)w A(7,1,6)M(6,4,9)A(5,0,5)BL(Y,0,4)B(Y,32,6)w A(7,2,7)M(7,5,13)L(X,-64,5)L(X,-32,7)M(5,4,10)M(5,6,14)M(7,6,15)M(7,4,11)L(X,-128,7)M(7,6,12)M(7,4,8)L(X,-96,5)M(5,4,9)M(5,6,13)w L(X,256,7)w A(7,1,5)A(7,2,4)w L(X,288,6)A(6,0,7)w A(6,3,6)M(6,5,10)w L(X,320,5)L(X,352,6)w A(6,3,3)A(6,0,6)M(7,4,14)B(V,96,0)w L(X,128,4)A(5,2,7)A(5,1,2)M(7,6,15)M(2,3,11)L(X,160,3)B(Y,4,5)B(V,68,1)L(X,192,6)B(Y,36,7)M(5,4,8)M(7,4,12)M(5,3,9)M(7,3,13)M(6,5,10)B(V,100,2)L(X,224,3)M(7,6,14)M(3,7,15)M(3,5,11)B(V,64,3)
#define H3(X,Y) B(Y,96,0)B(Y,68,1)B(Y,100,2)B(Y,64,3)
#undef H
#define H t1
#define QS_ "addq $256,%%rbx\n\t"
#define Z3(X,Y) l(64,4)l(32,6)l(0,7)M(4,0,13)M(7,3,8)l(96,5)M(4,3,9)N(0,8)l(320,4)M(7,0,12)M(6,2,12)N(128,12)l(256,7)M(6,1,8)M(4,0,15)M(7,0,14)M(5,1,9)y(0,6)l(288,0)M(5,2,13)l(352,5)N(32,9)M(7,3,10)M(4,3,11)M(5,2,15)l(-128,4)M(0,1,10)M(0,2,14)M(5,1,11)M(4,6,8)w l(-64,7)y(4,5)y(36,2)N(64,10)w l(-96,0)y(32,3)N(192,14)l(224,1)G_ M(3,4,12)M(3,7,14)M(3,0,13)l(128,4)N(96,11)N(160,13)M(7,6,10)l(-32,7)N(224,15)M(4,5,8)M(7,3,15)M(4,2,12)E(0,3)M(7,6,11)E(128,4)w l(192,7)M(0,6,9)l(160,0)E(32,6)M(0,5,9)M(1,2,15)M(1,5,11)M(0,2,13)M(7,5,10)A(6,9,5)M(7,2,14)w E(160,2)A(4,12,7)A(2,13,0)O(32,5)A(3,8,1)O(0,1)I(32,9)E(96,5)w I(0,8)E(192,1)O(128,7)w O(160,0)w A(3,8,7)E(64,3)H_ I(128,12)A(1,14,0)J(32,9)A(9,6,6)Su(32,6)A(4,12,4)I(192,14)Su(0,7)J(128,12)w E(224,6)I(160,13)w Su(128,4)O(192,0)A(6,15,4)w A(5,11,7)I(96,11)A(3,10,0)I(224,15)A(2,13,2)A(1,14,1)O(64,0)n(0,0)I(64,10)Su(160,2)Q(8,2)Su(192,1)A(3,10,3)n(32,1)w O(224,4)J(192,14)D(2,1,9)J(160,13)Su(64,3)W4 Q(12,3)n(64,4)D(3,0,12)J(0,8)A(5,11,5)w D(2,0,8)D(3,4,14)A(6,15,6)n(96,0)J(224,15)D(3,1,13)J(96,11)D(2,0,11)J(64,10)Su(224,6)O(96,7)D(3,0,15)Su(96,5)D(2,4,10)
TF_(p128_u3U0,IN_,T4_(20,G3,H3,Z3),float*d COMMA_,d)
#undef QS_
#define QS_ "addq $256,%%rbx\n\t"AD(12) QP "nop\n\t"
#define Z6(X,Y) l(96,7)l(64,6)M(7,2,13)l(32,5)w l(0,4)M(6,3,9)M(5,1,8)M(4,3,8)M(4,0,12)l(352,4)M(5,2,12)M(6,0,13)M(7,1,9)l(256,7)l(320,6)M(6,0,15)M(4,2,15)w l(288,5)M(4,1,11)M(7,0,14)M(5,1,10)y(32,1)W4 y(0,0)M(6,3,11)M(7,3,10)y(36,7)M(5,2,14)w l(-128,3)G_ y(4,5)l(-96,4)H_ l(-64,6)M(3,0,8)M(4,1,13)l(128,2)M(4,0,9)M(6,1,14)l(-32,4)M(3,1,12)w l(160,3)M(3,5,9)M(3,7,13)M(6,0,10)M(4,0,11)E(32,3)M(2,5,8)l(192,0)M(2,7,12)w l(224,6)M(4,1,15)A(3,9,1)M(0,7,14)E(160,2)M(6,5,11)M(6,7,15)O(32,1)E(0,7)M(0,5,10)w E(128,0)A(0,12,6)A(2,13,1)O(160,1)A(7,8,1)I(0,8)w I(128,12)I(160,13)O(128,6)O(0,1)J(160,13)w I(32,9)A(8,7,1)J(128,12)A(0,12,0)A(2,13,2)A(9,3,7)Pz(0,1)J(32,9)Pz(128,0)E(96,4)Pz(32,7)Su(0,1)E(192,1)A(1,14,3)Su(128,0)Pz(160,2)w Su(32,7)E(64,0)w Su(160,2)I(192,14)E(224,7)A(10,0,2)A(4,11,5)w A(7,15,6)I(96,11)w O(224,6)O(192,3)I(64,10)w I(224,15)A(0,10,3)w O(96,5)A(7,15,6)O(64,2)Q(8,7)Q(12,2)A(1,14,1)Pz(224,6)Pz(64,3)Pz(96,4)w J(0,8)w A(4,11,4)Pz(192,1)n(96,5)n(32,0)w Su(96,4)n(0,4)D(2,4,12)N(384,12)Su(192,1)J(96,11)J(192,14)w Su(64,3)w J(64,10)w D(7,0,9)N(288,9)n(64,1)w D(2,0,13)N(416,13)D(7,5,11)N(352,11)D(7,1,10)N(320,10)w D(7,4,8)N(256,8)D(2,1,14)N(448,14)Su(224,6)J(224,15)D(2,5,15)N(480,15)
TG_(p128_u3U,IN_ NN_,T4_(20,G3,H3,Z6),float*d COMMA_,d)
#undef QS_
#define QS_ "addq $256,%%rbx\n\t"AD(12)AD(13) QP
#define ZA(X,Y) l(64,6)w l(0,4)l(32,7)M(6,0,13)M(4,3,8)M(7,1,8)l(96,5)M(4,0,12)M(7,2,12)M(6,3,9)l(288,4)M(5,1,9)M(5,2,13)l(320,5)M(5,3,11)l(256,7)w l(352,6)M(5,0,15)M(6,1,11)y(0,5)M(4,1,10)y(36,1)M(7,0,14)M(6,2,15)y(32,6)M(7,3,10)M(4,2,14)H_ l(160,2)y(4,4)G_ l(-96,7)l(-128,3)M(7,6,13)w E(32,0)M(3,5,8)M(7,5,9)M(3,6,12)l(128,7)l(-64,3)M(3,6,14)M(3,5,10)l(-32,3)M(3,5,11)l(224,5)M(3,6,15)w l(192,3)E(0,6)M(3,4,10)M(7,4,8)M(5,1,15)M(2,1,13)M(3,1,14)M(7,1,12)M(4,2,9)E(128,7)A(12,7,2)A(9,0,3)w E(160,1)M(5,4,11)A(13,1,5)A(6,8,4)I(0,8)O(160,5)J(0,8)Q(8,5)A(6,8,6)w O(0,4)E(192,4)w Su(0,6)I(32,9)I(160,13)w I(128,12)w J(32,9)J(160,13)A(1,13,1)A(7,12,7)Su(160,1)Pb(0,6)Su(128,7)A(9,0,0)Pz(160,1)Pb(128,7)Pz(128,7)Su(32,0)So(128,7)Pb(32,0)Pz(32,0)w O(128,2)So(32,0)Pb(160,1)J(128,12)E(64,0)A(10,0,2)E(224,7)Pz(0,6)O(32,3)So(160,1)E(96,3)A(3,11,1)w I(64,10)O(96,1)O(64,2)A(14,4,2)A(7,15,1)I(224,15)w J(224,15)A(0,10,0)I(192,14)w J(192,14)A(4,14,4)I(96,11)O(192,2)Su(64,0)w n(64,2)A(3,11,3)A(7,15,7)So(0,6)w J(96,11)Pz(64,0)Su(192,4)Su(224,7)w Su(96,3)n(32,6)Pz(192,4)Pb(192,4)Pb(64,0)So(192,4)Q(12,4)Pz(224,7)So(64,0)n(96,0)D(4,6,13)N(416,13)w O(224,1)Pb(224,7)Pb(96,3)J(64,10)n(0,1)w D(5,6,9)N(288,9)So(224,7)D(5,0,11)N(352,11)D(5,2,10)N(320,10)Pz(96,3)D(4,0,15)N(480,15)So(96,3)D(4,1,12)N(384,12)w D(4,2,14)N(448,14)w D(5,1,8)N(256,8)
#undef Pa
#undef Ra
#undef Pb
#define Pb(o,r)
TG_(p128_u35a,IN_ NN_,T4_(20,G3,H3,ZA),float*d COMMA_,d)
#undef QS_
#define QS_ "addq $256,%%rbx\n\t"AD(12)AD(13) QP
#define Z9(X,Y) l(0,7)l(32,6)l(96,4)l(64,5)M(7,0,12)M(7,3,8)M(4,1,9)M(6,2,12)w l(320,7)M(5,0,13)w N(0,8)M(5,3,9)M(7,0,15)M(4,2,13)w l(256,4)M(4,0,14)N(128,12)l(288,5)y(0,0)w N(160,13)M(5,1,10)N(32,9)M(6,1,8)l(352,6)M(6,1,11)y(32,1)M(4,3,10)M(5,2,14)M(6,2,15)y(36,4)M(7,3,11)H_ N(64,10)G_ l(-64,3)l(-128,5)w N(192,14)l(-96,6)N(96,11)M(5,0,8)M(3,0,10)M(3,1,14)N(224,15)l(128,3)M(6,1,13)l(-32,7)y(4,2)M(7,1,15)M(5,1,12)l(160,5)M(6,0,9)E(32,6)l(192,1)M(5,2,9)M(3,4,12)M(7,0,11)l(224,7)M(2,3,8)M(1,2,10)M(5,4,13)E(128,5)w E(0,0)M(7,2,11)A(0,8,2)M(1,4,14)A(12,5,3)w O(0,2)I(0,8)A(9,6,2)O(128,3)E(160,1)O(32,2)w I(128,12)w A(1,13,3)I(160,13)O(160,3)J(0,8)I(32,9)w J(128,12)M(7,4,15)w A(0,8,7)A(1,13,1)A(6,9,6)J(32,9)Pb(0,7)Pb(32,6)Pb(160,1)Pz(0,7)J(160,13)Pa(0,7)Pb(128,5)Su(0,7)Pz(128,5)A(12,5,5)Pa(128,5)Pz(160,1)Pz(32,6)Pa(160,1)Su(128,5)w Su(160,1)Pa(32,6)E(224,3)E(96,2)E(64,5)w E(192,4)w A(5,10,7)w O(64,7)Su(32,6)A(2,11,1)A(4,14,0)O(96,1)A(15,3,1)I(192,14)I(64,10)Q(8,7)A(5,10,5)O(224,1)Pa(64,5)w I(96,11)J(64,10)A(14,4,4)Pz(192,4)I(224,15)w J(96,11)Pb(64,5)Pz(96,2)A(3,15,3)Pa(224,3)Pb(224,3)A(11,2,2)Pa(192,4)Pz(64,5)Pb(192,4)w J(224,15)O(192,0)n(96,0)w Su(192,4)J(192,14)Pa(96,2)Pb(96,2)Pz(224,3)Su(96,2)n(64,1)Q(12,6)Su(224,3)w D(6,1,14)Su(64,5)D(6,0,15)w D(7,1,10)n(32,3)w n(0,2)D(6,3,13)D(7,0,11)D(7,2,8)D(7,3,9)D(6,2,12)
#undef Pa
#undef Ra
#undef Pb
#define Pa(o,r) P(o,%%r13,r)
#define Ra(o,r) R(o,%%r13,r)
#define Pb(o,r)
TG_(p128_u33a,IN_,T4_(20,G3,H3,Z9),float*d COMMA_,d)
#undef QS_
#define QS_ "addq $256,%%rbx\n\t"AD(12)AD(15) QP
#undef Pa
#undef Ra
#undef Pb
#define Pa(o,r) P(o,%%r15,r)
#define Ra(o,r) R(o,%%r15,r)
#define Pb(o,r)
TG_(p128_u32b,IN_,T4_(20,G3,H3,Z9),float*d COMMA_,d)
#undef QS_
#define QS_ "addq $256,%%rbx\n\t"AD(12)AD(15)AD(13) QP "nop\n\t"
#undef Pa
#undef Ra
#undef Pb
#define Pb(o,r) P(o,%%r15,r)
TG_(p128_u35b,IN_ NN_,T4_(20,G3,H3,ZA),float*d COMMA_,d)
#undef QS_
#define QS_ "addq $256,%%rbx\n\t"AD(12)AD(15)AD(13) QP "nop\n\t"
#undef Pa
#undef Ra
#undef Pb
#define Pa(o,r) P(o,%%r15,r)
#define Ra(o,r) R(o,%%r15,r)
#define Pb(o,r) P(o,%%r13,r)
TG_(p128_u33b,IN_,T4_(20,G3,H3,Z9),float*d COMMA_,d)
#undef H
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
#define H 128
#undef w
SI inline void sa_finish(float*dst,V a,V b){
V t=VA(a,b);
__m128 l=_mm_add_ps(_mm256_castps256_ps128(t),_mm256_extractf128_ps(t,1));
_mm_storel_pi((__m64*)dst,_mm_add_ps(_mm_shuffle_ps(l,l,0x88),_mm_shuffle_ps(l,l,0xdd)));
}
SI inline void sa_twins(float*dst,float*other,V p,V q){
__m128 a=_mm_add_ps(_mm256_castps256_ps128(p),_mm256_extractf128_ps(p,1));
__m128 b=_mm_add_ps(_mm256_castps256_ps128(q),_mm256_extractf128_ps(q,1));
__m128 sums=_mm_add_ps(_mm_shuffle_ps(a,b,0x88),_mm_shuffle_ps(a,b,0xdd));
_mm_storel_pi((__m64*)dst,sums);
_mm_storeh_pi((__m64*)other,sums);
}
SI inline V sa_dot(V a,V b,V c){
return FM(_mm256_shuffle_ps(a,b,0x88),_mm256_shuffle_ps(a,b,0xdd),c);
}
#define SHUF_M(r0,r1,t0,t1,op,d) "vshufps $0x88,%%ymm" #r1 ",%%ymm" #r0 ",%%ymm" #t0 "\n\tvshufps $0xdd,%%ymm" #r1 ",%%ymm" #r0 ",%%ymm" #t1 "\n\tvandps (%[msk]),%%ymm" #t0 ",%%ymm" #t0 "\n\tvandps (%[msk]),%%ymm" #t1 ",%%ymm" #t1 "\n\t" op " %%ymm" #t1 ",%%ymm" #t0 ",%%ymm" #d "\n\t"
#define SAS_B(O,SM) LDY(#O "+64(%[c])",4) LDY(#O "+96(%[c])",5) LDY(#O "+64(%[b])",6) LDY(#O "+96(%[b])",7) SM(4,5,14,15,"vfmadd231ps",3) ADDY(4,6,8) ADDY(5,7,9) LDY(#O "+64(%[a])",10) LDY(#O "+96(%[a])",11) SUBY(6,10,6) SUBY(7,11,7) STY(6,#O "+64(%[b])") STY(7,#O "+96(%[b])") STY(8,#O "+64(%[a])") STY(9,#O "+96(%[a])") SHO(6,7,14,15,"vfmadd231ps",0) SUBY(10,8,10) SUBY(11,9,11) STY(10,#O "+64(%[as])") STY(11,#O "+96(%[as])") SHO(8,9,14,15,"vfmadd231ps",1) SM(10,11,14,15,"vfmadd231ps",2) LDY(#O "+0(%[b])",4) LDY(#O "+0(%[a])",5) LDY(#O "+32(%[b])",7) LDY(#O "+32(%[a])",8) "vaddps " #O "+0(%[c]),%%ymm4,%%ymm6\n\tvaddps " #O "+32(%[c]),%%ymm7,%%ymm9\n\t" SUBY(4,5,4) SUBY(7,8,7) STY(4,#O "+0(%[b])") STY(7,#O "+32(%[b])") STY(6,#O "+0(%[a])") STY(9,#O "+32(%[a])") SUBY(5,6,6) SUBY(8,9,9) STY(6,#O "+0(%[as])") STY(9,#O "+32(%[as])")
NH void sa_s312(float*RS a,float*RS b,CF*RS c){
float*as=A_str2,*x7=POOL.x7,*x3=POOL.x3,*xp=xi,*x4=POOL.x4;
size_t rc=64,kc=0;
__asm__ __volatile__(
".p2align 5\n\t1:\n\t" ZXY(0)ZXY(1)ZXY(2)ZXY(3)
"movl $3,%k[kc]\n\t.p2align 6\n\t.nops 32\n\t2:\n\t"
SAS_B(0,SHO)SAS_B(128,SHO)
"addq $256,%[a]\n\taddq $256,%[b]\n\taddq $256,%[c]\n\taddq $256,%[as]\n\tdecl %k[kc]\n\tjnz 2b\n\t"
SAS_B(0,SHO)SAS_B(128,SHUF_M)
"addq $256,%[a]\n\taddq $256,%[b]\n\taddq $256,%[c]\n\taddq $256,%[as]\n\t"
HRED(0,1,4,5,6,7,x7,x3)HRED(2,3,4,5,6,7,xp,x4)
"addq $8,%[x7]\n\taddq $8,%[x3]\n\taddq $8,%[xp]\n\taddq $8,%[x4]\n\tdecl %k[rc]\n\tjnz 1b\n\t"
:[a]"+&r"(a),[b]"+&r"(b),[c]"+&r"(c),[as]"+&r"(as),[x7]"+&r"(x7),[x3]"+&r"(x3),[xp]"+&r"(xp),[x4]"+&r"(x4),[rc]"+&r"(rc),[kc]"+&r"(kc)
:[msk]"r"(ML_):CLOB16);
}
#define SAT_B(O,P,Q,M,SM) LDY(#O "+64(%[a])",8) LDY(#O "+96(%[a])",9) "vsubps " #O "+64(%[as]),%%ymm8,%%ymm10\n\tvsubps " #O "+96(%[as]),%%ymm9,%%ymm11\n\t" STY(10,#O "+64(%[as])") STY(11,#O "+96(%[as])") SM(8,9,12,13,M,P) SM(10,11,14,15,M,Q) LDY(#O "+0(%[a])",8) LDY(#O "+32(%[a])",9) "vsubps " #O "+0(%[as]),%%ymm8,%%ymm8\n\tvsubps " #O "+32(%[as]),%%ymm9,%%ymm9\n\t" STY(8,#O "+0(%[as])") STY(9,#O "+32(%[as])")
NH void sa_tail(CF*RS a12){
float*as=A_str2,*x2=POOL.x2,*xp=xi;
size_t rc=64;
__asm__ __volatile__(
".p2align 6\n\t.nops 32\n\t1:\n\t"
SAT_B(0,0,4,"vmulps",SHO)SAT_B(128,1,5,"vmulps",SHO)SAT_B(256,2,6,"vmulps",SHO)SAT_B(384,3,7,"vmulps",SHO)
SAT_B(512,0,4,"vfmadd231ps",SHO)SAT_B(640,1,5,"vfmadd231ps",SHO)SAT_B(768,2,6,"vfmadd231ps",SHO)SAT_B(896,3,7,"vfmadd231ps",SHUF_M)
ADDY(1,0,0)ADDY(3,2,2)ADDY(2,0,0)ADDY(5,4,4)ADDY(7,6,6)ADDY(6,4,4)
HRED(0,4,8,9,10,11,x2,xp)
"addq $1024,%[a]\n\taddq $1024,%[as]\n\taddq $8,%[x2]\n\taddq $8,%[xp]\n\tdecl %k[rc]\n\tjnz 1b\n\t"
:[a]"+&r"(a12),[as]"+&r"(as),[x2]"+&r"(x2),[xp]"+&r"(xp),[rc]"+&r"(rc)
:[msk]"r"(ML_):CLOB16);
}
#define D7L(O,I) LDY(#O "(%[x],%[" #I "])",10) LDY("32+" #O "(%[x],%[" #I "])",11)
#define D7D(O,I,L) "vsubps " #O "(%[" #L "],%[" #I "]),%%ymm10,%%ymm10\n\tvsubps 32+" #O "(%[" #L "],%[" #I "]),%%ymm11,%%ymm11\n\t" STY(10,#O "(%[" #L "],%[" #I "])") STY(11,"32+" #O "(%[" #L "],%[" #I "])")
#define D7P(O,D) D7L(O,i) BC(#D "(%[a])",12) BC("32+" #D "(%[a])",13) D7D(O,i,y) D7D(O,i,p) FMA(10,12,6) FMA(11,12,7) FMA(10,13,8) FMA(11,13,9)
#define D7Q(O,H,F,E,R,S) D7L(O,j) FNMA(11,10,H) D7D(O,j,y) FNMA(11,10,F) D7D(O,j,p) FNMA(11,10,E) FMA(10,12,R) FMA(10,13,S) FMA(11,14,R) FMA(11,15,S)
#define D7G(O,D) D7P(O,D) BC("64+" #D "(%[a])",12) BC("96+" #D "(%[a])",13) BC("68+" #D "(%[a])",14) BC("100+" #D "(%[a])",15) D7Q(128+O,0,2,4,6,8) D7Q(192+O,1,3,5,7,9) D7P(256+O,4+D)
#define D7S(D) D7G(-256,D) "addq $512,%[j]\n\taddq $512,%[i]\n\t"
SI ATT((noinline,hot,aligned(256),optimize("O2")))void packed_t23(
float*x,float*y,float*p,float*bias,float*ebuf,CF*left,float*out){
for(long half=0;half<2;++half){
long i=256,j=192*half+256;
CF*a=left;
__asm__ volatile(
ZYY(0)ZYY(1)ZYY(2)ZYY(3)ZYY(4)ZYY(5)ZYY(6)ZYY(7)ZYY(8)ZYY(9)
".p2align 6\n\t.nops 32\n\t1:\n\t"
D7S(0)D7S(8)D7S(16)D7S(24)
"addq $128,%[a]\n\tcmpq $14592,%[i]\n\tjnz 1b\n\t"
D7S(0)D7S(8)D7S(16)
D7P(-256,24)BC("64+24(%[a])",12)BC("96+24(%[a])",13)BC("68+24(%[a])",14)BC("100+24(%[a])",15)
D7L(-128,j)D7D(-128,j,y)D7D(-128,j,p)FNMA(11,10,4)FMA(10,12,6)FMA(10,13,8)FMA(11,14,6)FMA(11,15,8)
D7L(-64,j)D7D(-64,j,y)D7D(-64,j,p)FNMA(11,10,5)FMA(10,12,7)FMA(10,13,9)FMA(11,14,7)FMA(11,15,9)
D7P(0,28)
SUBY(4,6,6)SUBY(5,7,7)SUBY(4,8,8)SUBY(5,9,9)
STY(0,"16384(%[x])")STY(1,"16416(%[x])")STY(2,"(%[f])")STY(3,"32(%[f])")
STY(4,"(%[e])")STY(5,"32(%[e])")STY(6,"(%[c])")STY(7,"32(%[c])")
STY(8,"128(%[c])")STY(9,"160(%[c])")
:[i]"+&r"(i),[j]"+&r"(j),[a]"+&r"(a)
:[x]"r"(x+16*half),[y]"r"(y+16*half),[p]"r"(p+16*half),[f]"r"(bias+16*half),[e]"r"(ebuf+16*half),[c]"r"(out+16*half)
:CLOB16);
}
}
#define LDC 1024
AI void two_rows(float*c,CF*z,CF*r,float*o,const char l,const char f){
for(int k=0;k<64;k+=8){V v=VL(c+k);if(l=='5')VS(c+k,v);
v=VA(v,VL(z+k));if(l=='3')v=VA(v,VL(o+k));if(f=='b')v=VA(v,VL(r+k));VS((l=='5'?o:c)+k,v);}
}
#define X0(a)
#define X1(a) ,Z+(a),R+(a),O+(a)
/* SohaibAli9 (MIT) Wave 106 on CR-472. Follow #47519 (1337isnot1337, MIT)
 * for all-input lane peaks. Retain kamenlevi's correction check after the products. */
#define ABS_(v) _mm256_and_si256(_mm256_castps_si256(v),_mm256_set1_epi32(0x7fffffff))
#define MAX_ _mm256_max_epu32
SI __m256i KX[2],peak[2];SI float g_m;
#define PEAK4 do{top=MAX_(top,MAX_(ABS_(a_),ABS_(b_)));alt=MAX_(alt,MAX_(ABS_(c_),ABS_(d_)));}while(0)
AI void KM(int w,CF*x,int n){__m256i m=KX[w];for(int k=0;k<n;k+=8)m=MAX_(m,ABS_(VL(x+k)));KX[w]=m;}
SI UN g_top(__m256i v){UN t[8],m=0;_mm256_storeu_si256((__m256i*)t,v);for(int i=0;i<8;++i)m=t[i]>m?t[i]:m;return m;}
AI float g_f(UN u){float f;memcpy(&f,&u,4);return f;}
SI UN lane(__m256i v){
UN t[8],h=0,l=~0u;_mm256_storeu_si256((__m256i*)t,v);
for(int i=0;i<8;i++){h=t[i]>h?t[i]:h;l=t[i]<l?t[i]:l;}
return h-l<=(3u<<22)?h:0;
}
SI float XQ[4][3][H+8]BUF;
/* Check every row correction already formed by pack_a. In each lane,
 * require a non-negligible maximum. A uniformly high floor also calls
 * for recovery. The squared scale comes from the complete A peak. */
SI ATT((noinline,noclone,section(".text.check"))) int corr_ok(float scale){
__m256i hi=_mm256_setzero_si256(),lo=_mm256_set1_epi32(-1);
for(int z=0;z<4;z++)for(int b=0;b<3;b++)
for(int r=0;r<H;r+=8){
__m256i t=ABS_(VL(XQ[z][b]+r));
hi=MAX_(hi,t);lo=_mm256_min_epu32(lo,t);
}
V v=_mm256_set1_ps(scale);
return _mm256_movemask_ps(_mm256_cmp_ps(_mm256_castsi256_ps(hi),v*0.125f,_CMP_GE_OQ))==255
&& _mm256_movemask_ps(_mm256_cmp_ps(_mm256_castsi256_ps(lo),v*0.5f,_CMP_LT_OQ))!=0;
}
SI NI int g_before(void){
UN a=lane(peak[0]),b=lane(peak[1]);
if(a<(72u<<23)||b<(72u<<23)||a>=(182u<<23)||b>=(182u<<23))return 0;
float x=g_f(a),y=g_f(b);g_m=x*y;
return x<=2*y&&y<=2*x&&corr_ok(x*x);
}
SI NI int g_after(void){
UN a=g_top(KX[0]),b=g_top(KX[1]);
return a<(250u<<23)&&b<(250u<<23)&&g_f(a)+g_f(b)<=1400*g_m;
}
#define VP(O,d,a,n) for(int i=0;i<n;i+=8) VS((d)+i,O(VL((d)+i),VL((a)+i)));
#define V2(O,c,n) {VP(O,c,n,32)VP(O,c+32,n,32)}
#define FN2 SI ATT((noinline,noclone,hot,aligned(64),optimize("O3")))
AI void out_(CF*RS q,CF*RS r,float*RS C,const int two){
if(__builtin_expect(!((uintptr_t)C&32),1)){
for(int i=0;i<128;i+=2){const int rb=i*32;
_Pragma("GCC unroll 1")for(int g=0;g<2;++g){float*c=C+(size_t)(i+g)*LDC;
_Pragma("GCC unroll 1")for(int s=0;s<8;++s){const int k=rb+CP(s)+g*32;PF0(q+k+32);PF0(q+k+48);if(two){PF0(r+k+32);PF0(r+k+48);}
UR4 for(int x=0;x<32;x+=8){V a=VL(q+k+x);if(two)a=VA(a,VL(r+k+x));VST(c+s*32+x,a);}}}}
}else{
for(int i=0;i<128;i+=2){const int rb=i*32;
_Pragma("GCC unroll 1")for(int g=0;g<2;++g){float*c=C+(size_t)(i+g)*LDC;
{const int k=rb+g*32;PF0(q+k+32);PF0(q+k+48);if(two){PF0(r+k+32);PF0(r+k+48);}
V a=VL(q+k);if(two)a=VA(a,VL(r+k));VS(c,a);
UR3 for(int x=8;x<32;x+=8){V b=VL(q+k+x);if(two)b=VA(b,VL(r+k+x));VST(c+x,b);}}
_Pragma("GCC unroll 1")for(int s=1;s<7;++s){const int k=rb+CP(s)+g*32;PF0(q+k+32);PF0(q+k+48);if(two){PF0(r+k+32);PF0(r+k+48);}
UR4 for(int x=0;x<32;x+=8){V a=VL(q+k+x);if(two)a=VA(a,VL(r+k+x));VST(c+s*32+x,a);}}
{const int k=rb+CP(7)+g*32;PF0(q+k+32);PF0(q+k+48);if(two){PF0(r+k+32);PF0(r+k+48);}
UR3 for(int x=0;x<24;x+=8){V b=VL(q+k+x);if(two)b=VA(b,VL(r+k+x));VST(c+224+x,b);}
V a=VL(q+k+24);if(two)a=VA(a,VL(r+k+24));VS(c+248,a);}
}}
}
}
FN2 void out1(CF*q,float*C){out_(q,q,C,0);}
FN2 void out2(CF*q,CF*r,float*C){out_(q,r,C,1);}
SI CF*RQ;SI float*CQ;AI void ho(CF*q,const int h){if(CQ){float*c=CQ+h*128*LDC;if(RQ)out2(q+h*DN,RQ+h*DN,c);else out1(q+h*DN,c);}}
#define LEAF(K,X) SI ATT((noinline,noclone,hot,aligned(256),optimize("O2"))) void packed256_##K( float *A,float *B,float *C,CF *next_b,int next_lb,CF *p1xi,CF *Z,CF *R,float *O) {float *a11=A,*a12=A+SAQ,*a21=A+2*SAQ,*a22=A+3*SAQ;float *b12=B+4*PN,*b21=B+8*PN,*b22=B+12*PN;float *c12=C+RT,*c21=C+DN,*c22=c21+RT,*x1=(float *)p1xi;KM(0,p1xi,H);x1[0]=x1[1]=0;for (int k=3;k>=0;--k) {float *p=B+k*PN;first_panel(C+CP(k),a11,p,p+4096);KM(1,p+4096,32);p128_snbq(p,p+4096,C+CP(k)+2*PDS,a21+(3-k)*441*16,k?p-PN:b12+3*PN,32,a11+2*H,p1xi+2,63); }sa_s312(a11,a21,a22);{__m256i r=KX[0];for(int i=0;i<H;i+=8){  r=MAX_(r,MAX_(MAX_(ABS_(VL(xi+i)),ABS_(VL(POOL.x3+i))),MAX_(ABS_(VL(POOL.x7+i)),ABS_(VL(POOL.x4+i)))));}KX[0]=r;}POOL.x3[0]=POOL.x3[1]=0;POOL.x7[0]=POOL.x7[1]=0;for (int k=3;k>=0;--k) {float *t=b12+k*PN;first_panel(c22+CP(k),a11,t,AR.s.ny2_[k]);KM(1,AR.s.ny2_[k],32);p128_snbq2(t,AR.s.ny2_[k],c22+CP(k)+2*PDS,k?t-PN:b22,32,a11+2*H,POOL.x3+2,63); }for (int k=0;k<4;++k) {packed_t23(b22+k*PN,b12+k*PN,B+k*PN,ny[k],AR.s.ne3_[k],a21,c21+CP(k));KM(1,b22+k*PN+4096,32);KM(1,ny[k],32);KM(1,AR.s.ne3_[k],32);UR4 for(int i=0;i<32;i+=8)VS(ny[k]+i,VA(VA(VA(VL(ny[k]+i),VL(B+k*PN+4096+i)),VL(AR.s.ny2_[k]+i)),VL(AR.s.ne3_[k]+i)));p128_snbq2(B+k*PN,AR.s.ne3_[k],c21+CP(k)+2*PDS,k<3?b22+(k+1)*PN:A_str2,32,a21+2*H,POOL.x7+2,63); }for(int i=0;i<H;i+=8)VS(xi+i,VA(VA(VA(VL(xi+i),VL(x1+i)),VL(POOL.x3+i)),VL(POOL.x7+i)));for (int k=3;k>=0;--k) p128_u3##K(b12+k*PN,ny[k],C+CP(k),c21+CP(k),k?b12+(k-1)*PN:b22,32,A_str2,xi,64 X(DN+RT+CP(k)));sa_tail(a12);KM(0,xi,H);KM(0,POOL.x2,H);VP(VA,POOL.x2,x1,H)VP(VD,xi,POOL.x7,H)for (int k=0;k<4;++k) {float *p=b22+k*PN;VP(VD,p+4096,AR.s.ne3_[k],32)p128_add##K(p,p+4096,c12+CP(k),k<3?p+PN:b21,32,A_str2,xi,64 X(RT+CP(k))); }for (int k=0;k<4;++k) {float *p=b21+k*PN;first_panel_dual(C+CP(k),p,b12+k*PN,ny[k],a12);KM(1,ny[k],32);KM(1,p+4096,32);V2(VA,C+CP(k),B+k*PN+4096)VP(VA,p+4096,B+k*PN+4096,32)if (#K[1] != '0') two_rows(C+CP(k),Z+CP(k),R+CP(k),O+CP(k),#K[0],#K[1]);p128_add##K(p,p+4096,C+CP(k)+2*PDS,k<3?p+PN:a22,32,a12+2*H,POOL.x2+2,63 X(CP(k)+64)); }ho(#K[0] == '5'?O:C,0);VP(VD,POOL.x4,POOL.x3,H)for (int k=3;k>=0;--k) {VP(VD,ny[k],AR.s.ny2_[k],32)p128_add##K(b12+k*PN,ny[k],c21+CP(k),k?b12+(k-1)*PN:next_b,k?32:next_lb,a22,POOL.x4,64 X(DN+CP(k))); }ho(#K[0] == '5'?O:C,1); }
LEAF(U0,X0)
LEAF(U,X1)
LEAF(5a,X1)
LEAF(3a,X1)
LEAF(2b,X1)
LEAF(5b,X1)
LEAF(3b,X1)
SI const UN short SH[8][16]={{189,108,45,24,64,133,222,415,480,305,249,333,380,479,259,437},{80,131,99,45,162,9,384,449,320,313,253,378,497,200,261,430},{94,143,49,191,19,123,284,224,426,383,315,401,320,472,199,494},{91,10,106,138,166,43,311,450,255,203,484,440,256,391,380,328},{30,47,157,99,179,88,365,485,271,316,215,244,404,442,464,320},{131,32,111,31,175,90,192,401,480,315,247,477,380,321,260,439},{26,100,166,86,58,141,318,211,400,371,344,480,233,263,471,444},{94,143,49,191,19,123,284,224,426,383,315,401,320,472,199,494}};
SI const UN short*SR;
SI float*at(int i){const int p=SR[i]>>5,g=p-6;return AR.s.b+(g<0?p*PBUF:(6+4*g)*PBUF+(g>5?4096+(g-6)*384:g>1?(g-2)*384:0))+p*(long)SHF+1024*(SR[i]&31);}
SI float*FL[NB];
SI int FN;
AI float*get(void){return FL[--FN];}
AI void put(float*p){if((size_t)(p-AR.s.b)<(size_t)NW*(PBUF+SHF))FL[FN++]=p;}
SI float*OA[7],*OB[7];
AI int ia(int i,int j){return((i>>7)*2+((j>>7)&1))*SAQ+(i&126)*H+((j&64)?0:16)+4*(j&63);}
AI int blk(int i,int j,int nb){return nb==2?(i>>8)*2+(j>>8):((i>>9)*2+(j>>9))*4+((i>>8)&1)*2+((j>>8)&1);}
AI void wr(float*p,V v,const int nt){if(nt)VST(p,v);else VS(p,v);}
/* kamenlevi: level 2 B sums in sweeps. Writing wants long runs per panel, reading wants whole rows: so two records of each of the 16 panels are written
 * in one run, while the rows of the next sweep come into L2 in row order. */
#define PF4x(p) do{CF*p_=(p);PF1(p_);PF1(p_+512);PF1(p_+512*1024);PF1(p_+512*1024+512);}while (0)
#define S4x(p,r,take) do{V a_=VLU(p),b_=VLU((p)+512),c_=VLU((p)+512*1024),d_=VLU((p)+512*1024+512);if(take)PEAK4;(r)[0]=a_;(r)[1]=c_;(r)[2]=VD(d_,VD(b_,a_));(r)[3]=d_;}while (0)
AI int st_(int u){return((u)&3)+(((u)&4)?256:0)+(((u)>>1)&252);}
FN2 void pack_a(CF*RS X,float*const*S){
enum{s=1024,q=512*1024,h=512};const V zz=ZR;
__m256i top=_mm256_setzero_si256(),alt=top;
for(int u=0;u<h;u+=2){const int i=st_(u);for(int j=0;j<h;j+=H){
const int in=(i>>8)*2+(j>>8),dot=in!=2&&!(i&128)&&!(j&128),kd=in==3?2:in;V f_[4]={zz,zz,zz,zz};
CF*x=X+(size_t)i*s+j;
const int b=blk(i,j,2),o0=ia(i&255,(j&255)+64);
float*RS d0=S[b]+o0,*RS d1=S[4+b]+o0,*RS d2=S[8+b]+o0,*RS d3=S[12+b]+o0;
for(int c=0;c<64;c+=16){
CF*p_=X+st_((u+4)&511)*s+j+c;UR2 for(int z=0;z<2;++z,p_+=s){PF1(p_);PF1(p_+h);PF1(p_+q);PF1(p_+q+h);PF1(p_+64);PF1(p_+64+h);PF1(p_+64+q);PF1(p_+64+q+h);}
UR4 for(int e=0;e<8;e+=2){V y[4][2];float*const O_[4]={d0,d1,d2,d3};
UR2 for(int g=0;g<2;++g){CF*w=x+c+(e>>2)*8+g*s+(e&2?0:64);
V a_=VLU(w),b_=VLU(w+h),c_=VLU(w+q),d_=VLU(w+q+h),v_=VD(VA(c_,d_),a_);PEAK4;
y[0][g]=a_;y[1][g]=b_;y[2][g]=v_;y[3][g]=d_;}
const int k=4*c+e*8;UR4 for(int z=0;z<4;++z){VS(O_[z]+k,y[z][0]);VS(O_[z]+k+8,y[z][1]);}
if(in==3)UR4 for(int z=0;z<4;++z){float*v=O_[z]-PBUF+k;CF*a=O_[z]-3*PBUF+k;y[z][0]=VD(VA(VL(v),y[z][0]),VL(a));y[z][1]=VD(VA(VL(v+8),y[z][1]),VL(a+8));VS(v,y[z][0]);VS(v+8,y[z][1]);}
if(dot&&e&2)UR4 for(int z=0;z<4;++z)f_[z]=sa_dot(y[z][0],y[z][1],f_[z]);
}
}
if(dot)for(int z=0;z<4;++z)sa_finish(XQ[z][kd]+(i&127),f_[z],zz);
}}peak[0]=MAX_(top,alt);
__asm__ __volatile__("jmp 1f\n.skip 3560,0xcc\n1:");
}
AI void pb_wr(float*d0,float*d1,float*d2,float*d3,int o,const V*vx,const V*vy,int in,int up){
float*const O_[4]={d0,d1,d2,d3};
UR4 for(int z_=0;z_<4;++z_){
float*p_=O_[z_]+o;V x_=vx[z_],y_=vy[z_];
if(up&&in!=1){x_=VD(x_,VL(p_-4*PN));y_=VD(y_,VL(p_-4*PN+8));}
if(in==1){x_=VD(x_,VL(p_-PBUF));y_=VD(y_,VL(p_-PBUF+8));}
VS(p_,x_);VS(p_+8,y_);
if(in==3){p_-=2*PBUF;x_=VD(x_,VL(p_));y_=VD(y_,VL(p_+8));VS(p_,x_);VS(p_+8,y_);}
}}
SI ATT((noinline,noclone,hot,aligned(64),section(".text.zztop"),optimize("O3"))) void pack_b_i(CF*RS X,float*const*S){
__m256i top=_mm256_setzero_si256(),alt=top;
for(int u=0;u<512;u+=2){const int i=st_(u),ri=i&255,hi=(i&64)!=0,nr=st_((u+4)&511)*1024;
CF*x=X+(size_t)i*1024;
if(i<H){
const int o0=((ri&63)>>1)*128+(hi?0:32);
for(int bj=0;bj<256;bj+=H){
const int up=(bj&H)!=0,o1=o0+(up?4*PN:0);
float*d0=S[0]+o1,*d1=S[4]+o1,*d2=S[8]+o1,*d3=S[12]+o1;
for(int c=0;c<H;c+=16){
CF*p=x+bj+c,*f=X+nr+bj+c;PF4x(f);PF4x(f+1024);
const int k=(c>>5)*PN+(hi?(c&31):((c&16)*4));
if(hi){UR2 for(int g=0;g<2;++g){V l_[4],r_[4];CF*w=p+g*1024;S4x(w,l_,1);S4x(w+8,r_,1);pb_wr(d0,d1,d2,d3,k+g*64,l_,r_,0,up);}}
else{UR2 for(int sd=0;sd<2;++sd){V l_[4],r_[4];CF*w=p+sd*8;S4x(w,l_,1);S4x(w+1024,r_,1);pb_wr(d0,d1,d2,d3,k+sd*16,l_,r_,0,up);}}
}}
{float*d0=S[1]+o0,*d1=S[5]+o0,*d2=S[9]+o0,*d3=S[13]+o0;
float*const O_[4]={d0,d1,d2,d3};
#define PB1(w_,o_) do{V u_[4],v_[4];S4x((w_),u_,1);UR4 for(int z_=0;z_<4;++z_){float*q_=O_[z_]+(o_);VS(q_,VD(u_[z_],VL(q_-PBUF)));}\
S4x((w_)+H,v_,1);UR4 for(int z_=0;z_<4;++z_){float*q_=O_[z_]+4*PN+(o_);VS(q_,VD(VD(v_[z_],u_[z_]),VL(q_-PBUF)));}}while(0)
for(int c=0;c<H;c+=16){
CF*p=x+256+c,*f=X+nr+256+c;PF4x(f);PF4x(f+1024);PF4x(f+H);PF4x(f+H+1024);
const int k=(c>>5)*PN+(hi?(c&31):((c&16)*4));
if(hi){PB1(p,k);PB1(p+8,k+8);PB1(p+1024,k+64);PB1(p+1032,k+72);}
else{PB1(p,k);PB1(p+1024,k+8);PB1(p+8,k+16);PB1(p+1032,k+24);}
}
#undef PB1
}
}else{
for(int bj=0;bj<512;bj+=H){
const int b=blk(i,bj,2),up=ri<H&&(bj&H);
const int o0=(ri>>7)*8*PN+((ri&63)>>1)*128+((bj>>7)&1)*4*PN+(hi?0:32);
float*d0=S[b]+o0,*d1=S[4+b]+o0,*d2=S[8+b]+o0,*d3=S[12+b]+o0;
for(int c=0;c<H;c+=16){
CF*p=x+bj+c,*f=X+nr+bj+c;PF4x(f);PF4x(f+1024);
const int k=(c>>5)*PN+(hi?(c&31):((c&16)*4));
if(hi){UR2 for(int g=0;g<2;++g){V l_[4],r_[4];CF*w=p+g*1024;S4x(w,l_,1);S4x(w+8,r_,1);pb_wr(d0,d1,d2,d3,k+g*64,l_,r_,b,up);}}
else{UR2 for(int sd=0;sd<2;++sd){V l_[4],r_[4];CF*w=p+sd*8;S4x(w,l_,1);S4x(w+1024,r_,1);pb_wr(d0,d1,d2,d3,k+sd*16,l_,r_,b,up);}}
}}
}}peak[1]=MAX_(top,alt);
}
FN2 void pack_b(CF*RS X,float*const*S){pack_b_i(X,S);__asm__ __volatile__("jmp 1f\n.skip 9710,0xcc\n1:");}
FN2 void mid_a(float*RS a,float*RS b,float*RS v,CF*RS d){const V z=ZR;
for(int r=0;r<H;r+=2){V e0=z,e2=z,e3=z,e4=z;
for(int o=r*H;o<r*H+2*H;o+=32){V p[4];
PF0(a+o+32);PF0(b+o+32);PF0(v+o+32);PF0(d+o+32);
PF0(a+2*SAQ+o+32);PF0(b+2*SAQ+o+32);PF0(v+2*SAQ+o+32);PF0(d+2*SAQ+o+32);
PF0(a+3*SAQ+o+32);PF0(b+3*SAQ+o+32);PF0(v+3*SAQ+o+32);PF0(d+3*SAQ+o+32);
UR4 for(int k=o;k<o+32;k+=8){
#define INV(u) V u##4=VL(u+3*SAQ+k),u##3=VD(VL(u+k),u##4),u##1=VA(VL(u+2*SAQ+k),u##3);
INV(v)INV(a)INV(b)
V s=VA(v1,a1),t=VD(b1,v1),w=VL(d+k),y=VD(w,v1);
VS(a+k,s);VS(b+k,t);VS(v+k,y);
if(k==o+16){p[0]=s;p[1]=y;p[2]=t;p[3]=w;}
if(k==o+24){e0=sa_dot(p[0],s,e0);e2=sa_dot(p[1],y,e2);e3=sa_dot(p[2],t,e3);e4=sa_dot(p[3],w,e4);}
#define FWD(j) VS(a+(j-1)*SAQ+k,VA(v##j,a##j));VS(b+(j-1)*SAQ+k,VD(b##j,v##j));VS(v+(j-1)*SAQ+k,VD(VL(d+(j-1)*SAQ+k),v##j));
FWD(3)FWD(4)
#undef INV
}}
sa_twins(POOL.x1[0]+r,POOL.x1[2]+r,e0,e2);sa_twins(POOL.x1[3]+r,POOL.x1[4]+r,e3,e4);
}
for(int k=0;k<H*H;k+=16){PF0(a+SAQ+k+32);PF0(b+SAQ+k+32);PF0(v+SAQ+k+32);PF0(d+SAQ+k+32);
UR2 for(int j=k;j<k+16;j+=8){V v2=VL(v+SAQ+j),a2=VL(a+SAQ+j),b2=VL(b+SAQ+j);VS(a+SAQ+j,VA(v2,a2));VS(b+SAQ+j,VD(b2,v2));VS(v+SAQ+j,VD(VL(d+SAQ+j),v2));}
}
#undef FWD
}
FN2 void mid_b(float*RS p,float*RS c,float*RS t,CF*RS d){
for(int m=0;m<4*PN;m+=PN)for(int o=m;o<m+H*32;o+=16){
UR4 for(int y=0;y<4;++y){int f=y*4*PN+o+32;PF0(p+f);PF0(c+f);PF0(t+f);PF0(d+f);}
UR2 for(int k=o;k<o+16;k+=8){
#define INV(u) V u##3=VL(u+8*PN+k),u##4=VL(u+12*PN+k),u##0=VD(u##3,VL(u+4*PN+k)),u##2=VD(u##4,u##0),u##1=VD(u##0,VL(u+k));
#define FWD(j) VS(p+(j-1)*4*PN+k,VD(t##j,p##j));VS(c+(j-1)*4*PN+k,VD(c##j,t##j));VS(t+(j-1)*4*PN+k,VD(VL(d+(j-1)*4*PN+k),t##j));
INV(t)INV(p)INV(c)FWD(1)FWD(2)FWD(3)FWD(4)
#undef INV
#undef FWD
}}
}
#define FOR4(i) UR4 for(int i=0;i<4;++i)
#define SBQ (4*PN)
AI void inv_a_s(float*RS u,int o,int n){
_Pragma("GCC unroll 1")for(int k=o;k<o+n;k+=16){PF0(u+k+32);PF0(u+2*SAQ+k+32);PF0(u+3*SAQ+k+32);
UR2 for(int j=k;j<k+16;j+=8){V f=VL(u+3*SAQ+j),t=VD(VL(u+j),f);VS(u+j,VA(VL(u+2*SAQ+j),t));VS(u+2*SAQ+j,t);}
}
}
AI void one_a_s(float*RS a,float*RS b,float*RS v,CF*RS d,int off,int o,int n,int pa){
a+=off;b+=off;v+=off;d+=off;
_Pragma("GCC unroll 1")for(int k=o;k<o+n;k+=16){
FOR4(z){PF0(d+z*PBUF+k+32);if(pa){PF0(a+z*PBUF+k+32);PF0(b+z*PBUF+k+32);PF0(v+z*PBUF+k+32);}}
UR2 for(int j=k;j<k+16;j+=8){
#define ONE_(u,x0,x1,x2,x3) V x3=VL(u+3*PBUF+j),x2=VD(x3,VL(u+2*PBUF+j)),x0=VD(VL(u+j),x2),x1=VA(VL(u+PBUF+j),x2);
#define PUT_(u,i,val) VS(u+i*PBUF+j,val)
ONE_(v,v0,v1,v2,v3)
{ONE_(a,a0,a1,a2,a3)PUT_(a,0,VA(v0,a0));PUT_(a,1,VA(v1,a1));PUT_(a,2,VA(v2,a2));PUT_(a,3,VA(v3,a3));}
{ONE_(b,a0,a1,a2,a3)PUT_(b,0,VD(a0,v0));PUT_(b,1,VD(a1,v1));PUT_(b,2,VD(a2,v2));PUT_(b,3,VD(a3,v3));}
PUT_(v,0,VD(VL(d+j),v0));PUT_(v,1,VD(VL(d+PBUF+j),v1));PUT_(v,2,VD(VL(d+2*PBUF+j),v2));PUT_(v,3,VD(VL(d+3*PBUF+j),v3));
#undef ONE_
#undef PUT_
}}
}
FN2 void top_a(float*RS a,float*RS b,float*RS v,float*RS d){
one_a_s(a,b,v,d,SAQ,0,H*H,1);
const V zz=ZR;
for(int r=0;r<H;r+=2){V e[3][3];for(int z=0;z<9;++z)e[z/3][z%3]=zz;
for(int o=r*H;o<r*H+2*H;o+=64){
_Pragma("GCC unroll 1")for(int z=0;z<4;++z){inv_a_s(v+z*PBUF,o,64);inv_a_s(a+z*PBUF,o,64);inv_a_s(b+z*PBUF,o,64);}
one_a_s(a,b,v,d,0,o,64,0);one_a_s(a,b,v,d,2*SAQ,o,64,0);one_a_s(a,b,v,d,3*SAQ,o,64,0);
for(int q=o+16;q<o+64;q+=32)UR3 for(int z=0;z<3;++z){CF*a_=a+z*PBUF+q,*b_=b+z*PBUF+q,*v_=v+z*PBUF+q;e[0][z]=sa_dot(VL(a_),VL(a_+8),e[0][z]);e[1][z]=sa_dot(VL(b_),VL(b_+8),e[1][z]);e[2][z]=sa_dot(VL(v_),VL(v_+8),e[2][z]);}
}
for(int z=0;z<3;++z)for(int t=0;t<3;++t)sa_finish(XQ[z][t]+r,e[z][t],zz);
}
}
AI void inv_b_s(float*RS u,int o,int n){
_Pragma("GCC unroll 1")for(int k=o;k<o+n;k+=16){PF0(u+k+32);PF0(u+SBQ+k+32);PF0(u+2*SBQ+k+32);PF0(u+3*SBQ+k+32);
UR2 for(int j=k;j<k+16;j+=8){V c_=VL(u+2*SBQ+j),d_=VL(u+3*SBQ+j),t_=VD(c_,VL(u+SBQ+j));VS(u+SBQ+j,VD(d_,t_));VS(u+j,VD(t_,VL(u+j)));}
}
}
AI void one_b_s(float*RS p,float*RS c,float*RS t,CF*RS d,int off,int o,int n){
p+=off;c+=off;t+=off;d+=off;
_Pragma("GCC unroll 1")for(int k=o;k<o+n;k+=16){
FOR4(z)PF0(d+z*PBUF+k+32);
UR2 for(int j=k;j<k+16;j+=8){
#define OB_(u,x0,x1,x2,x3) V x3=VL(u+3*PBUF+j),x1=VD(x3,VL(u+PBUF+j)),x0=VD(x1,VL(u+j)),x2=VA(VL(u+2*PBUF+j),x1);
#define PB_(u,i,val) VS(u+i*PBUF+j,val)
OB_(t,t0,t1,t2,t3)
{OB_(p,a0,a1,a2,a3)PB_(p,0,VD(t0,a0));PB_(p,1,VD(t1,a1));PB_(p,2,VD(t2,a2));PB_(p,3,VD(t3,a3));}
{OB_(c,a0,a1,a2,a3)PB_(c,0,VD(a0,t0));PB_(c,1,VD(a1,t1));PB_(c,2,VD(a2,t2));PB_(c,3,VD(a3,t3));}
PB_(t,0,VD(VL(d+j),t0));PB_(t,1,VD(VL(d+PBUF+j),t1));PB_(t,2,VD(VL(d+2*PBUF+j),t2));PB_(t,3,VD(VL(d+3*PBUF+j),t3));
#undef OB_
#undef PB_
}}
}
FN2 void top_b(float*RS p,float*RS c,float*RS t,float*RS d){
for(int m=0;m<SBQ;m+=PN)for(int o=m;o<m+H*32;o+=64){
_Pragma("GCC unroll 1")for(int z=0;z<4;++z){inv_b_s(t+z*PBUF,o,64);inv_b_s(p+z*PBUF,o,64);inv_b_s(c+z*PBUF,o,64);}
_Pragma("GCC unroll 1")for(int y=0;y<4;++y)one_b_s(p,c,t,d,y*SBQ,o,64);
}
}
/* one 512 product in the order P1 P2 P6 P7 P4 P5 P3. D: target, four buffers in a row, or 0: then the quarters go to C at O.
 * R: partial result one level up that the tiles add (kinds b); RO: one that the copy to C adds */
#define LV(K,ia,ib,w,z,nb,q,o) packed256_##K(OA[ia],OB[ib],w,nb,32,POOL.x1[ia],z,R+(q)*PBUF,o);
#define DONE(ia,ib) put(OB[ib]);put(OA[ia]);
#define SO(q) CQ=O?O+((q)>>1)*256*LDC+((q)&1)*256:0;RQ=RO?RO+(q)*PBUF:0;
#define OUT(b,q) CQ=0;
#define TW(q) (D?D+(q)*PBUF:get())
#define RUN(F,K2) SI ATT((noinline,noclone,hot,aligned(64))) void leaves_##F(float (*xq)[H+8],float *const *qa,float *const *qb,CF *R,float *D,CF *RO,float *O) {float *t,*p1,*p5,*u2,*u3;OA[5]=OA[0]=qa[0];OA[6]=OA[3]=qa[1];OA[1]=OA[2]=qa[2];OA[4]=qa[3];OB[4]=OB[2]=qb[0];OB[5]=OB[3]=qb[2];OB[1]=OB[0]=qb[1];OB[6]=qb[3];for(int k=0;k<H;k+=8) {VS(POOL.x1[5]+k,VL(xq[0]+k));VS(POOL.x1[6]+k,VL(xq[1]+k));VS(POOL.x1[1]+k,VL(xq[2]+k)); }p1=get();LV(U0,5,4,p1,0,OB[5]+3*PN,0,0) DONE(5,4) t=TW(0);SO(0)LV(K2,6,5,t,p1,OB[1]+3*PN,0,0) OUT(t,0) put(t);DONE(6,5) u2=get();LV(U,1,1,u2,p1,OB[2]+3*PN,0,0) put(p1);DONE(1,1) mid_a(qa[0],qa[1],qa[2],qa[3]);mid_b(qb[0],qb[2],qb[1],qb[3]);u3=get();LV(U,2,2,u3,u2,OB[3]+3*PN,0,0) DONE(2,2) t=TW(2);SO(2)LV(K2,4,3,t,u3,OB[0]+3*PN,2,0) OUT(t,2) put(t);DONE(4,3) p5=get();t=TW(3);SO(3)LV(5##F,0,0,p5,u3,OB[6]+3*PN,3,t) OUT(t,3) put(u3);put(t);DONE(0,0) t=TW(1);SO(1)LV(3##F,3,6,t,u2,NULL,1,p5) OUT(t,1) put(u2);put(p5);put(t);DONE(3,6) }
RUN(a,U)RUN(b,2b)
SI float CT[1024*1024]ATT((aligned(4096)));
SI ATT((noinline,noclone))int child(CF*A,CF*B,float*C0){
enum{q=512*1024};float*S[16],*T[16],*C=(uintptr_t)C0&31u?CT:C0,*X=at(6),*U2=at(7),*U3=X,*P5;
for(int k=0;k<16;++k){S[k]=at(8+(k>>2))+(k&3)*PBUF;T[k]=at(12+(k>>2))+(k&3)*PBUF;}
float**a11=S,**a12=S+4,**s2=S+8,**a22=S+12,**b11=T,**b21=T+4,**t2=T+8,**b22=T+12;P5=a22[0];
pack_a(A,S);pack_b(B,T);if(!g_before())return 0;
KX[0]=KX[1]=_mm256_setzero_si256();
leaves_a(XQ[0],a11,b11,X,X,0,0);
leaves_b(XQ[1],a12,b21,X,0,0,C);
leaves_b(XQ[2],s2,t2,X,U2,0,0);
top_a(a11[0],a12[0],s2[0],a22[0]);top_b(b11[0],b21[0],t2[0],b22[0]);
leaves_b(XQ[2],s2,b11,U2,U3,0,0);
leaves_b(XQ[3],a22,b21,U3,0,0,C+q);
leaves_a(XQ[0],a11,t2,X,P5,U3,C+q+512);
leaves_b(XQ[1],a12,b22,U2,0,P5,C+512);
_mm_sfence();if(C!=C0)__builtin_memcpy(C0,CT,sizeof CT);
return g_after();
}
SI ATT((noinline,noclone))int kl_outer(CF*A,CF*B,float*C){
if(__builtin_expect(!scratch,0)){
uintptr_t mask=16777215;
scratch=(union Work*)(((uintptr_t)storage+mask)&~mask);
#if defined(__linux__) && defined(MADV_HUGEPAGE)
int saved=errno;
madvise(&AR,sizeof AR,MADV_HUGEPAGE);
madvise(&AR,sizeof AR,23);
madvise(&AR,sizeof AR,25);
errno=saved;
#endif
}
SR=SH[0];FN=0;for(int k=NW-1;k>=0;--k)FL[FN++]=at(k);
return child(A,B,C);
}
#endif
ATT((hot,aligned(64)))void challenge_gemm(CF*A,CF*B,float*C,int M,int N,int K){
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
if(__builtin_expect(((M^1024)|(N^1024)|(K^1024))==0,1)){if(__builtin_expect(!kl_outer(A,B,C),0))kl_plain(A,B,C,M,N,K);return;}
#endif
kl_plain(A,B,C,M,N,K);
}
