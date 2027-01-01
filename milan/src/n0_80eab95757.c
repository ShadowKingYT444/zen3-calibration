/* Terry-Ding, MIT. Reuse our braidlow 13-cube two-blend body,
 * derived from #35158. The first entry checks all words from both
 * operands. The C entry uses the same kernel after a full peak check.
 * Earlier comments apply to their ancestors. */
/* Terry-Ding MIT #35755 #35158 #35108 #34802 #34309 on isultanov #34087. Interleave checked partial stores.
 * C-relative panels and dispatch and 7 placement after SohaibAli9 #34898 (MIT). Rectangle registers after Violet_Turner #34540 via #34898 (MIT). */

/* isultanov (v29): Lexovian #33852 (112.718 @ jit=1.51%, MIT, on SohaibAli9 #33727 w040) + likely square dispatch hint (<=65536B). */
/* WERR Zen 3 Milan N=0 v113b: zero-mul bit-packed dispatch + direct tail-calls (45^3/100^3/rect) on #33727 SohaibAli9 (112.859 @ 1.33%, MIT). */
/* n0_general_w4, by SohaibAli9 (MIT, Copyright (c) 2026 SohaibAli9), 2026-12-27. */
/* n0_general_v2, by SohaibAli9 (MIT), 2026-12-27. */
/* n0_general_v1. Derived from autoprize entry #31473 by saatvik-viniak (MIT), itself from #30463 by kamenlevi and #28123, #26336 by tcb_dna; all notices follow.
 * Changes by SohaibAli9, 2026-12-27 (MIT, Copyright (c) 2026 SohaibAli9):
 * The 50 cubed and 128x16x128 tiles are our own, in instruction orders found by timing search, from our N = 128 kernel: #16920 and #16887 by Lexovian,
 * #13816, #8776 and #7467 by apullin, #14361, #12473 and #3541 by tcb_dna, #3119 by tugay, #2589 and #3033 by saatvik-viniak (all MIT). */
/* Derived from autoprize entry #30463 by kamenlevi; changes by saatvik-viniak: pair-sum guards on every paired-step path (exact fallback; pair sums above 2^6 also fall back), the 8-sample power-of-2 prescaling removed, the 23-cubed pair-sum test moved to the tail of its tile code. */
/* Changes by kamenlevi, December 2026: the 45 and 63 cubed tiles and packing strips in new instruction orders. Direct source: autoprize #28123 by tcb_dna, MIT; credits follow. 23 cubed: new, 4 pairs of steps as (a+b')(a'+b), tiles of 3 rows by 3 vectors after a first tile that packs B. 7 cubed: new, two steps to one 8-byte broadcast, at the entry itself. 50 cubed: new packing strip. 31 cubed: packed strip at a fixed distance from C. */
/* n0-shape-paths-82: autoprize #27188 by saatvik-viniak with changes by tcb_dna, 2026-12-24 (MIT). Its tiles, its order and places of the code; new here:
 * 63 cubed: its looped 4 by 16 tile of 45 cubed extended to 4 * 15 + 3 depth steps and written out without the loop, with a packing strip for 3 first rows.
 * 31 and 50 cubed: only the row sums that are used, four rows added up by unpack and shuffle (the latter as #27305 by doofzijing, MIT).
 * 100 cubed: exact row sums and the last columns 5 rows at a time, as #27165 by karnati praveen (MIT).
 * 45, 50, 63 and 100 cubed, 16x128x128: packed block at the first of 8 places whose address bits differ from those of A, B and C;
 * tried from the first to the last at 45 cubed and from the last to the first at the others.
 * Row and column sums of 63 cubed, 48x48x100 and 128x16x128, row sums of 45 cubed and column sums of 50 and 100 cubed in that block too.
 * 31 cubed (rows 3 to 30), 63 cubed, 48x48x100: another order of the instructions in the tile.
 * 13 cubed asked for directly, the other cubes through the table. */
/* Derived from autoprize entry #26336 by tcb_dna; changes by saatvik-viniak: its 50 cubed tile and packing strip unchanged but at another code address, looped 4x16 tile for 45 cubed, 100 cubed with B packed in tile order, 16x128x128 with the tile of #26133 by SohaibAli9, 48x48x100 with streaming stores when C is aligned (all as in our #26526); 128x16x128 with the tile of our #26250 at another code address and the column sums of #26769 by isultanov; 15 cubed with the tile of #26717 by doofzijing; 13 cubed first tile in a searched instruction order. */
/* paired-steps-shapes-42: single precision C = A * B for the General shapes, for Zen 3. tcb_dna, 2026-12-23.
 * SPDX-License-Identifier: MIT
 * Copyright (c) 2026 tcb_dna and the AutoPrize contributors named here.
 * Two direct depth steps and one pair (a1+b2)(a2+b1) per group, order of the 2 by 32 tile and layout of the packed B: from the N128 kernel
 * autoprize #13816 by apullin with changes by tcb_dna, #16887 by Lexovian and #24930 by SohaibAli9 (MIT). Tiles for 7, 13, 15 and 23 cubed: tcb_dna.
 * B read in place at 48x48x100 and 128x16x128, sums of A 16 rows at a time, jumps between groups, order of the direct 2 by 32 tile: from #26112 by SohaibAli9 (MIT).
 * Rows 5, 5, 5 at 15 cubed: as #26153 by Lexovian (MIT).
 * Packing, first rows and column sums in one pass at 31, 45, 50 and 63 cubed, panels of 16 columns at 48x48x100 and 50 cubed: ideas from #26208 by saatvik-viniak and #26133 by SohaibAli9 (MIT).
 * 50 and 100 cubed: the complete paths of #26239 by saatvik-viniak (MIT), also in #26286 by Lexovian (MIT); credits there.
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
SOFTWARE. */
/* Terry-Ding, MIT. At 50 the 38 prefix updates and projection
 * roundoff fit the peak-ratio budget of 3/2. At 63 combine the
 * complete weighted energy and lower-bound peaks in one visit.
 * Zero the last speculative seed in scratch at 31, 45, 50 and 63.
 * Descriptions below refer to those earlier versions. */
/* Terry-Ding, MIT. Share loaded B vectors between arithmetic and
 * full unsigned-exponent checks. The 13 and 15 direct groups use the
 * following two visits to certify every A word. If a provisional
 * result is outside the verified domain, the general path overwrites
 * the entire matrix. Older descriptions refer to their own versions. */
/* Terry-Ding MIT. Direct long products in balanced partial sums.
 * At 16 by 128 traverse the rows before advancing the depth group.
 * All inputs checked for both operands. The three smallest direct
 * bodies also have rounding margin for directed modes. Older comments
 * apply to their named versions. */
/* Terry-Ding MIT. Put the full direct-kernel exponent test ahead of
 * the deep-product frame. When any word is outside the broad normal
 * range, evaluate both complete absolute maxima before dispatch. */
/* Terry-Ding, MIT. General. Long products use four independent
 * mixed sections and a balanced fold. Energy and peak checks use
 * the complete inputs. Direct 7/13/15 and medium cube bodies adapted
 * from Lexovian #58853, MIT. Complete-input widening from our
 * sections29. Earlier descriptions refer to their ancestors only. */
/* Terry-Ding, MIT. A sectioned Winograd calculation for the General
 * shapes. Each block shares its projections across output tiles.
 * Full binary32 peaks select a proven rounding domain at each K.
 * Complete exact-input binary64 recovery outside that domain.
 * Conversion and recovery code from our large pairwise tree.
 * Earlier comments apply to those ancestors only. */
/* Terry-Ding (MIT). A 4x24 outer product, sixteen or thirty-two
 * consecutive products and a tile-local pairwise carry tree for the
 * three large sizes. No transformed products or page actions.
 * Widening and narrowing helpers from our N32 sprint. Original
 * attribution retained. Older comments concern those sources only. */
/* Terry-Ding, MIT. New complete integer peak reductions, relative
 * dispatch, four-row direct FMA kernel and tiny-output conversion.
 * Both operand peaks must be in [2^-44,2^48). All other cases and
 * non-square shapes use exact-input binary64 accumulation.
 * Mixed products require max(A)/max(B) in [1/2,2] in magnitude.
 * Use #41742 column accumulation, #41839 repeated arithmetic and
 * switch to ordinary direct FMA for the remaining safe exponents.
 * Below are historical credits from Terry-Ding #41839 and BajwaLabs
 * #41742, including apullin #13743. Earlier guard descriptions apply
 * only to their respective older sources. */
/* Terry-Ding MIT. Derived from BajwaLabs #41742, CedarloopDataAI
 * #39725 and tcb_dna #35929, including apullin #13743. A new
 * two-term column contraction checks each leading product and
 * the following fused sum. Four groups accumulate using the
 * third output row for temporary sums. The last two rows use
 * unseeded mixed arithmetic. All further tiles use both projections
 * as seeds. Check all row products. Replace the output trigger
 * with lower witnesses on both axes at every depth. Use the
 * exact-input binary64 retry from our #41747 for all alarms.
 * Earlier descriptions refer to the sources they credit. */
/* BajwaLabs MIT. K order for main pairs of rows: [16, 20, 18, 19, 17, 21, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 4, 2, 3, 1, 5, 22, 23, 31, 24, 26, 27, 28, 30, 29, 25]. Exact signed polynomial comparison. */
/* BajwaLabs, MIT 2026. Adapted from CedarloopDataAI #39725.
 * Compute direct products on a conditioning failure before reusing the correction buffers.
 * Carry partial B corrections alongside a bound on all paired B inputs and AA products.
 * The conditioning fallback uses direct FP32 FMA.
 */
/* CedarloopDataAI, December 2026 (MIT). Derived from autoprize entry #35929 by tcb_dna; its main path, credits and licence are kept.
 * Change: products that leave the main path (operands of very different magnitude, other shapes) are accumulated in binary64. */
/* SPDX-License-Identifier: MIT
 * tcb_dna. Derived from or crediting these autoprize entries: Alerdd #29402; apullin #6973 #11995 #13743; kamenlevi
 * #30116; karnati praveen #21751; RoaringRagnar #10850 #11641; saatvik-viniak #2522 #3044 #10956 #14040 #16930 #29809;
 * SohaibAli9 #22119 #34266; tcb_dna #3180 #9090 #13537 #13884 #26078; tugay #2418; zmtrx #17221. Kernels derived from
 * entry #13743 by apullin must keep a header naming it.
 * Copyright (c) 2026 AutoPrize contributors
 *
 * MIT License
 *
 * Copyright (c) 2026 AutoPrize & Contributors (sgemm-claude, muatfan-Najm, CubeJerry, rpinho, zianyan)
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
#if defined(__x86_64__) && defined(__SSE2__)
#include <immintrin.h>
#endif

/* Convert a tiny FP64 result to integral subnormal units first. This
 * preserves its FP32 bits even with FTZ. Bound oversized roundoff at
 * the largest finite FP32 result. */
static inline float tg_narrow(double x) {
    if (x > 0x1.fffffep127) return 0x1.fffffep127f;
    if (x < -0x1.fffffep127) return -0x1.fffffep127f;
    if (__builtin_fabs(x) >= 0x1p-126) return (float)x;
#if defined(__x86_64__) && defined(__SSE2__)
    int i = _mm_cvtsd_si32(_mm_set_sd(x * 0x1p149));
    unsigned u = i < 0 ? 0x80000000u | (unsigned)(-i) : (unsigned)i;
    float y;
    __builtin_memcpy(&y,&u,4);
    return y;
#else
    return (float)x;
#endif
}
/* Reconstruct small inputs exactly even when denormals are zero in
 * native FP32 arithmetic. A normal binary32 is exact in binary64. */
static inline double tg_read(const float *p) {
    unsigned u;
    __builtin_memcpy(&u,p,sizeof u);
    unsigned m=u&0x7fffffffU;
    if (m>=0x800000U) return (double)*p;
    return ((u>>31)?-(double)m:(double)m)*0x1p-149;
}
/* Widen both inputs only in a small private strip. Outputs have one
 * narrowing operation each, including those that round subnormal. */
static __attribute__((noinline,optimize("no-associative-math")))
void wide_entry(const float *a,const float *b,float *c,int m,int n,int k){
 if(m<=0||n<=0)return;
 if(k<=0){for(size_t q=0;q<(size_t)m*n;q++)c[q]=0;return;}
 for(int j=0;j<n;){
  int w=n-j>12?12:n-j;
  for(int i=0;i<m;){
   int z=m-i>4?4:m-i;
   double r[4][12]={{0}};
   for(int t=0;t<k;t++){
    double v[12];
    for(int q=0;q<w;q++)v[q]=tg_read(b+(size_t)t*n+j+q);
    for(int y=0;y<z;y++){
     double x=tg_read(a+(size_t)(i+y)*k+t);
     for(int q=0;q<w;q++)r[y][q]+=x*v[q];
    }
   }
   for(int y=0;y<z;y++)for(int q=0;q<w;q++)
    c[(size_t)(i+y)*n+j+q]=tg_narrow(r[y][q]);
   i+=z;
  }
  j+=w;
 }
}
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__) && defined(__ELF__)
/* WERR Zen 3 Milan N=0 v137a_w116hyb (MIT, 2026): v136a + SohaibAli9 W116 #55657 (MIT) 48x48x100 t48_3n+RW640, 128x16x128 blk128+c512, 15^3 a12-3072, 13^3 tile; keeps faster v136a 7^3/23^3/50^3/100^3/16x128x128 with 0B shift. */
/* WERR Zen 3 Milan N=0 v136a_g23_sg16 (MIT, 2026): v135a + SohaibAli9 #54970 (Wave 104/115, MIT) K+4 wide g23 (+3..+6% on 23^3) & sg16 fixed RW+576 (+1.8..+1.9% on 16x128x128), 0B shift on all other 10 shapes. */
/* Lexovian N=0 v135a_sg128_pk (MIT, 2026): v134a + Zen 3 L1D way-tag pk() scratch selection in sg128 (128x16x128, 0B shift on all other 11 shapes); full MIT credits below. */
/* Lexovian N=0 v134a_g48_3n (MIT, 2026): v133a + always-on double-buffered t48_3n/3s/3u (48x48x100) + fixed private slot W+640 with 0B shift on all other 11 shapes; full MIT credits below. */
/* Lexovian N=0 v133a_g23_sv3f (MIT, 2026): v132a + SohaibAli9 #51039 g23 (23^3 +1.6..+2.7%, CR-412 [2^-64,2^64) guard) + sv3 (100^3) & g15_15_15 (15^3) 64B macro-fusion fixes (0B shift on all other 9 shapes); MIT credits below. */
/* Lexovian N=0 v132a (MIT, 2026): splices KCBtheone-gemm #52044 / SohaibAli9 #39906 15x15x15 (0B shift) + #51039 Wave-60 7x7x7 onto v129b (MIT). All upstream credits below. */
/* Lexovian N=0 v129b_scaleinv (MIT): v128b_49651_63w31 with exact 0B-shift scale-invariant [2^-100,2^110) guards across all 12 shapes (incl. g23); full MIT credits below. */
/* Akemi 2026, MIT. General entry put together from public MIT entries, one source per shape, each kept where it ran fastest side by side on one Zen 3 host.
 * Base: #45860 by Lexovian (WERR N0 v118a), from #40400, from the Gen(0) waves by coroutinely, from #39906 (Wave 40) by SohaibAli9.
 * 13, 15, 23 and 63 cubed: tiles of #39009 by Violet Turner (from #34898 by SohaibAli9).
 * New here: 7x7x7 kernel (paired broadcasts, interleaved even/odd sums, order found by timing search).
 * Also new: instruction orders of 23, 45, 50 and 100 cubed, 48x48x100 and 128x16x128, found by a plateau walk with paired timings against the order they had.
 * Every author below keeps their credit; the text is shortened, the notices are complete in the entries named.
 * SohaibAli9 (Copyright (c) 2026 SohaibAli9, MIT), waves 5 to 40 and n0_general v1 to w5 on #34898: tiles searched in place on Zen 3 (order, registers, encoding), streaming of
 * complete lines, cold path in FP64; fallback of #39009 by Violet Turner; rectangle dispatch from #35540 and #34087 by isultanov and #33852 by Lexovian.
 * 7 cubed before: saatvik-viniak #35225. WAW trials and rotation after Violet Turner #34540/#34656. Compared with #34542, #34087, #31473, #34140, #30562.
 * n0_general derives from #31473 by saatvik-viniak, itself from #30463 by kamenlevi and #28123, #26336 by tcb_dna. 48x48x100: 3x24 differential-Winograd
 * tile from #30850 by karnati praveen. 50 cubed and 128x16x128 from the N = 128 kernel: #16920 and #16887 by Lexovian, #13816, #8776 and #7467 by apullin,
 * #14361, #12473 and #3541 by tcb_dna, #3119 by tugay, #2589 and #3033 by saatvik-viniak.
 * saatvik-viniak on #30463: pair-sum guards on every paired path, 23 cubed test at the tail of its tile. kamenlevi on #28123: orders of 45 and 63 cubed,
 * 23 cubed as (a+b')(a'+b) in tiles of 3 rows by 3 vectors, packing strips of 31 and 50 cubed.
 * tcb_dna, n0-shape-paths-82 on #27188 by saatvik-viniak: 63 cubed tile, row sums (as #27305 by doofzijing), 100 cubed as #27165 by karnati praveen,
 * packed block placed by the address bits of A, B and C. #26336 with changes by saatvik-viniak: 45 cubed tile, 16x128x128 with the tile of #26133 by SohaibAli9,
 * 128x16x128 with #26250 and the column sums of #26769 by isultanov, 15 cubed with the tile of #26717 by doofzijing.
 * paired-steps-shapes-42, tcb_dna, 2026-12-23: from #13816 by apullin, #16887 and #26153 by Lexovian, #24930 and #26112 by SohaibAli9, #26208 by saatvik-viniak;
 * 50 and 100 cubed: #26239 by saatvik-viniak, also in #26286 by Lexovian.
 * Copyright (c) 2026 AutoPrize & Contributors (sgemm-claude, muatfan-Najm, CubeJerry, rpinho, zianyan).
 * SPDX-License-Identifier: MIT
 * Copyright (c) 2026 tcb_dna and the AutoPrize contributors named here.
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
SOFTWARE. */
#include<immintrin.h>
#include<stdint.h>
#include<string.h>
#define Ja _mm256_shuffle_ps
#define Jb _mm256_loadu_ps
#define Jc _mm256_fmadd_ps
#define Jd _mm256_zextps128_ps256
#define Je _mm256_add_ps
#define Jf _mm256_unpacklo_ps
#define Jg _mm_loadu_ps
#define Jh _mm256_setzero_ps
#define Ji _mm256_permute2f128_ps
#define Jj _mm256_mul_ps
#define Jk _mm256_storeu_ps
#define Jl _mm256_castpd_ps
#define Jn always_inline
#define U1 _Pragma("GCC unroll 1")
#define U2 _Pragma("GCC unroll 2")
#define U3 _Pragma("GCC unroll 3")
#define U4 _Pragma("GCC unroll 4")
#define U6 _Pragma("GCC unroll 6")
#define U8 _Pragma("GCC unroll 8")
#define Fm Jc
#define Fn _mm256_fnmadd_ps
#define Lu Jb
#define La _mm256_load_ps
#define Zs Jh
#define Sa _mm256_store_ps
#define Bc _mm256_broadcast_ss
#define Lo _mm256_castps256_ps128
#define Hi _mm256_extractf128_ps
#define Zx Jd
typedef __m256 V;typedef long L;typedef signed char G;
#define AI __attribute__((Jn))static inline
#define NI __attribute__((used,noinline,noclone,no_reorder,aligned(64)))static
#define NG(n) __asm__(".p2align 12;.skip " #n);NI
#define GA const float*a,const float*b,float*c

typedef __m256i I;
#define GZ _mm256_setzero_si256()
/* The primary guard is on full inputs, before the tile starts. */
static float RW[73728]__attribute__((aligned(4096)));
/* pk: the packed block at the first (d < 0: last) of 8 places in RW whose address bits 15 to 24 (upper five xor lower five) differ from those of A, B and C; the first place if none does: tcb_dna */
static inline __attribute__((Jn))unsigned hb(const float*p){size_t x=(size_t)p>>15;return 1u<<((x^x>>5)&31);}
static inline __attribute__((Jn))float*pk(const float*a,long m,const float*b,long n,const float*c,long l,long d){unsigned h=hb(a)|hb(a+m-1)|hb(b)|hb(b+n-1)|hb(c)|hb(c+l-1);
if(m>8192)h|=hb(a+m/2);if(n>8192)h|=hb(b+n/2);if(l>8192)h|=hb(c+l/2);uintptr_t o=((uintptr_t)RW+32767)&~(uintptr_t)32767,p=d>0?o:o+229376;
_Pragma("GCC unroll 1")for(int k=0;k<8;k++,p+=4*d)if(!(h&hb((const float*)p)))return(float*)p;return(float*)o;}
#define HH(a,b)Je(Jf(a,b),_mm256_unpackhi_ps(a,b))
#define H2(a,b)Je(Ja(a,b,0x44),Ja(a,b,0xee))
#define XI1(R,a,x,K){V v[8];_Pragma("GCC unroll 8")for(int t=0;t<8;t++)v[t]=R((a)+t*(K));V p=H2(HH(v[0],v[1]),HH(v[2],v[3])),q=H2(HH(v[4],v[5]),HH(v[6],v[7]));V z_=Je(Ji(p,q,0x20),Ji(p,q,0x31));Jk(x,_mm256_xor_ps(z_,_mm256_set1_ps(-0.f)));}
#define LU Jb
static const __m256i m7_={-1,-1,-1,0xffffffff};
__asm__(".text;.p2align 12;.skip 320");
#define dT(n,s) ".macro k" #n " x,y,z\n" s "\n.endm\n"
#define dY(n,o) dT(n,o " %ymm\\x,%ymm\\y,%ymm\\z")
#define dM(n,o,r) dT(n,o " " kE "(%" r "),%ymm\\x")
#define dS(n,o,r) dT(n,o " %ymm\\x," kE "(%" r ")")
#define kE "(\\y*64+\\z)*4-7680"
#define kF "\\z*32-7680"
__asm__(".text\n.altmacro\n.Li=0\n.irpc c,0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_.\n.Lk\\c=.Li\n.Li=.Li+1\n.endr\n"
dT(18,"vblendps $240,%ymm\\x,%ymm\\y,%ymm\\z")dT(21,"vblendps $204,%ymm\\x,%ymm\\y,%ymm\\z")dT(22,"vshufps $78,%ymm\\x,%ymm\\y,%ymm\\z")dY(0,"vfmadd231ps")dY(1,"vaddps")dY(2,"vmulps")dT(3,"vxorps %xmm\\x,%xmm\\y,%xmm\\z")dT(4,"vshufps $221,%ymm\\x,%ymm\\y,%ymm\\z")dT(5,"vshufps $136,%ymm\\x,%ymm\\y,%ymm\\z")dT(6,"vextractf128 $1,%ymm\\x,%xmm\\y")dT(7,"vzeroupper")dT(8,"vmovaps %ymm\\x,%ymm\\y")dY(9,"vfnmadd231ps")dT(10,".if wide;vblendps $240,%ymm\\x,%ymm\\y,%ymm\\z;.else;vunpcklps %ymm\\x,%ymm\\y,%ymm\\z;.endif")dT(11,".if wide;vperm2f128 $33,%ymm\\x,%ymm\\y,%ymm\\z;.else;vunpckhps %ymm\\x,%ymm\\y,%ymm\\z;.endif")dT(12,"vaddps %xmm\\x,%xmm\\y,%xmm\\z")dY(13,"{vex3} vaddps")dY(14,"vsubps")dT(15,"vshufps $177,%ymm\\x,%ymm\\y,%ymm\\z")dT(16,"vshufps $68,%ymm\\x,%ymm\\y,%ymm\\z")dT(17,"vshufps $238,%ymm\\x,%ymm\\y,%ymm\\z")dY(19,"{vex3} vmulps")dY(20,"{vex3} vsubps")dT(23,"vpblendd $85,%ymm\\x,%ymm\\y,%ymm\\z")dM(24,"vbroadcastss","rdi")dM(25,"vmovups","rsi")dM(26,"vmovaps","rax")dM(27,"vbroadcastss","rdx")dM(28,"vbroadcastss","r10")dM(29,"vbroadcastss","r11")dT(30,".if tf==1;vmovntps %ymm\\x," kE "(%rdx);.else;vmovups %ymm\\x," kE "(%rdx);.endif")dS(31,"vmovaps","rcx")dM(32,"vbroadcastss","rax")dM(33,"vmovaps","rcx")dM(34,"vmovaps","rsi")dS(35,"vmovaps","r8")dM(36,"vbroadcastss","r8")dM(37,"vbroadcastss","rcx")dS(38,"vmovaps","rax")dT(39,".if (ta==2||ta==4)&&((" kE ")&511)==96;vmovups " kE "-512(%r8),%ymm\\x;.else;vmovups " kE "(%r8),%ymm\\x;.endif")dT(40,".if (ta==2||ta==4)&&((" kE ")&511)==96;vmovups %ymm\\x," kE "-512(%rsi);.elseif (ta==2&&((" kE ")&511)==64)||((ta==3||ta==4)&&(!ph3||(((" kE ")&511)==0||((" kE ")&511)==96)));vmovups %ymm\\x," kE "(%rsi);.elseif ta;vmovntps %ymm\\x," kE "(%rsi);.else;vmovups %ymm\\x," kE "(%rsi);.endif")dM(41,"vmovups","rdi")dM(42,"vbroadcastsd","rdi")dM(44,"vmovaps","r11")dM(46,"vmovups","r9")dM(47,"vmovups","rcx")dM(48,"vmovups","r11")dS(49,"vmovntps","rdx")dT(50,"vmovups %xmm\\x," kE "(%rdx)")dT(51,"vmovups %xmm\\x," kE "(%rcx)")dT(52,"vaddps " kE "(%rcx),%ymm\\x,%ymm\\x")dM(53,"{disp32} vbroadcastsd","rdi")dM(54,"vmovups","rax")dS(55,"vmovups","rcx")dM(58,"{disp32} vmovups","rsi")dM(59,"{vex3} vmovups","rsi")dM(60,"{disp32} vbroadcastss","rdi")dT(61,"vaddps " kF "(%rcx),%ymm\\x,%ymm\\y")dT(62,"vfnmadd231ps " kF "(%rcx),%ymm\\x,%ymm\\y")dM(43,"vmovups","rsi,%r8,1")dM(45,"vbroadcastss","r9")dS(56,"vmovups","rdx,%r8,1")dS(57,"vmovaps","r11")dT(63,"vfnmadd231ps " kF "(%r8),%ymm\\x,%ymm\\y")
"wide=0;tf=0;ta=0;ph3=0;bm=0;.macro p8 o;prefetcht0 \\o(%r8);.endm;.macro jn l;.byte 15,133;.long \\l-.-4;.endm;.macro kK o,x,y,z\nk\\o \\x,\\y,\\z\n.endm\n.macro kQ s\n.Ln=0\n.irpc c,\\s\n.if .Ln==0\n.Lo=.Lk\\c\n.elseif .Ln==1\n.Lx=.Lk\\c\n.elseif .Ln==2\n.Ly=.Lk\\c\n.if .Lo<24\nkK %.Lo,%(.Lx-.Lx/16*16),%(.Lx/16+(.Ly-.Ly/4*4)*4),%(.Ly/4)\n.Ln=3\n.endif\n.elseif .Lo<61\nkK %.Lo,%.Lx,%.Ly,%.Lk\\c\n.else\nkK %.Lo,%(.Lx-.Lx/16*16),%(.Lx/16+(.Ly-.Ly/4*4)*4),%(.Ly/4+.Lk\\c*16)\n.endif\n.Ln=(.Ln+1)&3\n.endr\n.endm\n"
);
__asm__(".text\n.altmacro;.macro a12 o;.p2align 12;.skip \\o;.endm;.noaltmacro\n");
typedef void PF(const float*,const float*,float*,float*,L,float*);extern PF w50,f128,f128n,f128s;extern void f5(const float*,float*,float*,V*);
#define J2(a,b)_mm256_insertf128_ps(_mm256_castps128_ps256(a),b,1)
__asm__("a12 832");
#define HP(q)_mm_loadh_pi(_mm_castpd_ps(_mm_load_sd((const double*)(r+(q)))),(const __m64*)(r+(q)+50))
NI void g50_50_50(GA){float*P=(RW+(((L)c+960&4032)>>2));V*D=(V*)(P+256);const float*r=b+48;
U6 for(int k=0;k<6;k++,r+=400){V l=J2(HP(0),HP(200)),h=J2(HP(100),HP(300));D[2*k]=Ja(l,h,0x88);D[2*k+1]=Ja(l,h,0xdd);}
D[12]=Jl(_mm256_permute4x64_pd(_mm256_castps_pd(Zx(HP(0))),0x50));D[13]=_mm256_castsi256_ps(_mm256_setr_epi32(0,0,2,2,1,1,3,3));
f5(a,P+512,c+48,D);_mm_storeu_ps(P+562,_mm_setzero_ps());U3 for(int j=0;j<48;j+=16)w50(a,b+j,c+j,P+1040,32,P+512);}
__asm__(".p2align 12\n");
static __attribute__((used)) float W[6528]__attribute__((aligned(4096)));

extern PF w31;
#define HB(a,b)Je(Ja(a,b,0x4e),_mm256_blend_ps(a,b,0xcc))
AI void x31(const float*a,float*x){V v[4],p,q;U4 for(int t=0;t<4;t++,a+=31){V m=Jj(LU(a),LU(a+16)),n=Jj(LU(a+124),LU(a+140));v[t]=Je(Ji(m,n,0x21),_mm256_blend_ps(m,n,0xf0));}
p=HB(v[0],v[1]);q=HB(v[2],v[3]);Jk(x,_mm256_xor_ps(Je(Ja(p,q,0x88),Ja(p,q,0xdd)),_mm256_set1_ps(-0.f)));}
NG(512) void g31_31_31(GA){float*w=W+(((L)c+3520&4032)>>2),*x=w+1088;x31(a,x);x31(a+248,x+8);x31(a+496,x+16);x31(a+713,x+23);_mm_storeu_ps(x+31,_mm_setzero_ps());
w31(a,b,c,w,32,x);w31(a,b+16,c+16,w,28,x);}
extern void t63x(const float*a,const float*bp,float*c,const float*eta,const float*xi,long n);extern void sw63(const float*a,const float*b,float*c,float*eta,float*d);
AI V rq63(const float*a){return Fm(LU(a),LU(a+15),Jj(_mm256_and_ps(LU(a+8),_mm256_castsi256_ps(m7_)),LU(a+23)));}
NG(2304) void d51d63_63_63(GA){float*P=pk(a,3969,b,3969,c,3969,-8192);for(L i=3;i<63;i+=8){if(i>55)i=55;XI1(rq63,a+i*63,P+64+i,63)}
_mm_storeu_ps(P+127,_mm_setzero_ps());float*e=P+224;U4 for(L j=0;j<63;j+=16,e+=16){if(j>47)j=47;sw63(a,b+j,c+j,e,P+1040);t63x(a+189,P+1040,c+189+j,e,P+64+3,15);}}
void g23(GA);
void g15_15_15(GA);
void g13_13_13(GA);
extern void t45x(const float*a,const float*bp,float*c,const float*eta,const float*xi,long n);
extern void sw45(const float*a,const float*b,float*c,float*eta,float*d);
/* 45 cubed. Rows 0..4: one packing strip that also forms the column sums; rows 5..44: one rolling tile of 4x16. The split 5 rows + 10 tiles is that of #26240/#26291 by tcb_dna (MIT). Group g of the packed B holds the steps g, g+11, g+22, g+33 of B (pairs (k,k+11)). */
/* -sum a[k]*a[k+11], k<11 */
static const __m128i m3_={-1,0xffffffff};
AI V rq45(const float*a){return Jc(Jd(Jg(a+8)),Jd(_mm_and_ps(Jg(a+19),_mm_castsi128_ps(m3_))),Jj(LU(a),LU(a+11)));}
NG(2048) void d51d45_45_45(GA){float*P=(RW+(((L)c+2880&4032)>>2));float e[16]__attribute__((aligned(64)));for(int i=5;i<45;i+=8)XI1(rq45,a+i*45,P+64+i,45)
_mm_storeu_ps(P+109,_mm_setzero_ps());U3 for(int j=0;j<45;j+=16){if(j>29)j=29;sw45(a,b+j,c+j,e,P+1040);t45x(a+225,P+1040,c+225+j,e,P+64+5,10);}}
/* the rolling tile and the packing strip of 45 cubed, generated gas; here at the end so that no other code moves */
__asm__(".altmacro\n");
__asm__(
".text 1;a12 2720\na12 3392\nt63x:\npushq %rbx\naddq $128,%rdi\nleaq 252(%rdi),%r10\nleaq 504(%rdi),%r11\nleaq 756(%rdi),%rax\nkQ l8U0l9U8aAU01A21Q6aAU11AA1QEaAU21AI1QMaAU31AQ1QU\n.p2align 5\n1:\nkQ P8UuPDV0S9T_TAT_PCV8OFT_0AI0V70F209A0PFPEUm0QNOFTW1_hWBT_0RVP9VOODTl0BQ1PZ1StPBVG1x.0u7SFTlS8TW0j21yt1Eg0jAPDVW1BY1vhPFVe0AET8UE0uN0OJW8UE0OR0uVS8UEOAUE0Q30w70uF0OBTATl1fs1iYTFTW1_h1x.0zNWDTlWFTW0eI1Pd1ShO8T.PCVu1xl1_t0QR0vUS9T.TAT.PBW8PDW0083PEVm0O709B0PF0AJ0QNOFTX1_hW8T.0OVP9WOODTm08R1PZ1RtPCWG1y.0u7SFTmS8TX0j21xt1Eg0jAPDWW1CY1vhPFWe0AET8UF0uN0OJW8UF0OR0uVS8UFOAUF0Q30w70uF0OBTATm1fs1hYTFTX1_h1y.0zNWFTXWDTm0eI1Pd1RhO8U0PDX01_l1yp0wQ09VS9U0TAU0PCX8PBWuPEWm0vA0u20O70PF0wI0QNOFTY1_hW8U00OVP9XOODTn0uQ1PZ1StPBXG1x.0u7SFTnS8TY0j21yt1Eg0jAPDXW1BY1vhPFXe0AET8UG0uN0OJW8UG0OR0uVS8UGOAUG0Q30w70uF0OBTATn1fs1iYTFTY1_h1x.0zNWFTYWDTn0eI1Pd1ShP8XuPDY01_p1xl0AR0vUS9U1TAU1PCY8OFU1PEXm0V70F209A0PF0AI0QNOFTZ1_hWBU10RVP9YOODTo0BQ1PZ1StPBYG1x.0u7SFToS8TZ0j21yt1Eg0jAPDYW1BY1vhPFYe0AET8UH0uN0OJW8UH0OR0uVS8UHOAUH0Q30w70uF0OBTATo1fs1iYTFTZ1_h1x.0zNWFTZWDTo0eI1Pd1ShP8YuPDZ01_p1xl0AR0vUS9U2TAU2PCZ8OFU2PEYm0V70PF0AI0F209A0QNOFTa1_hWBU20RVP9ZOODTp0BQ1PZ1StPBZG1x.0u7SFTpS8Ta0j21yt1Eg0jAPDZW1BY1vhPFZe0AET8UI0uN0OJW8UI0OR0uVS8UIOAUI0Q30w70uF0OBTATp1iY1fsTFTa1_h1x.0zNWFTaWDTp0eI1Pd1ShP8Zu1xl1_pPDa00AR0vUS9U3TAU3PCa8OFU3PEZm0V70F20QN0PF09A0AIOFTb1_hWBU30RVP9aOODTq0BQ1PZ1StPBaG1x.0u7SFTqS8Tb0j21yt1Eg0jAPDaW1BY1vhPFae0AET8UJ0uN0OJW8UJ0OR0uVS8UJOAUJ0Q30w70uF0OBTATq1fs1iYTFTb1_h1x.0zNWFTbWDTq0eI1Pd1ShP8auPDb01_p1xl0AR0vUS9U4TAU4PCb8PEamOFU40V70F209A0PF0AI0QNOFTc1_hWBU40RVP9bOODTr0BQ1PZ1StPBbG1x.0u7SFTrS8Tc0j21yt1Eg0jAPDbW1BY1vhPFbe0AET8UK0uN0OJW8UK0OR0uVS8UKOAUK0Q30w70uF0OBTATr1fs1iYTFTc1_h1x.0zNWFTcWDTr0eI1Pd1ShP8buPDc01_p1xl0AR0vUS9U5TAU5PCc8OFU5PEbm0V70F209A0PF0AI0QNOFTd1_hWBU50RVP9cOODTs0BQ1PZ1StPBcG1x.0u7SFTsS8Td0j21yt1Eg0jAPAce1BY1vtPFcW0DET8UL0eM0uJW8UL0uR0eUS8ULODUL0z30j60eE0uBTATs1fs1iYTFTd1_h1x.0zNWFTdWDTs0eI1PdP8d0PAcu1Sp1_t1xl0SR0vUS9U6TBU6OFTeOCU60i20C6PEcm0fA09E0hI0BMPCd81_dWBU60BUP8dOODTt0hQPBdG1Sh1Ot1x.0z7SFTtSDTe0Q21yd1Uh0fAP9dW1Rh1utPFde0jETAUM0wN0QIWAUM0QQ0wVSAUMODUM0T20z70wF0QATATt1es1icTFTe1_h1x.0zNWFTeWDTt0fI1Od1Sh1_pP8duPDe01xl0AR0vUS9U7TAU7PCe8OFU7PEdm0V70F20AI0PF09A0QNOFTf1_hWBU70RVP9eOODTu0BQ1PZ1StPBeG1x.0u7SFTuS8Tf0j21yt1Eg0jAPDeW1BY1vhPFee0AET8UN0uN0OJW8UN0OR0uVS8UNOAUN0Q30w70uF0OBTATu1fs1iYTFTf1_h1x.0zNWFTfWDTu0eI1Pd1Sh1_pP8euPDf01xl0AR0vUS9U8TAU8PCf8PEemOFU80V70F209A0PF0AI0QNOFTg1_hWBU80RVP9fOODTv0BQ1PZ1StPBfG1x.0u7SFTvS8Tg0j21yt1Eg0jAPDfW1BY1vhPFfe0AET8UO0uN0OJW8UO0uV0ORS8UOOAUO0Q30w70uF0OBTATv1iY1fsTFTg1_h1x.0zNWFTgWDTv0eI1Pd1ShP8fuPDg01_p1xl0AR0vUS9U9TAU9PCg8OFU9PEfm0V70F209A0PF0AI0QNOFTh1_hWBU90RVP9gOODTw0BQ1PZ1StPBgG1x.0u7SFTwS8Th0j21yt1Eg0jAPDgW1BY1vhPFge0AET8UP0uN0OJW8UP0OR0uVS8UPOAUP0Q30w70uF0OBTATw1fs1iYTFTh1_h1x.0zNWFThWDTw0eI1Pd1ShPDh01_pP8gu1xl0AR0vUS9UATAUAPCh8OFUAPEgm0V70F209A0PF0AI0QNOFTi1_hWBUA0RVP9hOODTx0BQ1PZ1StPBhG1x.0u7SFTxS8Ti0j21Eg1yt0jAPDhW1BY1vhPFhe0AET8UQ0uN0OJW8UQ0OR0uVS8UQOAUQ0Q30w70uF0OBTATx1fs1iYTFTi1_h1x.0zNWFTiWDTx0eI1Pd1ShP8huPDi01_p1xl0AR0vUS9UBTAUBPCi8OFUBPEhm0V70F209A0PF0AI0QNOFTjWBUB1_h0RVP9iOODTy0BQ1PZ1StPBiG1x.0u7SFTyS8Tj0j21yt1Eg0jAPDiW1BY1vhPFie0AET8UR0uN0OJW8UR0OR0uVS8UROAUR0Q30w70uF0OBTATy1fs1iYTFTj1_h1x.0zNWFTjWDTy0eI1Pd1ShP8iuPDj01_p1xl0AR0vUS9UCTAUCPCj8OFUCPEim0V70F209A0PF0AI0QNOFTk1_hWBUC0RVP9jOODTz0BQ1PZ1StPBjG1x.0u7S8TkSFTz0j21yt1Eg0jAPDjW1BY1vhPFje0AET8USWAUS0OJ0uN0QR0wVS8USOAUS0Q30w70uF0OBTATz1iY1fsTFTk1_h1x.0zNWFTkWDTz1Sp0eI1PdP8juPDk01_h1xl0iQ0vUS9UDTAUDOFUD0V70F209A0PFT9UT0AI0QNWBUD0RV0BQPDkWPFkeSEUU0vN0PJW8UT0OR0uVS8UTa9U7OAUT0uF0w70Q3PAl0TCUU0OBPFl80kAOBUU0x7U1U80iIW8UU0yNU5W60eQlCU8U6WzU2U.0_FaDU50h2aAU41A7aEU6lBU01zAU4V_0uVU0U01vQ1_IU7X51EN1w2U3V71DF19V\naddq $1008,%rdi\naddq $1008,%r10\naddq $1008,%r11\naddq $1008,%rax\naddq $1008,%rdx\naddq $16,%r8\ndecq %r9\njne 1b\npopq %rbx\nkQ 700\nretq\n.text 0\n");
__asm__(".altmacro\na12 3392\n.type t45x,@function\nt45x:\npushq %rbx\naddq $128,%rdi\nleaq 180(%rdi),%r10\nleaq 540(%rdi),%rax\nkQ aCU0l7U0aEU1l9U8\nleaq 360(%rdi),%r11\nkQ 1UE173aFU31dBaAU21S61dI1QMD.P1VU\n.p2align 6\n1:\nkQ P8UmPDUu\nmovl $4,%ebx\n.p2align 5\n2:\nkQ OBTsTFTsPAV0SETsPCV80w60R30UB0kEWBTs0RR0lM0VJ0hUOETWPBVG1edODTh1hxPAVO1S.1Qt0j70V2SDTW1OdSETh1g.1ix0UA1RdPDVW0VEP9VeTEU10UJ0UMWEU10UU0URSEU1OFU10V30V60UE0UBTETW1ht1EcTFTh1wx1y.0VI0UNWEThW9TW1O_1itP8VuPCVm0zR1g.1Rc0VUS9TtTETtPAW0OBTtPDW80B20h60fE0OAWBTt0EI0kM0uQ0hUOBTXPFWGOETiPAWO1yY1jd092S8TX1Cc1.k1gx0h7SETi1jl0RA1FkP8WWP9We1gx0_ETBU2WEU20RM0uI0EQ0UUSBU2OEU20E20U60BA0RETETXT8Ti1Dc1il1AY1lx\naddq $8,%rdi\nkQ 0vI0eNW8TiW9TX1Dk1So0BR1AY1Vk0uUPDWu\naddq $8,%r10\naddq $8,%r11\naddq $8,%rax\nkQ P8Wm\naddq $512,%rsi\ndecl %ebx\n.byte 15\n.byte 133\n.long 2b-.-4\nkQ SBTsTETsPAV0OFTsP9V80z30l60kM0UJ0RBWCTs0iU0SROETW0hEPBVG1epOFThwAVO1Vs0D3SCTW1Cs1hx1w.0l7SETh1f.0VB1B.1gxPDVWPCVe0_FTEU10EN0UJWFU10VR0yVSEU1OFU10F70UB0EFTETWTCTh0V31A.1_s0VNWDTh19.1epWETW1eZ1Pd1hl09Q0FJ1QxPCVux8Vm0_USFTtTETtPAW0OBTtx9W80B30h60kM0EJWBTt0BR0hUOETX0lE0FB1epPDWGOFTi1vlPAWO0B3SCTX18l1w.1jx0l7SETi1f.0.A1D.wCWWPBWe1gx0_FTFU20.M0yJWEU20ER0hVSFU2OEU20E30_60FB0.ETETiTCTXDg.1Dl0.MWBTi1f.18xWCTX1vc18Z1Dp09Q0lJP8WmPDWu1wc09VSCTuTETuPFX0OBTuPAX80R30x70yF0_N0UJ0SBW9Tu0vVOBTY1uo0PRwEXGODTj1Q.P9XO0F3SCTY18.1_k1Pt0R7SBTj1ws0zB1EtPCXWPFXe1vk0RFWBU3TDU30DJ0zNODU30BR0xVSBU30D30z70xFTDTjTFTY0BB1_p1Pl0BNWCTj1ulWFTY1Qt1ig1_xDuZ0AQ0RJD9hO8U40gVP9Y0SAU4TFU40fAwDY8lCU80O7U1U80QFU2Uj0VNaBU4WEU4lAU00vJ0fR0UVU6W7aFU5U7WFU4VQ0O2a1U7a9U6U5VY11V1lA1fI\naddq $688,%rdi\nkQ 19N1XQU0U0\naddq $688,%r10\naddq $688,%r11\nkQ 1h2\naddq $688,%rax\nkQ U3Ur\naddq $-2048,%rsi\nkQ 1B7\naddq $720,%rdx\naddq $16,%r8\ndecq %r9\nkQ 1FF\n.byte 15\n.byte 133\n.long 1b-.-4\npopq %rbx\nkQ 700\nretq\na12 1600\n.type sw45,@function\nsw45:\nadd $360,%rsi\nadd $8,%rdi\nkQ 3003H43Y83pC34H3LL3cP3tT38Y3Pc3gg3xk\nmov $11,%eax\n.p2align 5\n0:\nkQ PCScPDSkZCV8OET_ZDVOOFUh0j7Jix1E00VF2yx1YBOFVO0zN0yJOFWoyEW50jV0zd0iR2yxPCaLPDaTOFVZ1EY0zNOEU90j70i3OEUs0iB0jFyEWz0FJOFWG0iZ0FR0zV2j.1Vc.zkF.icFZCUmPEiCOCV1ZDVGPFi4ZFUuODUK0U72Vt0EF0FB1G3ODVk0VJ0UNOCWR0FR2itDNVOCX8ZEV02FtJi.1VcPCpxZCVePEpp1DYZEVW\nadd $180,%rsi\nkQ yFUVODVv0y70_3OFVC0UJ0SN0yF0lByDXJOFWc0yV2l.1sR\nadd $4,%rdi\nadd $256,%r8\nkQ 0Sd0UZ\ndec %eax\njn 0b\nkQ xCpptBU8xDpxOFUVyEVC0F32zl1RyO1VvZDV8ZCV001J2Hl1RL0iBOBWcU2UjU0U02yA0zUO1XJ01ZtAU01c00TaU4VQ2jlU7WFUFU8U0W71xCU8WqU9WyU3UrU5VY\nret\na12 672\n.type sw63,@function\nsw63:\nkQ 3003H43Y83pC34H3LL3gg3xk\nmov $15,%eax\n.p2align 5\n0:\nkQ O8U0PDU8P6U0PCivO7U.Z6V80s9ZDVO0NF0620D6PFxgOEV_P8inO9UFO7WDZCVG0jN0cJZ8Um0S6P6xYODVE0SF0OBODUU0yL0uH.ecF0V7OEVjO7WS0O2.ykFO8VT0.L0j10FE\nvmovups 11624(%rsi),%ymm9\nkQ 06AZ6UuZFV0ODWi\nvmovups 11592(%rsi),%ymm12\nkQ Z9Ve0iBZCVWyFUk\nadd $252,%rsi\nkQ 0v7\nadd $4,%rdi\nadd $256,%r8\ndec %eax\nkQ 0sH0PN0fF0SJ0y3\njn 0b\nkQ w7xY\n{disp32} vmovups 11592(%rsi),%ymm12\nvmovups 11844(%rsi),%ymm13\nkQ O8VTOFVjZ7Uuw6xgOEUUO9Uk07AZ6V00c7VBU8OBWS0d30sM0FB\nvmovups 11624(%rsi),%ymm14\nkQ 0_F093\nvmovups 11876(%rsi),%ymm15\nkQ 06EO8WiZFW8O6Ul0U6ZEVe0CIZCVW0xHO9WjOCVk0s70VMVAU00M30eN0FF0PJU4V_0DBU5W6U0U0U1U8ZDW0U3V7U2U.\nret\na12 3040\n.type g23,@function\nwide=1;g23:\nleal 2560(%rdx),%eax;and $4032,%eax;lea W+256(%rip),%r9;kQ O8U1;add %rax,%r9;kQ P5UV;mov $60,%r8d;kQ O3UN;lea 128(%r9),%rcx;mov %r9,%r11;kQ P0U0O2U0P1UNV5UWO4UOP6UkP9U8V1UOfBVSV9U8hCU0f7U021sAxz25f25wBxTJ2l2tN0WqV0U02K4P7Us0m40veh0UNV0Ue23.0fu08iVCUGO8UPh3Uk04y07g0uyO2U2P0VDO9UQfCUN0GgV7Uu0du066f7VpV3V0B7JA7Zy7U3V0VG0mv24ow4V5V6Umf0Uk0Yrh6V50M_0qr0oif3WA0sj0K65S9P9VSV6VOB3WO7U54SPV9VWP5VpA3mV4V82C23LDO4U41YXV5Vu_rCF_v0Fh6VSO2UR0aj0f40rryCUS057P5Va0be0cy09r05vV5Vef9WXh2Vpw4Vx02.04h0ojfCV50qvA9VB9dPCWA2NU30a_L6F47K_yOFV2W857S3c1_KIF_68FV6Vm1NLO7UTP6WIV6WOV4W0O4U6_2KF0sfh2WA02j0CrV2WW_2WF0oz3p8_MUF06v;vshufps $136,%ymm5,%ymm8,%ymm4;kQ VCWGEaO;vshufps $221,%ymm5,%ymm8,%ymm2;kQ 0y5w4WXh5WXP8WfO7UU_OgF_qaFEYnv9TmO2U70rzV8Wm0q50eu0uff8WuO6U9v3Te_5iFf7YKA7c;vmovups %ymm12,0(%r9);kQ B7E02rP7XNfCYhO8UWJvCv0Tuf9XFBS20bi07gASAP9XFPCXkV7XW0dvV4We096h4XF04_0frV5WuO7UXh8WuO5UV0ajV8XG22OO2U8O0UAV4XeP4X0V9XO0KfP9Wu05_0eih8Xc0yf0P50fqV9X0V4X808i5sK4sC0Cuf6Xc0aux9Xcf2Z21rGBYDP5Xz0uz0N6VCXuO7UY09qOCUBP0Y5V9Xmf9XzV5Y8AY90r52o8f6ZPBME00xV8Y0V0YG0mfh8Xz05th0YKV8YO08lP5YKAMcV0Ymx6YSOCUC0uz0Sr2JUh8Yh4dCO9UZ5d80G_1oS06xO2Ua00lV5YWP3Yh0ffV3YuP0ZX0P53Po;vshufps $136,%ymm7,%ymm4,%ymm9;kQ P5ZAV6YeE9R;vshufps $221,%ymm7,%ymm4,%ymm9;kQ OCUDh4Z2V8Z8P7Z20ey08lP8YpEfPV8Z0y9UF0ee0yq08x0Z4O8Ub0760GwOCUcV7ZGf2ZPP3ZP00h\n{vex3} vmovups %ymm6,32(%r9);kQ O6UE04_V0Zm0y405gf0bCf8Zm0drV3Zef7ar0bvV5ZO0JsB0MBdCAd80ajh7ZP0NkP6ZuO9UdV4ZW2ZGA0YJ5Ah5a7V6a8O3Ue0MgV5ae52142HV7Zux8aFP2Zm07.h7ZmOCUG06x0ueO6UH0bj0I60iq101V2a0h4aUO2Uf07l0ayPCa70vz0JzV7aGP5aU0evV4b0w7ac0y40b4O9UIf3a7V8aWV5am0ir0Kkf4bZ0LsAqWf6aUBqKVCaO0ofO2UKf4bwAaDBan2OHP6bKO5Uhh8bC0cu0OzV8bm0Mf2yC0Nw53nO9UJ0eiP8ar43DP4bCV6beV7auV4bWP6az0K50aq13NV8b8O7Ugh2ar0u50ozO4Ui0IkP3c20MwOCUMV3cO0Osh8bZ3Ya0dfP7bhV6bGO6ULV2bO;vshufps $221,%ymm5,%ymm0,%ymm2;vshufps $136,%ymm5,%ymm0,%ymm0;kQ w5bZV5bu0K50brh5bw07f0dv0ej08zO6UjEGI0bzP0bw03x00t0seE2b064UEU805lUDU0;add $184,%rdi;kQ uBU0V5cW\n{vex3} vmovups %ymm9,60(%r9);kQ U1UNuFUNUAUV;add $184,%rdx;kQ V0cG;mov $7,%eax;kQ V8c8;add $8,%r9;kQ V7c0\n.p2align 6\n0:\n"
"kQ l1XGi3Tul5X8j4U0j6U1OFU8j2U2i7TelAX01qXi9Tm1Ko0rp1oq1su1sjO0UV0wZ1oT1qC0Ai1MI1fOl2XeO9Us0VC05G01u0QUO0U9lFXO0HslAXW0FW0Am02Cy1UtO0UW0VS02u0ml0Iq0AGlFXmy2UX0XQ0LQl1Y0l0XulAVWO9UAO5U00Go0Xu0PC0VYO9Uu02G0ol0GQl2Ve0VUl0VmOFU40Hs1bazV4F0PmzV0F1Gb1bM0LWO1UNO5URqFUG0vF1Xczr3F0vlzL6FzL9F1Gy0Vv1IKO1Uo0LIzn3FzH9FO9Uk1fg1IAq1U80wV0IOyAUYlFYOO2UB1Gc0lwl1YGl0Y80Prl9Ym0QGO5Uv0rt0WkOAUC02W0QE0HP0GT0Xm0lCl0YWOFUwl5Yel1YuO2UZ0Wi0vt0mV0WY0ful0Z00boO9UD0rROAUalFZW0IHl2Z8l5ZG0fC0HY0Yw0GoO9Ux0WI0XklAZO0PSO1UE0Is0GQO2Uy0LWO0Ub0Qm05iO9U10YQ0AG0VC0bSOAU5l5VuzQCF0Fu0lq1L2l2W0lFW80GW1V2zQGFqAUe0WE1I2OAUO0GmO9USz9CF1b601iz9GF1Y6q9Ue1lg0fwO9UpOAUl01G1b2zPGF1YM1wBzfEFOFU.0HPzPKF0Xql5ZeO9UF0LYl1Zu0AS0HEl2ZmO0Uc0Io0GjOAUz02G0YQ0Xs01ul9a8O2Udl0aGl1a00bUO5UG0fGOAU_0Pn0Xi0GD0HX0fQ0Wul2aW0Wsl5aOl9ae0XUO1UeOAUHl0WG0bY0fE0Li0vt0gm0Hwl9b0lAam0XGO1V00oR0rVl2auO5UI0QX0In0PDO5UfOFU60Qj0IH0QSOAU20Pq0Lw1WMzVQF0LY0IOl1WOl9WWzlWF1fM1XgqFUu0wpOAUP1W_0bCO5UTzbOF0li1XAzrVF0oJ1fAOFUmzbYF1n7O5Uq0YwzbSF1vh0XOzbOF1md0IUO9UJl0b8lFbGzLWF0Xsy1Ug0vp0GYl2bml5bO0Lu0LE0Gi0VGO9V10Lsl1beOAV2l5bW0Ys0VQ0GUlFc8O0UKO9Uh0Gm05W0bU0Lk0WCO5ULO0U30XQlAc00rF0HI0Iw0Qnl1bul2Wmy9Ui0QI0HXO5V30Vw0Hk0QP0LSO9U7lAWe1W60VrzvdFl5Wu0nZ1W4zvhF0npO1UU;vaddps 0x160(%rcx),%ymm9,%ymm15;kQ 150zHcF0mFO0UQ1W_0VkznhF12aD50q1VO0Gu0VIO1Un1I8O0UrzmhF1Lal5cG0oRzWaF1X_zGiF0Pql9cOl0cWO1UM0LW0PmU8U00GCOAV4O8Uj0lS0QQ05k09IUCU8u3U00QTUBUNU4UV0Ws00wuEUNU7UkU6UsuDUk;wide=0;add $276,%rdi;add $276,%rdx;add $12,%r9;dec %eax;jne 0b;vzeroupper;ret\nwide=0\na12 2560\n.type w31,@function\nw31:;mov %r9,%r11;kQ O0U8P1XuO2Udj3U0V1W0j4U1h5U0O6V6j7U2842h9XuPAbm8p201C873hDbm0XT0fn3..9L.V9W809iO6UGO0U00XGV5U81D41A00fWP9U01b91fP0WD0XiVAV0O0UVO6Ul1b51D8VDV81A00IWO2VEV9U01fv3kR9fQ1f40WJO9UeO0U_PEYs1Dq1A0hAYN0GS1b0P1YNV1WGh5Ys0DmO2U9ODV70XC0HIVAWO0Qph0cF0HV0QYO1UfODUAV5WeO9V80UF0giP2UVOAUH0LW0Ll0UGPDcF0Lo0UUh1UVVEWW1XM1YcOEU1VDVG1jh1Wx0Uj0QEO5Um1HvV0VO91yO9UW1Gg0gZ1ILOAVF1TwO9V9V1UO1X69IR0UHO5U.1Gvh0ZLV2UG0Go1LtP5ZL1YAhAfe0Um0jSO1UB0LChEU_ODUgV5Wm0Gi0GZO2UOV0Wu0LJO1VM0LUP0U_0Qm0giVAX8PDfe0jCO5UtO2U2h9ck9U_0TH0QX0TSVDX0P5ckO1UI1feVEUe1Gq1U40Qi1b4OAUXO2Un0HF9GP1b6V5VW1Wq1k81fg0gWh2g7V0UWPAg7V9Ve0HJO1VG1Xt1GuO0V01Gc150O5VNO1UuV2XO0WV0IWO0UP0Pp0InOEVOh9VT0AC02i0QTPDgcP0VTVAXGO2Uvh5gc0jV0QG0jG0bWO2UQ0bpV5XeO1UJhAdD1PuVDXW0jCPDdD0biO5U39f_1G89GR1Q51TLV9Uu0Xl0bCO1UY1QuO2Uo1fK1W80UXO5VHV0UmOEV1VAVu1gh1G11jx1Pb0ESO5VPO0Uw1Tuh1h5V1Xu0Qo0kGP9h5OAVAO2URV9XmhEZq09G0PT0XiVDVmPDZq01Wh0Vy0fCP9di0HnO2Uhh1di0jUO5UC9GyVDa00TDV0Y80jG0UjODU4O5UK0ko0kW1HhVEa81G9OEUZ1Pt0giP2Vy1If1fN0jEODUp1Xh1IxDGtV9Z00QZ9IQV2Y0OAV2ODVI1G31IB1fs0jS0bJ1XcPDaJh2aJVDaGOAUDO5UiV2aOOEUE09mh9aoV1Z8O0VB0Ykh1WR02m0DSP0ao0fl0jEPAWR0IXh2eBV9ae0THODUjO5UL0GJV0aW0PZODVC0WFPEeB0PpVAYG1Hb1QL0GVO0U51Eq1209Xy9gRV1YO0GkO0Ua0TDO9Uq1QsVEZG1EK1Hc1200GYO0VD0LJO9V3O5VJhDbHV2ZO1IA1Qf1HL1U6h9haPEbH0XUO1USOAUk0jY0kIOAUF0InVEam0jk0kEh2Ww0DmVDauPAWw0PiV9b80ESP5haODUxO0VQOEU60LC0LJ09m05S0PZh1egP9egV5b0O0UM1Xt9Iy1fN12u0jlODUb1Px1A005C9QQO0Ur1HN1AqV2YeV9ZW0UJhDi312uO0VK1280bZO5UTV1ZeOEV41A01X71fdhEXP0Xm09SVAYWP1iY0TjVDbOO2VR0jmP9i30PDO0Uy0DW09GOAUNO5VSV9bG0fSP0XPh2iYO9Uz0IY0In1ks0HI0HTO9UUV2be0HE1WMV1bW0IkPAf9V0YmO1U7h2f9VAZm1Ia1Q40HDO5Uc0PlO1Us9WQ1Ib9ky1Uq0PZV2ZuO9VL1GqO1V51QLv6Tm0LJVEYu1UM1Gs1Xw1.21Ia1se0UVvFTuUAU0u0U00Pn16jUBUV1FAu2UV1F71sDu1U_;mov $7,%eax;kQ U3U_j8U31e11u7j9U41f91vFjAU51gH1wNjBU61hP1xV;add $372,%rdi;add $496,%rsi;add $372,%rdx;add $12,%r9\n.p2align 6\n0:\n"
"kQ l8W0l9W8OAV6OBU8OCUd09F0u20fMODVb0eI0OROEUe0v608BOFU9lAU80PVlBWGO8U0lCWO0y70iFl9V00hB0x3ODVclEU00SVOFV70xJ0yNlCV8OFUG0RR1_l19s1CY0z2ODUV1wl0u6OFUl1_Z1Pl0BA1wlO8U_OFVE1St0zE1Cs1wl0zMODVj19k1_ZOFVT0BI1vlO8V8O9Vd1Ux0hRlBWe1Qx1yhlDWWOCUAOFUf0gVlAWm0B70xFOEUB0RU0BM0TQ0zBlBUO0DI0D3l9VG0g3lFUGl8WuODUHOCUg0AB08F0e7OCV9lEVO0AJ08NOCVe0AR08VOAU11VZ1ko1fg0A2OAUm1RZ0C6ODUW1lo1PZ08BO8VF1Up1hs1Bg0SFOCU.19t1Ep1FY0iMOCVUOAVk0DI1hs1lYlBX0lFXGOAVN19d1Ex0UV09QOCUtlEX80BBlDUWO9UOO8Vr0U60R2O9VM0EF0RI0UMlCXO0EUO9U2OEUu0BQOBUPl8Ue0y60.20lB0iFOBVslEVe0lI0iMlAVW0yU0.Q1QoOFUI1ul1z.1Uc0v6O9UnOBUX0y31Oo1T_1wc1_k0BF0vBOBVGOCV01Ad1z_0vJO9Vl1u_1ElOCVV0xN1Ok1A.l8XWlAXe1ExlCVm0_U1TwOBUQ0lRODUv0w60u2l9Xm0OB0QFOFVtOEVOlBXu0eJODUw0wV0gNlAVu0uROEUJO8UR0920B60PBOFVPO8U30RFlDUu0xN0vJOFVu0vR0xVO9Uo1Ck1j.1AY0u7lFUm1lZ0B21VwO8UY1Ck0hBOBV11AwO8VH1Tc0UE1yw1Fc0UI1wwO9Vm1DY1V_OBVW1yo1Ts1wc0EM0PV0yROAVflBa8lEaGO8UCO9UhODUDlCa0OFVA0C20B60SA0REl8Y80iQ0yJ0xNl9Z8lCaOOFUi0S70hUOBU40U3OAVB0yF0_BlDZ00iM0kIOFVg0yV0_RlAY0OCUK18x1v_1zk1Ap0l7OFUZOEUp0B31zl1gp0BB1vlOCV2OFVI1ex0hF19l1ux0hN1DlOEVnOCVX1w.0xJOBVC1D.ODVh1gh0lQlFae1ehl8aW19xl9amOCUE0kU083lEYGOAUj0uI0F7lCYO0.M0eA0lEOBUFlAau0VV0ORlFZG0v2O8UkODUL0w6OBVD0AE09AO8Vi0AU09Q0vIO8U5l9ZO0hM1Fk1Uh19Y1St0h2OBUa0O7OAUq1kY1.s1vk0DAODVJ1iY0BE1ShO8V31Fk1Ut0RJOBVY1vs19cO8Vo1._0fM1Ckl9bGOAVR1Eo0FROCUSO8UxlFb8lEb00zUODVQ0E30FE0fIOBVv0EA0_Ql8YW0F70UJOCUT0.U0VNOEVwlBYelDbO0D70930jMOFUMOCUy0jVOAU60DF09B0fRlDZelCZW1xd1ux1i_1jg0Q6O9UrOAUb0l31Ow1j_1Rc1ig0VEO9VK1O_0gBOAV41iw0_JlEbeOFVp1jg1Rc0QMO9UzOAVZ1io1jg1ut1xl0wUl8ZuOFVx0UElAbWOBUU0SR0_6OCU70QAODVSl9Zm0QJ0_V0w20wR0UN18llFYmOAUNlDYu1jw19p1lg0i2OCUc0h7OAUsu1U018l1lw19p0iBOCV5U2UV1jg0hEO1VL19l18hu3UV1Vm0BJ1TiOCVaU0U0OEVq18F19B0wM1lpjAU5jBU402RiFTui8TmU4U_1AA1jp03V1B2U6VTjDU7u7VT1x71DQ1zVj9U619I1wFu5U_1vN;add $496,%rdi;add $496,%rdx;add $16,%r9;dec %eax;jne 0b;kQ 700;ret\na12 3072\n.type g15_15_15,@function\ng15_15_15:;push %rbx;mov %rdx,%r8;mov %rdi,%rbx;sub $-128,%rsi;mov $128,%ecx\n0:;lea (%rbx,%rcx,1),%rdi;lea 256(%rdi),%r10;lea 256(%rsi),%r9;lea 512(%rsi),%r11;lea 768(%rsi),%rax;kQ P0TW;lea (%r8,%rcx,1),%rdx;kQ O1T_O2TWO3Tl23GP5Td22O2IT2HX21a2JfPFTlODUS2LxPCTsOBTm2GBO1TX0nR0BhO3T.ODUD2G32LN0pd03ZODUE0z301V0xJ0DNP3T_O1TYOBUT0nOODTo0xBPFU50BxOBTn0pIOCUU0yx0xhOBUF0nV0xNO1U00na0nZP1UK0p20y8PBUDOFTZ0xRO3UV0nV0zIOFU1kCTZ0pA0Hh0nZ0nu0.cODTa0DVP3USOFTp0zOODUG0.G0TK0R3O1U3ODUH0yhOBU20BZ0SNkFTo0xaSBTW0z0ODTb0yw0x80nZ0zVOCUIO3Tq0.ekBTh0zQ0pIODTck3Tw0yN0ncS1TX0nA0y20nxOBTr0xGkCU10zO0BhO1U4OFTs01ZOBUJ0BN0x0SBTY0na0DVk1UGODUK0x80BxS3TZ0JukBU90pAOCU50SW0yc0nh0HNO3TeOCTd0SSO1Tt0z20yQ0.IkDUO0JRkCUV0ySSBTa0ywOFU60Vd0yZ0RBO3UL01hSFTbmBTk03N0.w0J3OCTum3Td0yG0HJO1UM0pBODTf0nMOFU70zU0pd0JRmDTz0yg0.YOCTvmBTs0n0OFTg0BJ0xR0VVO1U80Sh0HZO3UN0p20JNOFTwSCTc0BB0SxODThm3U5mCUC0nc0zOO1U90yh0.G0na0SVSFTd0yxOBTx01ZmDUKO1UO0.80RJOFTi0zR0n00SKm3UR0.SOFUA0.WSCTe0yu0zdOFUP0SB0xes1TZSCTfOBTj0pN0V3O3UB0nQ0JasFTg0xV0pZODUQ0zNs3TvOBTy0xh0RGOBTk0yx0S8OFUCsCTo0yd0pUU9T_0pZO9Tz0T00JgU8U5SFTg0yQ0SIO1URUATs0yB;add $300,%rcx;kQ U4Tl0nKU5UKU2USU6TWU7Td013U0UD0pxUEUZ;cmp $1028,%rcx;jn 0b;kQ 700;pop %rbx;ret\na12 512\n.type g13_13_13,@function\n.Lall13:;vpbroadcastd .LterryBias(%rip),%ymm0;vpaddd 0(%rdi),%ymm0,%ymm1;vpaddd 0(%rsi),%ymm0,%ymm2;vpaddd 32(%rdi),%ymm0,%ymm3;vpaddd 32(%rsi),%ymm0,%ymm4;vpaddd 64(%rdi),%ymm0,%ymm5;vpaddd 64(%rsi),%ymm0,%ymm6;vpaddd 96(%rdi),%ymm0,%ymm7;vpaddd 96(%rsi),%ymm0,%ymm8;vpaddd 128(%rdi),%ymm0,%ymm9;vpand %ymm9,%ymm1,%ymm1;vpaddd 128(%rsi),%ymm0,%ymm10;vpand %ymm10,%ymm2,%ymm2;vpaddd 160(%rdi),%ymm0,%ymm11;vpand %ymm11,%ymm3,%ymm3;vpaddd 160(%rsi),%ymm0,%ymm12;vpand %ymm12,%ymm4,%ymm4;vpaddd 192(%rdi),%ymm0,%ymm13;vpand %ymm13,%ymm5,%ymm5;vpaddd 192(%rsi),%ymm0,%ymm14;vpand %ymm14,%ymm6,%ymm6;vpaddd 224(%rdi),%ymm0,%ymm15;vpand %ymm15,%ymm7,%ymm7;vpaddd 224(%rsi),%ymm0,%ymm9;vpand %ymm9,%ymm8,%ymm8;vpaddd 256(%rdi),%ymm0,%ymm9;vpand %ymm9,%ymm1,%ymm1;vpaddd 256(%rsi),%ymm0,%ymm10;vpand %ymm10,%ymm2,%ymm2;vpaddd 288(%rdi),%ymm0,%ymm11;vpand %ymm11,%ymm3,%ymm3;vpaddd 288(%rsi),%ymm0,%ymm12;vpand %ymm12,%ymm4,%ymm4;vpaddd 320(%rdi),%ymm0,%ymm13;vpand %ymm13,%ymm5,%ymm5;vpaddd 320(%rsi),%ymm0,%ymm14;vpand %ymm14,%ymm6,%ymm6;vpaddd 352(%rdi),%ymm0,%ymm15;vpand %ymm15,%ymm7,%ymm7;vpaddd 352(%rsi),%ymm0,%ymm9;vpand %ymm9,%ymm8,%ymm8;vpaddd 384(%rdi),%ymm0,%ymm9;vpand %ymm9,%ymm1,%ymm1;vpaddd 384(%rsi),%ymm0,%ymm10;vpand %ymm10,%ymm2,%ymm2;vpaddd 416(%rdi),%ymm0,%ymm11;vpand %ymm11,%ymm3,%ymm3;vpaddd 416(%rsi),%ymm0,%ymm12;vpand %ymm12,%ymm4,%ymm4;vpaddd 448(%rdi),%ymm0,%ymm13;vpand %ymm13,%ymm5,%ymm5;vpaddd 448(%rsi),%ymm0,%ymm14;vpand %ymm14,%ymm6,%ymm6;vpaddd 480(%rdi),%ymm0,%ymm15;vpand %ymm15,%ymm7,%ymm7;vpaddd 480(%rsi),%ymm0,%ymm9;vpand %ymm9,%ymm8,%ymm8;vpaddd 512(%rdi),%ymm0,%ymm9;vpand %ymm9,%ymm1,%ymm1;vpaddd 512(%rsi),%ymm0,%ymm10;vpand %ymm10,%ymm2,%ymm2;vpaddd 544(%rdi),%ymm0,%ymm11;vpand %ymm11,%ymm3,%ymm3;vpaddd 544(%rsi),%ymm0,%ymm12;vpand %ymm12,%ymm4,%ymm4;vpaddd 576(%rdi),%ymm0,%ymm13;vpand %ymm13,%ymm5,%ymm5;vpaddd 576(%rsi),%ymm0,%ymm14;vpand %ymm14,%ymm6,%ymm6;vpaddd 608(%rdi),%ymm0,%ymm15;vpand %ymm15,%ymm7,%ymm7;vpaddd 608(%rsi),%ymm0,%ymm9;vpand %ymm9,%ymm8,%ymm8;vpaddd 640(%rdi),%ymm0,%ymm9;vpand %ymm9,%ymm1,%ymm1;vpaddd 640(%rsi),%ymm0,%ymm10;vpand %ymm10,%ymm2,%ymm2;vpaddd 644(%rdi),%ymm0,%ymm11;vpand %ymm11,%ymm3,%ymm3;vpaddd 644(%rsi),%ymm0,%ymm12;vpand %ymm12,%ymm4,%ymm4;vpand %ymm5,%ymm1,%ymm1;vpand %ymm6,%ymm2,%ymm2;vpand %ymm7,%ymm3,%ymm3;vpand %ymm8,%ymm4,%ymm4;vpand %ymm3,%ymm1,%ymm1;vpand %ymm4,%ymm2,%ymm2;vpand %ymm2,%ymm1,%ymm1;vptest .LterryBits(%rip),%ymm1;jnc general_dispatch;g13_13_13:\n.macro hA o,r;.if (bX+\\o)<64;vbroadcastss 4*(bX+\\o)-128(%rdi),%ymm\\r;.elseif (bX+\\o)<128;vbroadcastss 4*(bX+\\o)-384(%rax),%ymm\\r;.else;vbroadcastss 4*(bX+\\o)-640(%r8),%ymm\\r;.endif;.endm;.macro hB o,r;.if (\\o)<64;vmovups 4*(\\o)-128(%rsi),%ymm\\r;.elseif (\\o)<128;vmovups 4*(\\o)-384(%r10),%ymm\\r;.else;vmovups 4*(\\o)-640(%r11),%ymm\\r;.endif;.endm;.macro hP a,b,c;.if t==0;vmulps %ymm\\a,%ymm\\b,%ymm\\c;.else;vfmadd231ps %ymm\\a,%ymm\\b,%ymm\\c;.endif;.endm;.macro hS r,d;vmovups %ymm\\r,4*(bX+\\d)-128(%rdx);.endm;sub $-128,%rdi;sub $-128,%rdx;sub $-128,%rsi;lea 256(%rsi),%r10;lea 512(%rsi),%r11;lea 256(%rdi),%rax;lea 512(%rdi),%r8;.macro hT o;.if (\\o)<64;vblendps $7,4*(\\o)-128(%rsi),%ymm12,%ymm12;.elseif (\\o)<128;vblendps $7,4*(\\o)-384(%r10),%ymm12,%ymm12;.else;vblendps $7,4*(\\o)-640(%r11),%ymm12,%ymm12;.endif;.endm;.irp f0,91,0;bX=\\f0;hA 13,13;.irp t0,0,1,2,3,4,5,6,7,8,9,10,11,12;t=\\t0;hB 13*t+5,12;hP 12,13,1;hA 52+t,14;hP 12,14,6;hB 13*t,11;.if bX;hA 78-bX+t,15;hP 12,15,10;.endif;vblendps $7,%ymm11,%ymm12,%ymm12;hA 0+t,15;hP 11,15,0;vblendps $7,%ymm13,%ymm15,%ymm15;hP 12,15,3;hA 39+t,15;hP 11,15,5;vblendps $7,%ymm14,%ymm15,%ymm15;hP 12,15,8;.if !bX;hA 78-bX+t,15;hP 11,15,10;.endif;hA 26+t,15;hP 11,15,2;hT 13*t+2;vblendps $7,%ymm13,%ymm15,%ymm15;.if t<12;hA 14+t,13;.endif;hP 12,15,4;hA 65+t,15;hP 11,15,7;vblendps $7,%ymm14,%ymm15,%ymm15;hP 12,15,9;.endr;hS 3,5;hS 3,13;hS 4,15;hS 4,31;hS 0,0;hS 1,18;hS 2,26;hS 8,44;hS 8,52;hS 9,54;hS 9,70;hS 5,39;hS 6,57;hS 7,65;.if bX;hS 10,-8;.else;hS 10,78;.endif;.endr;vzeroupper\n"
"ret\na12 496\n.type d7,@function\nd7:;{vex3} {disp32} vmovups 56(%rsi),%ymm6;kQ w2UL;kQ w0USwFU7x1U0g8U2NYbx4UZO5U6Ncm;jmp .Lterry7checked\n.p2align 5\n.Lterry7check:\n vpbroadcastd .LterryBias(%rip),%ymm3\n vmovups 56(%rsi),%ymm6\n vmovups 84(%rsi),%ymm2\n vpaddd (%rdi),%ymm3,%ymm7\n vpaddd %ymm6,%ymm3,%ymm10\n vmovups 112(%rsi),%ymm0\n vpaddd 32(%rdi),%ymm3,%ymm11\n vpaddd %ymm2,%ymm3,%ymm13\n vmovups 28(%rsi),%ymm15\n vpaddd 64(%rdi),%ymm3,%ymm14\n vmovups (%rsi),%ymm1\n vpand %ymm14,%ymm7,%ymm7\n vpaddd %ymm0,%ymm3,%ymm14\n vbroadcastsd 8(%rdi),%ymm8\n vpand %ymm14,%ymm10,%ymm10\n vpaddd 96(%rdi),%ymm3,%ymm14\n vpblendd $85,%ymm2,%ymm6,%ymm9\n vpand %ymm14,%ymm11,%ymm11\n vpaddd %ymm15,%ymm3,%ymm14\n vmovups 140(%rsi),%ymm4\n vpand %ymm14,%ymm13,%ymm13\n vpaddd 128(%rdi),%ymm3,%ymm14\n vbroadcastss 24(%rdi),%ymm5\n vpand %ymm14,%ymm7,%ymm7\n vpaddd %ymm1,%ymm3,%ymm14\n vpblendd $85,%ymm6,%ymm2,%ymm12\n vpand %ymm14,%ymm10,%ymm10\n vpaddd 160(%rdi),%ymm3,%ymm14\n vpand %ymm14,%ymm11,%ymm11\n vpaddd %ymm4,%ymm3,%ymm14\n vpand %ymm14,%ymm13,%ymm13\n vpaddd 164(%rdi),%ymm3,%ymm14\n vpand %ymm14,%ymm7,%ymm7\n vpaddd 164(%rsi),%ymm3,%ymm14\n vpand %ymm14,%ymm10,%ymm10\n vpand %ymm7,%ymm11,%ymm7\n vpand %ymm13,%ymm10,%ymm10\n vpand %ymm10,%ymm7,%ymm7\n vptest .LterryBits(%rip),%ymm7\n jnc general_dispatch\n.Lterry7checked:\nvpblendw $204,%ymm15,%ymm1,%ymm14;kQ 2CE;vblendps $85,%ymm4,%ymm0,%ymm10;vmovups .Lm7s(%rip),%ymm7;vpblendw $204,%ymm4,%ymm0,%ymm11;vpshufd $177,%ymm9,%ymm13;vmaskmovps 168(%rsi),%ymm7,%ymm0;kQ 2Odr2U9g6UGg4U405Cg7U0;vpblendw $51,%ymm15,%ymm1,%ymm8;kQ 0BDJ2N;vpermilps $177,%ymm10,%ymm1;kQ rFUBrAU70Ka;vpermilps $177,%ymm8,%ymm4;kQ 0gN2IZ2j9JiP0qb0aY0nZFPgr9Uk0.M0_DF8_O7UD07Kr7UEr8UIDrNDwyUFU001AJv_\n.byte 102,144;kQ g3UP2Hgg9UL0q9\n{disp32} vmovups %ymm5,28(%rdx)\n{vex3} vpshufd $177,%ymm2,%ymm5;kQ 0dRg2Uir7Ug0Ih0BQJpY02.0qf0_z\n{vex3} vpermilps $177,%ymm10,%ymm2;kQ g7USOAUKJnC0AODbfg5UWr6Ud\n{vex3} vmovups %ymm10,56(%rdx);kQ 09DyAUm0W_JHfJM40UYJrMJhb0dNr6UUrBUbDl8rFUZ0F5\n.byte 15,31,0;kQ 07f0Bd06N0z6r7UN0jfy4UYyBUR0BW07ZOBUf0mcFgo0ld\n{vex3} vpshufd $177,%ymm1,%ymm15;kQ 0zDFpiDugDv.\n{disp32} vmovdqu %ymm10,84(%rdx);kQ 6Y200L;vpalignr $12,%xmm2,%xmm10,%xmm4;kQ 15R;vmovups %ymm6,112(%rdx)\n{vex3} {disp32} vmovdqu %ymm15,140(%rdx);kQ o2Ugo4Uj;ret\n.p2align 6\n.Lm7s:.long -1,-1,-1,-1,-1,-1,-1,0\na12 2560\nw50:\nmovq %r9,%r11\nkQ 3003H43Y83pC34H3LL3cP3tT3kx3..\nmovl $3,%r10d\n.p2align 6\n1:\nkQ OCU0\nvmovups (%rsi,%r8),%ymm10\nvmovups 200(%rsi,%r8),%ymm8\nkQ OBUoVAU80A7PDU0VDU00zA0wE0D3PDUoyAUpVDUGOBU1OCVAV8UO0uMO9Uq0jQ0eUw8Va\nvmovups 400(%rsi,%r8),%ymm10\nkQ 0zI0OAOBU2V8UWVAUe0QEPDWM\nvmovups 600(%rsi,%r8),%ymm9\nkQ 0u20w6O8UrOAU3VDUmV9Uu\nvmovups 4800(%rsi,%r8),%ymm11\nkQ 0jI09U0fMPAmmO9UO0DQVBV8\nvmovups 5000(%rsi,%r8),%ymm8\nkQ 0Q20R6VAV00ABPDnY0yEOCUPO9VB0TQ08N0DJ0OUPCp6\nvmovups 5200(%rsi,%r8),%ymm9\nkQ V8VO_uFFP8oK_g3FOAUR_x7FOBVC_jBFVDVGODUQ0T60O3V9Ve_eJF\nvmovups 5400(%rsi,%r8),%ymm13\nkQ _vNF0vEVCVmO9VDVDVu0TU_iRF0iI0jM_zVFV8VW\nvmovups 2400(%rsi,%r8),%ymm10\nkQ ODUC0SQVAW8OCU_P9dO0P3V9W00Q70AF\nvmovups 7200(%rsi,%r8),%ymm13\nkQ 09BPAeA0uAOCU.0iQVAWG\nvmovups 2600(%rsi,%r8),%ymm11\nkQ O9UD0BV0RMP8ey0QIV8WW\nvmovups 2800(%rsi,%r8),%ymm12\nkQ yAV0O9UE0S6VCWe0iEVBWO0eA0O2O9UFPCw8OBUaOAVM0z6\nvmovups 7400(%rsi,%r8),%ymm8\nkQ 0jE0iAVCX0\nvmovups 3000(%rsi,%r8),%ymm10\nkQ VDX8PDfkVDWm0QM0y2PBwwOCV1VAWu0TIVBXG0DRO9VN0AVPAxiOCUb0vQ\nvmovups 7600(%rsi,%r8),%ymm13\nkQ 0OU0BJO9VOV8XOOBUcVAXW0w2VDXe0QA0z60TEP9yU\nvmovups 7800(%rsi,%r8),%ymm11\nkQ yAVPV9XmODUd0hU0PJ0RNVBXu08N0fQ\naddq $16,%rdi\naddq $1024,%rcx\naddq $800,%rsi\ndecl %r10d\njne 1b\nkQ P8w8PAww\nvmovups 7400(%rsi,%r8),%ymm13\nkQ O9UaOCVM08B\nvmovups 7200(%rsi,%r8),%ymm11\nkQ 0R60O2O9UbVDUO0QIvFTu0TM0BFO9VN1Lm0PV0QQ1cq1481ta\nvmovups %ymm12,(%rdx,%r8)\naddq $352,%rdi\nkQ VAUG\nvmovups %ymm9,200(%rdx,%r8)\nkQ U2U0UDUovETmVBU8V8U0\nsubq $3072,%rcx\naddq $400,%rdx\naddq $8,%r9\nkQ jAU2j8U0j9U11vF1gJ1u7jBU31e31fB\nmovl $12,%eax\nkQ 1xV1wN1hR\n.p2align 6\n2:\nmovl $3,%r10d\n.p2align 5\n3:\nkQ OEUCOFUDlAW0OBU_l8W8ODWY0e70g30wAl9WGOCVm0uElBU80CMOEU.0AJ0OV0QROCU00v3l8V8lAWO0w7lDV00gF0fBOFWZOEVn0fJ0gNlEU00wV0vR1Dh18dOFUO1xp1_.0970w3O9VAOFUo1uh1Ro0AF1zh1Uo0ABOCVyO9Va1Og1B.0wN1TgOFWkO9WM1Ep0iIOAVo1ToODWa1_x0iRlCWW1Owl8We1xl0_Ul9UGlFWuOEUE0i30e7OBV0OEUF0yA0uE0eM0iIlBVGlAUO0SR0OVlCWm0l7O8UPODV10i30SB0VFlEVOODVp0VN0DJODWb0VV0SR19_ODU11Up1Rt0z31esOFVB0S7O8Up1Bo1vt0SBOCVz1At1EY1w.0uFO8Vb19.1Bo1EY0ONO8WlODWN0yJOCVM1U.lEX01Ag19YO9W91Rl0lUODUalAX8OFW80BQl8UW0AF0EBOBWw0Q70U30wNlDXGOCWx0_J0wUOAU2OFVN0hRlBXOOEUb0zB0xFlFVe0U30h7lEVW0TI0RMO9UQ0yU0SRlBUe1Rs1ko1lg19c0Q7093O9VCODUq1Uh1Ro1Oc1Vt0QAO9V_OAVc0DF1ks1Oo0DJ1loODWmOAWO1Rc0SM1RdlCXelBXW1OZ1ks1lg0DQ0QUOFUc0y7OEWyOAVO0x3O9WAl8Vm0iE0hAlDXm0RIlFXu0hR0SMOAUd0iVO9WBlBVulCUu0l60j2OEUROAVP0jA0lEOAU30TI0VMO9Wz0TQ0VUlDUm1i.1jd1ew1hg0l60U2OAUrOFVD1zx1ec0fB1y.OEVdO9V.1hg0wF1Tg1Sc1h.1ex0VMO9Wn1S_1ToO9WP0kI1Rs1Ow0zV0ER\naddq $16,%rdi\naddq $1024,%rcx\ndecl %r10d\njne 3b\nkQ OAWwODUal8U0OEW8lFU8l9UO0eJOCVM0AQ0lNOBUb0lUjEU5lAUG0O30V70w2U0U00FFODVN0PF08BjFU40QBjCU6y0W90v6O8Wx0AQU2Uo09UiDTu0AGiBTm09K\nvmovups %ymm1,(%rdx,%r8)\nkQ U4Va1.21_A1yI\nvmovups %ymm3,200(%rdx,%r8)\nkQ 1V7jAU7U6WM\nvmovups %ymm5,400(%rdx,%r8)\nvmovups %ymm7,600(%rdx,%r8)\nkQ 1UF1wQ1SN1QV\naddq $752,%rdi\nsubq $3072,%rcx\naddq $800,%rdx\naddq $16,%r9\ndecl %eax\njne 2b\nkQ 700\nretq\na12 1984\nf5:\nmov $13,%eax\nmov $400,%r8d\nmov $8,%r9d\n.p2align 6\n0:\nkQ l0UOf3Vil2UGf9Uw2Ik2ZGf6U8f7WU\n{disp32} vmulps 528(%rdi),%xmm3,%xmm8\nkQ 2d42cylDU023m27uf5U0\nvmulps 328(%rdi),%xmm9,%xmm2\nkQ 2WD\nvmulps 128(%rdi),%xmm6,%xmm10\nkQ l6U8\n{vex3} vmulps 728(%rdi),%xmm7,%xmm7\nkQ 2G2f9Uo0L.0bD\n{disp32} vfnmsub231ps 96(%rdi),%ymm5,%ymm10\nkQ f5Va\nvfnmsub231ps 296(%rdi),%ymm9,%ymm2\nkQ 0LJ0Pl0f1\nvfnmsub231ps 496(%rdi),%ymm5,%ymm8\nkQ 0bnf9WM0Mwl6UW0P7f5UGlDUe\nvfnmsub231ps 696(%rdi),%ymm9,%ymm7\nkQ f9Wc0LF0bzf5V20bj0L3f5Vq0bH0Lpf5VA0f50Pxl6Uul9Um0LkfDUO0b10MF0T_f5Vy0LI0MnfDWkl5V00T6l9V80jvfDUW0Tz0TEf6W4fDVI0T20TjfDWs0Mo0Tw0T50MHlDVGl5VOf9Uef6W_0LE0P.0M7f9WC0bvf6VQ0Pn0PJ0Ml\nvshufps $78,%ymm7,%ymm8,%ymm9\nkQ Bpt0M1ApNACz\nvblendps $204,%ymm7,%ymm8,%ymm8\nkQ AmQ\nvblendps $204,%ymm2,%ymm10,%ymm3\nkQ BmU192\nvshufps $78,%ymm2,%ymm10,%ymm11\nkQ 1pY50c1LBBCf1dDAUK\nvblendps $204,%ymm3,%ymm2,%ymm11\nkQ 40UBUm15t1wJ\nvshufps $78,%ymm13,%ymm4,%ymm15\nvblendps $204,%ymm13,%ymm4,%ymm4\nkQ 1q31Nsg9VYg6Um\nvshufps $78,%ymm3,%ymm2,%ymm2\nkQ g5WK\nvblendps $204,%ymm9,%ymm6,%ymm3\nkQ g6X6\nvblendps $204,%ymm6,%ymm5,%ymm6\nkQ 1og\nvpermilps 416(%rcx),%ymm3,%ymm7\nvpermilps 416(%rcx),%ymm6,%ymm6\nvfmadd231ps 384(%rcx),%ymm6,%ymm0\nkQ 6W3\nvfmadd231ps 384(%rcx),%ymm7,%ymm10\nkQ 6Q26D3CSR\nvmovups %xmm6,0(%rsi)\nkQ CWRCfk\nvmovlps %xmm11,0(%rdx)\nvmovlps %xmm6,400(%rdx)\nvmovhps %xmm6,600(%rdx)\nvmovhps %xmm11,200(%rdx)\nadd %r8,%rdi\nadd %r8,%rdx\nmov $800,%r8d\nadd %r9,%rsi\nmov $16,%r9d\ndec %eax\njne 0b\nkQ 700\nret\n.noaltmacro\n");
extern void d7(GA);
#pragma GCC push_options
#pragma GCC optimize("no-fast-math","fp-contract=off")
AI unsigned top(I v){
 __m128i x=_mm_max_epu32(_mm256_castsi256_si128(v),_mm256_extracti128_si256(v,1));
 x=_mm_max_epu32(x,_mm_srli_si128(x,8));
 return (unsigned)_mm_cvtsi128_si32(_mm_max_epu32(x,_mm_srli_si128(x,4)));
}
AI unsigned peak(const float*p,int n){
 I s[4]={},mask=_mm256_set1_epi32(0x7fffffff);
 int i=0;
 for(;i+32<=n;i+=32){
  U4 for(int j=0;j<4;j++)s[j]=_mm256_max_epi32(s[j],
   _mm256_and_si256(mask,_mm256_castps_si256(Lu(p+i+8*j))));
 }
 I z=_mm256_max_epi32(_mm256_max_epi32(s[0],s[1]),_mm256_max_epi32(s[2],s[3]));
 for(;i<n;i+=8)z=_mm256_max_epi32(z,_mm256_and_si256(mask,
        _mm256_castps_si256(Lu(p+(i+8<=n?i:n-8)))));
 return top(z);
}
AI int ordinary(unsigned x){
 return x-0x2b800000u<=0x28000000u;
}
AI float asf(unsigned u){
 float x;__builtin_memcpy(&x,&u,4);return x;
}
AI int short_ok(const float*a,const float*b,int n){
 unsigned x=peak(a,n),y=peak(b,n);
 return ordinary(x)&&ordinary(y);
}
AI int comparable(const float*a,const float*b,int n,unsigned factor){
 unsigned x=peak(a,n),y=peak(b,n);
 return ordinary(x)&&ordinary(y)&&(x-y+factor<=2*factor);
}
__asm__(
".text\n"
".altmacro\n"
".macro DirectPair LL,HH,Y\n"
" .if TINIT\n"
" vmulps %ymm8,%ymm\\Y,%ymm\\LL\n"
" vmulps %ymm9,%ymm\\Y,%ymm\\HH\n"
" .else\n"
" vfmadd231ps %ymm8,%ymm\\Y,%ymm\\LL\n"
" vfmadd231ps %ymm9,%ymm\\Y,%ymm\\HH\n"
" .endif\n"
".endm\n"
".macro DirectStep\n"
" vmovups (TD*TN)(%rsi),%ymm8\n"
" vbroadcastss (TD*4-128)(%rdi),%ymm10\n"
" vmovups (TD*TN+32)(%rsi),%ymm9\n"
" vbroadcastss (TD*4-128)(%rax),%ymm11\n"
" DirectPair 0,1,10\n"
" vbroadcastss (TD*4-128)(%r10),%ymm12\n"
" DirectPair 2,3,11\n"
" vbroadcastss (TD*4-128)(%r11),%ymm13\n"
" DirectPair 4,5,12\n"
" DirectPair 6,7,13\n"
" TINIT=0\n"
" TD=TD+1\n"
".endm\n"
".macro Fold R\n"
" .if TS==1\n"
" vaddps (32*\\R)(%rcx),%ymm\\R,%ymm\\R\n"
" .endif\n"
" .if TS==0 || TS==1\n"
" vmovaps %ymm\\R,(32*\\R)(%rcx)\n"
" .elseif TK==400\n"
" vaddps (32*\\R)(%rcx),%ymm\\R,%ymm\\R\n"
" vmovups %ymm\\R,((\\R/2)*TN+(\\R-\\R/2*2)*32)(%rdx)\n"
" .elseif TS==2\n"
" vmovaps %ymm\\R,(TP+32*\\R)(%rcx)\n"
" .elseif TS==3\n"
" vmovaps %ymm\\R,(2*TP+32*\\R)(%rcx)\n"
" .else\n"
" vaddps (2*TP+32*\\R)(%rcx),%ymm\\R,%ymm\\R\n"
" vaddps (TP+32*\\R)(%rcx),%ymm\\R,%ymm\\R\n"
" vaddps (32*\\R)(%rcx),%ymm\\R,%ymm\\R\n"
" vmovups %ymm\\R,((\\R/2)*TN+(\\R-\\R/2*2)*32)(%rdx)\n"
" .endif\n"
".endm\n"
".macro DStart\n"
" mov $(TM/4),%r8d\n"
" .p2align 6\n"
"8:\n"
" lea TK(%rdi),%rax\n"
" lea (TK*2)(%rdi),%r10\n"
" lea (TK*3)(%rdi),%r11\n"
".endm\n"
".macro DEnd\n"
" add $(4*TK),%rdi\n"
" add $(4*TN),%rdx\n"
" .if TM==16\n"
" add $256,%rcx\n"
" .endif\n"
" dec %r8d\n"
" jne 8b\n"
" .if TM==16 && TS<4\n"
" sub $(16*TK),%rdi\n"
" sub $(16*TN),%rdx\n"
" sub $1024,%rcx\n"
" .endif\n"
".endm\n"
".macro DirectPanel LABEL,M,N,K,G\n"
" .p2align 6\n"
" .type \\LABEL,@function\n"
"\\LABEL:\n"
" TM=\\M\n"
" TN=4*\\N\n"
" TK=4*\\K\n"
" TP=256\n"
" .if TM==16\n"
" TP=1024\n"
" .endif\n"
" add $128,%rdi\n"
" .if TM!=16\n"
" DStart\n"
" .endif\n"
" TD=0\n"
" TS=0\n"
" .rept \\G\n"
" .if TM==16\n"
" DStart\n"
" .endif\n"
" TINIT=1\n"
" .if TK==400\n"
" TL=33\n"
" .if TS==2\n"
" TL=34\n"
" .endif\n"
" .else\n"
" TL=26\n"
" .if TS>=3\n"
" TL=25\n"
" .endif\n"
" .endif\n"
" .rept TL\n"
" DirectStep\n"
" .endr\n"
" .irp R,0,1,2,3,4,5,6,7\n"
" Fold \\R\n"
" .endr\n"
" .if TM==16\n"
" DEnd\n"
" .endif\n"
" TS=TS+1\n"
" .endr\n"
" .if TM!=16\n"
" DEnd\n"
" .endif\n"
" .if 4*TD!=TK\n"
" .error \"depth mismatch\"\n"
" .endif\n"
" vzeroupper\n"
" ret\n"
" .size \\LABEL,.-\\LABEL\n"
".endm\n"
"DirectPanel dx100,100,100,100,3\n"
"DirectPanel dx48,48,48,100,3\n"
"DirectPanel dx16,16,128,128,5\n"
"DirectPanel dx128,128,16,128,5\n"
".noaltmacro\n"
);
AI V square(V p,V q){return Fm(p,p,q);}
AI V fill(float x){return _mm256_set1_ps(x);}
AI V mx(V x,V y){return _mm256_max_ps(x,y);}
AI float umax(V x){return asf(top(_mm256_castps_si256(x)));}
static __attribute__((noinline)) void fringe(GA){
 for(int i=0;i<100;i+=8){
  int l=i==96?92:i;
  __m128 p[8],t[8];
  U4 for(int s=0;s<4;s++){
   __m128 d[8]={};
   U1 for(int k=25*s;k<25*s+25;k++){
    __m128 v=Jg(b+k*100+96);
    U8 for(int z=0;z<8;z++)d[z]=_mm_fmadd_ps(v,_mm_set1_ps(a[100*(l+z)+k]),d[z]);
   }
   U8 for(int z=0;z<8;z++){
    if(!(s&1))p[z]=d[z];
    else if(s==1)t[z]=_mm_add_ps(p[z],d[z]);
    else _mm_storeu_ps(c+(l+z)*100+96,_mm_add_ps(t[z],_mm_add_ps(p[z],d[z])));
   }
  }
 }
}
typedef void DirectPanelFn(const float*,const float*,float*,float*);
extern DirectPanelFn dx100,dx48,dx16,dx128;
static __attribute__((noinline)) void direct(GA,int M,int N,int K,DirectPanelFn*fn){
 _Alignas(64) float t[768];
 unsigned x=peak(a,M*K),y=peak(b,N*K);
 if(!ordinary(x)||!ordinary(y)){wide_entry(a,b,c,M,N,K);return;}
 for(int j=0;j+16<=N;j+=16)fn(a,b+j,c+j,t);
 if(N==100)fringe(a,b,c);
}
/* Each raw vector contributes to the positive energy and a maximum.
 * A lane winner is a true input. Removing its sign after unsigned
 * reduction gives a conservative lower bound on the absolute peak. */
AI I rep63(I x,V v){return _mm256_max_epu32(x,_mm256_castps_si256(v));}
AI unsigned lower63(I x){
 return top(_mm256_and_si256(x,_mm256_set1_epi32(0x7fffffff)));
}
AI int mid63(const float*a,const float*b){
 V ax=Zs(),bx=Zs();I ra=GZ,rb=GZ;
 U1 for(int i=0;i<63;i++){
  V e=Zs(),d=Zs();const float*p=a+63*i;
  U4 for(int k=0;k<4;k++){
   V x=Lu(p+8*k),y=Lu(p+31+8*k);
   e=square(x,e);d=square(y,d);ra=rep63(rep63(ra,x),y);
  }
  V v=Fm(e,fill(60.f),Jj(d,fill(48.f)));
  v=Je(v,Ji(v,v,1));v=Je(v,Ja(v,v,78));v=Je(v,Ja(v,v,177));
  ax=mx(ax,v);
 }
 U1 for(int j=0;j<63;j+=8){
  int l=j==56?55:j;
  V e[4]={},d[4]={};
  for(int i=0;i<32;i+=4){
   U4 for(int z=0;z<4;z++){
    V x=Lu(b+63*(i+z)+l),y=Lu(b+63*(i+z+31)+l);
    e[z]=square(x,e[z]);d[z]=square(y,d[z]);rb=rep63(rep63(rb,x),y);
   }
  }
  V u=Je(Je(e[0],e[1]),Je(e[2],e[3])),v=Je(Je(d[0],d[1]),Je(d[2],d[3]));
  bx=mx(bx,Fm(u,fill(68.f),Jj(v,fill(48.f))));
 }
 unsigned x=lower63(ra),y=lower63(rb);
 return ordinary(x)&&ordinary(y)&&(double)umax(ax)+umax(bx)<3340.*asf(x)*asf(y);
}
__asm__(
".pushsection .rodata\n"
".p2align 5\n"
".LterryBits: .fill 8,4,0x60000000\n"
".LterryBias: .long 0x30000000\n"
".popsection\n"
".text\n"
".altmacro\n"
".macro P31 n,p,r,y,z\n"
" vbroadcastss 4*((\\r)*\\n+pk)(%rdi),%ymm12\n"
" .if \\r==\\p\n"
"  .if \\p==0\n"
"   vpaddd %ymm10,%ymm14,%ymm13\n"
"  .elseif (pk*16+po)<(\\n*\\n)\n"
"   pv=pk*16+po\n"
"   .if pv>(\\n*\\n-8)\n"
"    pv=\\n*\\n-8\n"
"   .endif\n"
"   vpaddd 4*pv(%rdi),%ymm14,%ymm13\n"
"  .endif\n"
" .endif\n"
" .if pk==0\n"
"  vmulps %ymm10,%ymm12,%ymm\\y\n"
"  vmulps %ymm11,%ymm12,%ymm\\z\n"
" .else\n"
"  vfmadd231ps %ymm10,%ymm12,%ymm\\y\n"
"  vfmadd231ps %ymm11,%ymm12,%ymm\\z\n"
" .endif\n"
" .if \\r==\\p\n"
"  .if \\p==0\n"
"   .if pk==0\n"
"    vmovdqa %ymm13,%ymm15\n"
"   .else\n"
"    vpand %ymm13,%ymm15,%ymm15\n"
"   .endif\n"
"  .elseif (pk*16+po)<(\\n*\\n)\n"
"   vpand %ymm13,%ymm15,%ymm15\n"
"  .endif\n"
" .endif\n"
" .if (\\p==0) && (\\r==1)\n"
"  vpaddd %ymm11,%ymm14,%ymm13\n"
" .endif\n"
" .if (\\p==0) && (\\r==2)\n"
"  vpand %ymm13,%ymm15,%ymm15\n"
" .endif\n"
".endm\n"
".macro ST31 n,r,y,z\n"
" vmovups %ymm\\y,4*(\\n*(\\r))(%rdx)\n"
" vmovups %ymm\\z,4*(\\n*(\\r)+\\n-8)(%rdx)\n"
".endm\n"
".macro PP31 n,p,h,x\n"
" po=\\x\n"
" pk=0\n"
" .rept \\n\n"
"  vmovups 4*(pk*\\n)(%rsi),%ymm10\n"
"  vmovups 4*(pk*\\n+\\n-8)(%rsi),%ymm11\n"
"  P31 \\n,\\p,\\p,0,1\n"
"  P31 \\n,\\p,\\p+1,2,3\n"
"  P31 \\n,\\p,\\p+2,4,5\n"
"  P31 \\n,\\p,\\p+3,6,7\n"
"  .if \\h==5\n"
"   P31 \\n,\\p,\\p+4,8,9\n"
"  .endif\n"
"  pk=pk+1\n"
" .endr\n"
" ST31 \\n,\\p,0,1\n"
" ST31 \\n,\\p+1,2,3\n"
" ST31 \\n,\\p+2,4,5\n"
" ST31 \\n,\\p+3,6,7\n"
" .if \\h==5\n"
"  ST31 \\n,\\p+4,8,9\n"
" .endif\n"
".endm\n"
".macro F31 n,h,p\n"
" vpbroadcastd .LterryBias(%rip),%ymm14\n"
" PP31 \\n,0,5,0\n"
" PP31 \\n,5,\\h,0\n"
" PP31 \\n,\\p,\\h,8\n"
" vptest .LterryBits(%rip),%ymm15\n"
" jnc general_dispatch\n"
" ret\n"
".endm\n"
".p2align 6\n"
".globl challenge_gemm\n"
".type challenge_gemm,@function\n"
"challenge_gemm:\n"
" endbr64\n"
" cmp %ecx,%r8d\n"
" jne general_dispatch\n"
" cmp %ecx,%r9d\n"
" jne general_dispatch\n"
" cmp $7,%ecx\n"
" je .Lterry7check\n"
" cmp $13,%ecx\n"
" je .Lall13\n"
".p2align 5\n"
".Lterry15:\n"
" cmp $15,%ecx\n"
" jne general_dispatch\n"
" F31 15,5,10\n"
".size challenge_gemm,.-challenge_gemm\n"
".noaltmacro\n"
);
NI void general_dispatch(GA,int M,int N,int K){
 if(_mm_getcsr()&0x6000)goto cold;
 if(M==N&&M==K){
  switch(K){
   case 7: if(short_ok(a,b,49)){d7(a,b,c);return;}break;
   case 13: if(short_ok(a,b,169)){g13_13_13(a,b,c);return;}break;
   case 15: if(short_ok(a,b,225)){g15_15_15(a,b,c);return;}break;
   case 23: if(comparable(a,b,529,0x00800000u)){g23(a,b,c);return;}break;
   case 31: if(comparable(a,b,961,0x00400000u)){g31_31_31(a,b,c);return;}break;
   case 45: if(comparable(a,b,2025,0x00080000u)){d51d45_45_45(a,b,c);return;}break;
   case 50: if(comparable(a,b,2500,0x00400000u)){g50_50_50(a,b,c);return;}break;
   case 63: if(mid63(a,b)){d51d63_63_63(a,b,c);return;}break;
   case 100:direct(a,b,c,100,100,100,dx100);return;
  }
 }else if(M==16&&N==128&&K==128){direct(a,b,c,16,128,128,dx16);return;}
 else if(M==128&&N==16&&K==128){direct(a,b,c,128,16,128,dx128);return;}
 if(M==48&&N==48&&K==100){direct(a,b,c,48,48,100,dx48);return;}
cold:
 wide_entry(a,b,c,M,N,K);
}
#pragma GCC pop_options
#else
void challenge_gemm(const float*a,const float*b,float*c,int M,int N,int K){wide_entry(a,b,c,M,N,K);}
#endif
