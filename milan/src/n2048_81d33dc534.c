/* Terry-Ding, MIT. Across all corresponding pairs of B columns,
   measure the squared distance of their magnitudes before packing.
   This limits aligned growth even when the signs differ along K. */
/* Terry-Ding, MIT. A mixed packed/raw top schedule needs 35
   private slots. Watch eight direct depths of all four middle B
   quadrants during projection. The encoded f-e panel has double weight. */
/* Terry-Ding, MIT. Normalize the leaf risk tests by the squared
   coefficient norms of all three enclosing transforms. A direct
   quartet of two adjacent rows has eight entries. */
/* Terry-Ding, MIT. As in our work/theory/readports/BASIS.md and
   N512 basis/nested.c, change coordinates on the top K axis with
   Q = {{1,-1},{0,1}}. P5 and P3/P4 each have a half weight.
   Temporarily pack P2's left operand in unused lower C rows. */
/* Terry-Ding, MIT. Route four result quadrants straight to the output.
   Keep independent K-half, parity, phase energy and phase L1 checks.
   Accumulate contiguous 64-depth groups without cross-phase blends. */
/* Terry-Ding (MIT). Check remaining input energy on every line and
   monitor the squared magnitudes of S2 row pairs in every packed leaf.
   This also covers the direct depths omitted from paired self-products. */
/* Terry-Ding (MIT). Join both packed A transforms and compute all
   seven row corrections together. C12 holds S3 until P6 starts.
   The first two rows of P1, P5 and P7 use direct dot products.
   Correction transport follows our earlier row.py, credit to kamenlevi,
   Fieldnote Research #30364 and aviad12g #34328 (MIT). */
/* Terry-Ding, MIT. N2048, based on our #48504. Every K-half pair contributes
   to a row or column energy and its operand peak during top packing.
   Private scratch advice only. Binary64 retry with subnormal support.
   Recovery follows our tree29 control and #41747. Earlier credits follow.
   SohaibAli9 (MIT, 2026) #46839, Wave 66, 59, 37, 29, 22 and 21.
   Packed S1 and row corrections, CR-98 combine, 2x32 scheduling, deferred
   corrections from kamenlevi #30362 and #34571 (MIT). Prior page work
   by saatvik-viniak #38500 (MIT) did not carry over to caller buffers.
   Lexovian #35547 (WERR), isultanov #34583, Violet_Turner #35570,
   Alerdd #34389 and saatvik-viniak #29926 (MIT), derived from tcb_dna
   #28125 and #26414 with the scale-check idea of kamenlevi #29318. */
/*! MIT License
Copyright (c) 2026 AutoPrize & Contributors (sgemm-claude, muatfan-Najm, CubeJerry, rpinho, zianyan)
Copyright (c) 2026 the authors of the upstream entries credited above (tcb_dna, saatvik-viniak, kamenlevi)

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
#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <sys/mman.h>
#endif
/* Binary64 retry. Copy subnormal significands in integer form so DAZ
   cannot discard the inputs and FTZ cannot discard the output. */
static inline __attribute__((always_inline)) double widen(const float*p){
unsigned b;__builtin_memcpy(&b,p,4);
unsigned m=b&0x7fffffffu;
return m>=0x800000u?(double)*p:(b>>31?-0x1p-149:0x1p-149)*m;
}
static inline __attribute__((always_inline)) float round32(double d){
if(__builtin_fabs(d)>=0x1p-126)return(float)d;
#if defined(__x86_64__)
unsigned m=(unsigned)_mm_cvtsd_si32(_mm_set_sd(__builtin_fabs(d)*0x1p149));
if(d<0)m|=0x80000000u;
float f;__builtin_memcpy(&f,&m,4);return f;
#else
return(float)d;
#endif
}
static __attribute__((noinline,optimize("no-associative-math"))) void gemm_fallback(
const float*restrict A,const float*restrict B,float*restrict C,int M,int N,int K){
if(M<=0||N<=0)return;
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
if(M==2048&&N==2048&&K==2048){
typedef __m256d D;
_Alignas(64) double p[2048][12];
for(int j=0;j<N;j+=12){
int x=j>N-12?N-12:j;
for(int k=0;k<K;++k)for(int t=0;t<12;++t)p[k][t]=widen(B+k*N+x+t);
for(int i=0;i<M;i+=4){
D s[4][3]={};
for(int k=0;k<K;++k){
D y=_mm256_load_pd(p[k]),z=_mm256_load_pd(p[k]+4),q=_mm256_load_pd(p[k]+8);
_Pragma("GCC unroll 4") for(int t=0;t<4;++t){
D a=_mm256_set1_pd(widen(A+(i+t)*K+k));
s[t][0]=_mm256_fmadd_pd(a,y,s[t][0]);s[t][1]=_mm256_fmadd_pd(a,z,s[t][1]);s[t][2]=_mm256_fmadd_pd(a,q,s[t][2]);
}
}
for(int t=0;t<4;++t)for(int u=0;u<12;++u)C[(i+t)*N+x+u]=round32(s[t][u/4][u%4]);
}
}
return;
}
#endif
for(int i=0;i<M;++i)for(int j=0;j<N;++j){
double d=0;
for(int k=0;k<K;++k)d+=widen(A+(size_t)i*K+k)*widen(B+(size_t)k*N+j);
C[(size_t)i*N+j]=round32(d);
}
}
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
#define H 128
#define LD2 1040
#define PAD_STRIDE 32
#define CP(k) ((k)*4272)
#define DN CP(8)
#define RT CP(4)
_Static_assert(RT*sizeof(float)==68352,"U3");
#define PBUF 68368
_Static_assert(PBUF % 16==0&&2*DN<=PBUF,"PBUF");
#define SAQ (H * H + 176)
_Static_assert(SAQ % 16==0&&3*SAQ+H*H+32<=PBUF,"SAQ");
#define PANEL 4240
_Static_assert(PANEL>=4128&&PANEL % 16==0&&16*PANEL<=PBUF,"PANEL");
#define BUF __attribute__((aligned(64)))
#define AI static inline __attribute__((always_inline))
#define NH static __attribute__((noinline,hot,aligned(64)))
#define NHC static __attribute__((noinline,noclone,hot,aligned(64)))
#define VL _mm256_load_ps
#define VLU _mm256_loadu_ps
#define VS _mm256_store_ps
#define VSU _mm256_storeu_ps
#define VST _mm256_stream_ps
#define VA _mm256_add_ps
#define VD _mm256_sub_ps
#define VM _mm256_mul_ps
#define PF0(p) _mm_prefetch((const char *)(p),_MM_HINT_T0)
#define PF1(p) _mm_prefetch((const char *)(p),_MM_HINT_T1)
typedef __m256 V;
#define NB 35
static union {
struct {
float xi_[H+8] BUF;
float ne_[32] BUF;
float ny_[H/32][32] BUF;
float x31[7][H+16] BUF;float ap_[H*H+64-7*(H+16)] BUF;
float x1[7][H+16] BUF;
float x2[H+8] BUF,x4[H+8] BUF,x3[H+8] BUF,x7[H+8] BUF;
float b[NB][PBUF] BUF;
}s;
char _hp[10485760];
}AR __attribute__((aligned(2097152)));
_Static_assert(sizeof AR.s<=sizeof AR._hp,"arena");
#define POOL (AR.s)
#define xi (AR.s.xi_)
#define ne_buf (AR.s.ne_)
#define ny (AR.s.ny_)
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
#define T5_STD(A,O) T5_ROWS(A,#O "(%[xs])","32+" #O "(%[xs])") LDY(#O "(%[ys])",8) LDY("32+" #O "(%[ys])",9) SUBY(8,14,10) SUBY(9,15,11) STY(10,#O "(%[ys])") STY(11,"32+" #O "(%[ys])")
NH void first_panel_dual(float *out,float *panel,float *py,float *bias,const float *a) {
_Pragma("GCC unroll 1")
for (int h=0;h<32;h+=16) {
const float *ap=a,*xp=panel+32+4*h,*xs=panel+h;
float *yp=py+32+4*h,*ys=py+h;
uint64_t gc=8;
__asm__ __volatile__(
ZXY(1) ZXY(0) ZXY(2) ZXY(3) ZXY(5) ZXY(4) ZXY(7) ZXY(6)
".p2align 6\n\t.nops 32\n\t1:\n\t"
T5_ROWS(64,"0(%[xp])","64(%[xp])")
LDY("0(%[yp])",8) LDY("64(%[yp])",9) SUBY(8,14,10) SUBY(9,15,11)
STY(10,"0(%[yp])") STY(11,"64(%[yp])")
"vmovaps %%ymm14,%%ymm8\n\tvmovaps %%ymm15,%%ymm9\n\t"
T5_ROWS(68,"32(%[xp])","96(%[xp])")
LDY("32(%[yp])",12) LDY("96(%[yp])",13)
FNMA(8,14,4) FNMA(9,15,5) SUBY(12,14,12) SUBY(13,15,13)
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
NH void first_panel(float *out,const float *ap,float *dst,float *bias) {
float *d=dst+32;
unsigned long gc=8;
__asm__ __volatile__(
ZXY(0) ZXY(1) ZXY(2) ZXY(3) ZXY(4) ZXY(5) ZXY(6) ZXY(7) ZXY(8) ZXY(9) ZXY(10) ZXY(11)
".p2align 6\n\t.nops 32\n\t1:\n\t"
"prefetcht0 1920(%[d])\n\t"
"prefetcht0 1984(%[d])\n\t"
FP_BLK(64,96,0,64,256,320)
"prefetcht0 2048(%[d])\n\t"
"prefetcht0 2112(%[d])\n\t"
FP_BLK(0,32,-128,-96,-64,-32)
"prefetcht0 2176(%[d])\n\t"
"prefetcht0 2240(%[d])\n\t"
BC("68(%[ap])",12) BC("100(%[ap])",13)
FP_P2(32,96,0,64,0,4,1,5,8,9)
FP_P2(288,352,256,320,2,6,3,7,10,11)
"prefetcht0 2304(%[d])\n\t"
"prefetcht0 2368(%[d])\n\t"
FP_BLK(4,36,128,160,192,224)
"addq $512,%[d]\n\taddq $8,%[ap]\n\ttestb $32,%b[ap]\n\tjz 1b\n\taddq $96,%[ap]\n\tdecl %k[gc]\n\tjnz 1b\n\t"
STY(8,"0(%[bias])") STY(9,"32(%[bias])") STY(10,"64(%[bias])") STY(11,"96(%[bias])")
STY(0,"0(%[out])") STY(1,"32(%[out])") STY(2,"64(%[out])") STY(3,"96(%[out])")
STY(4,"128(%[out])") STY(5,"160(%[out])") STY(6,"192(%[out])") STY(7,"224(%[out])")
: [ap]"+&r"(ap),[d]"+&r"(d),[gc]"+&r"(gc)
: [out]"r"(out),[bias]"r"(bias)
: CLOB16);
__asm__ volatile("jmp 1f\n\t.skip 3840,0xcc\n1:");}
#undef FP_BLK
#undef FP_P2
#define NEXT_XI BC("8(%[x])",14) BC("12(%[x])",15)
/*! tcb_dna: the same tile,also fetching every other line of q into L2;the adjacent-line prefetcher may bring the rest */
#define PFQ "prefetcht1 0(%[q])\n\tprefetcht1 128(%[q])\n\tprefetcht1 256(%[q])\n\tprefetcht1 384(%[q])\n\taddq $512,%[q]\n\t"
#define E5_ST1(R,O) STY(R,#O "(%[c])")
#define E5_STD(R,O) STY(R,#O "(%[d])")
#define E5_ADDC(R,O) "vaddps " #O "(%[c]),%%ymm" #R ",%%ymm" #R "\n\t"
#define E5_ADDD(R,O) "vaddps " #O "(%[d]),%%ymm" #R ",%%ymm" #R "\n\t"
#define EPI5_ALL(E) E(0,0) E(1,32) E(4,128) E(5,160) E(2,64) E(3,96) E(6,192) E(7,224)
#define EPI5_ADD1 EPI5_ALL(E5_ADDC) EPI5_ALL(E5_ST1)
#define U3_PAIR(R,O,S,P,HOIST)\
LDY(#O "+68352(%[d])",12) LDY(#P "+68352(%[d])",13) ADDY(12,R,14) ADDY(13,S,15) E5_ADDD(R,O) E5_ADDD(S,P)\
STY(14,#O "+68352(%[c])") STY(15,#P "+68352(%[c])") HOIST E5_STD(R,O) E5_STD(S,P)\
ADDY(12,R,R) ADDY(13,S,S) STY(R,#O "+68352(%[d])") STY(S,#P "+68352(%[d])")
#define EPI_U3 EPI5_ALL(E5_ADDC) U3_PAIR(0,0,1,32,"") U3_PAIR(4,128,5,160,"") U3_PAIR(2,64,3,96,"")\
U3_PAIR(6,192,7,224,BC("0(%[x])",14) BC("4(%[x])",15))
/*! tcb_dna: the four 2x32 tiles with a searched instruction order;arithmetic and its order per value are unchanged */
#define COMMA_ ,
#define W3 "%{vex3%} "
#define W4 "%{disp32%} "
#define W5 "%{vex3%} %{disp32%} "
/*! tcb_dna: tile loops with fixed registers: b rax,a rdx,x rdi,c rsi,ne rcx,next panel r8 (step r11),second output or second fetch rbx,
* tiles r9,turns r10;accumulators 8..15. The last of the 32 groups is merged with the change to the next tile. */
#define L(B,o,r) "vmovaps " #B "+" #o "(%%rax),%%ymm" #r "\n\t"
#define B(O,o,r) "vbroadcastss " #O "+" #o "(%%rdx),%%ymm" #r "\n\t"
#define BL(O,o,r) BL1(O) B(O,o,r)
#define BL1(O) BL_##O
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
#define RMOV(a,b) "vmovaps %%ymm" #a ",%%ymm" #b "\n\t"
#define RINIT R(0,%%rcx,8) R(32,%%rcx,9) R(64,%%rcx,10) R(96,%%rcx,11) F(H,(%%r8,%%r11)) F(H,(%%r8)) "leaq (%%r8,%%r11,2),%%r8\n\t" RMOV(8,12) RMOV(9,13) RMOV(10,14) RMOV(11,15)
#define IN8(x,a,b,c,d) D(x,2,a) D(x,3,b) D(x,4,c) D(x,5,d)
#define IN_ Q(0,0) Q(4,1) R(0,%%rcx,2) R(32,%%rcx,3) R(64,%%rcx,4) R(96,%%rcx,5) F(H,(%%r8,%%r11)) F(H,(%%r8)) "leaq (%%r8,%%r11,2),%%r8\n\t" IN8(0,8,9,10,11) IN8(1,12,13,14,15)
#define INC_ F(t0,(%%rsi)) F(t0,64(%%rsi)) F(t0,128(%%rsi)) F(t0,192(%%rsi))
#define T4_(PAD,G,G0,Z) "movl $8,%%r10d\n\tjmp 1f\n\t.p2align 8\n\t.nops 128+" #PAD "\n\t1:\n\t" G0(-512,0) "2:\n\t" G(-512,0,0,8) G(0,8,512,16) G(512,16,1024,24)\
"decl %%r10d\n\tjz 3f\n\t" G(1024,24,1536,128) "addq $128,%%rdx\n\taddq $2048,%%rax\n\tjmp 2b\n\t.p2align 4,0x90\n\t3:\n\t" Z(1024,24) "addq $-14336,%%rax\n\taddq $128,%%rdx\n\t" EN_(8)
#define EN_(n) "addq $8,%%rdi\n\taddq $256,%%rsi\n\t" QS_ "leaq (%%r8,%%r11,2),%%r8\n\tmovl $" #n ",%%r10d\n\tdecl %%r9d\n\tjnz 1b\n\t"
#define TF_(NAME,INI,LOOP,QA,QV) static __attribute__((noinline,hot,aligned(256))) void NAME(const float *b,const float *ne,float *c,QA const float *next,int ldb,const float *a,const float *x,unsigned long ic) {\
register const float *pf __asm__("r8")=next?next:b;register unsigned long st __asm__("r11")=next?(unsigned long)ldb*4:0,n __asm__("r9")=ic,gc __asm__("r10");const float *q=QV;b+=160;\
__asm__ __volatile__(INI LOOP : "+a"(b),"+d"(a),"+D"(x),"+S"(c),"+b"(q),"+r"(pf),"+r"(n),"=&r"(gc) : "c"(ne),"r"(st):CLOB16);}
#define G0(X,Y,U,V) L(X,0,4)L(X,32,5)A(4,1,6)A(3,5,7)M(7,6,8)A(4,0,4)A(5,2,5)L(X,64,6)L(X,96,7)M(5,4,12)A(7,3,4)A(6,1,5)M(5,4,9)B(Y,0,4)B(Y,32,5)A(7,2,7)A(6,0,6)M(7,6,13)L(X,-64,6)L(X,-32,7)\
M(4,6,10)M(5,6,14)M(5,7,15)M(7,4,11)L(X,-128,6)M(4,6,8)M(5,6,12)L(X,-96,6)M(5,6,13)M(6,4,9)L(X,288,4)L(X,256,5)W3 A(0,5,6)A(4,3,7)A(2,4,4)A(1,5,5)M(6,4,14)M(5,7,10)\
L(X,352,4)L(X,320,6)A(4,2,2)A(6,0,0)B(Y,36,5)L(X,128,7)A(6,1,1)A(3,4,3)M(2,0,15)M(3,1,11)L(X,160,2)B(Y,4,3)B(V,100,0)B(V,68,1)L(X,192,4)M(7,3,8)M(7,5,12)M(3,2,9)M(2,5,13)\
M(3,4,10)M(5,4,14)B(V,96,2)L(X,224,4)M(4,5,15)M(4,3,11)B(V,64,3)
#define H0(X,Y) B(Y,100,0) B(Y,68,1) B(Y,96,2) B(Y,64,3)
#define Z0(X,Y) L(X,0,4)L(X,32,5)A(4,0,6)A(4,1,7)A(5,2,4)M(4,6,12)L(X,96,4)L(X,64,6)A(5,3,5)M(7,5,8)A(3,4,5)A(6,1,7)M(5,7,9)A(4,2,5)W3 A(6,0,6)M(5,6,13)B(Y,32,7)L(X,-64,4)W4 B(Y,0,6)\
M(7,4,14)M(6,4,10)F(t0,448(%%rsi))L(X,-128,4)F(t0,256(%%rsi))L(X,-32,5)M(4,7,12)M(5,7,15)M(6,5,11)M(4,6,8)W3 L(X,-96,5)M(5,7,13)M(5,6,9)L(X,288,5)L(X,256,4)A(1,4,6)\
A(4,0,7)A(3,5,4)M(4,6,10)L(X,320,4)A(5,2,5)W3 L(X,352,6)M(5,7,14)W3 A(6,3,7)F(t0,320(%%rsi))A(4,1,3)A(4,0,5)A(2,6,0)F(t0,384(%%rsi))L(X,160,4)M(7,3,11)L(X,192,3)B(Y,36,6)\
M(6,4,13)B(Y,4,1)M(6,3,14)S(160,%%rsi,13)L(X,128,2)M(2,6,12)W3 S(192,%%rsi,14)M(1,3,10)L(X,224,3)M(2,1,8)M(3,6,15)M(4,1,9)S(128,%%rsi,12)\
W3 S(32,%%rsi,9)R(32,%%rcx,9)M(1,3,11)S(0,%%rsi,8)S(96,%%rsi,11)M(0,5,15)R(96,%%rcx,11)RMOV(9,13)R(0,%%rcx,8)S(64,%%rsi,10)R(64,%%rcx,14)\
RMOV(8,12)RMOV(14,10)W3 S(224,%%rsi,15)RMOV(11,15)
#undef H
#define H t0
#define QS_ ""
TF_(p128_store,RINIT INC_,T4_(16,G0,H0,Z0),,0)
#undef H
#undef QS_
#define l(o,r) "vmovaps " #o "(%rdi),%ymm" #r "\n"
#define b(o,r) "vbroadcastss " #o "(%rcx),%ymm" #r "\n"
#define t(o,r) "vmovaps %ymm" #r "," #o "(%rdx)\n"
#define m(a,b,c) "vfmadd231ps %ymm" #a ",%ymm" #b ",%ymm" #c "\n"
#define a(a,b,c) "vaddps %ymm" #a ",%ymm" #b ",%ymm" #c "\n"
#define x(a,b,c) "vmulps %ymm" #a ",%ymm" #b ",%ymm" #c "\n"
#define z(d) "vxorps %xmm" #d ",%xmm" #d ",%xmm" #d "\n"
#define v3 "{vex3} "
#define d4 "{disp32} "
__asm__(".text\n"
".p2align 7\np128_snbq_:\nadd $320,%rdi\n"z(8)z(12)z(9)z(13)z(10)z(14)z(11)z(15)".byte 0xe9\n.long 1f-.-4\n.fill 46,1,0xcc\n1:\nmovl $8,%eax\n"b(96,0)b(100,1)b(68,2)d4 b(64,3)"2:\n"l(-192,4)l(-160,5)a(3,5,6)v3 a(4,2,7)m(7,6,8)a(5,0,5)a(4,1,4)v3 d4 l(-128,6)l(-96,7)m(4,5,12)v3 a(2,6,4)a(7,3,5)m(4,5,9)d4 b(0,5)b(32,4)v3 a(6,1,6)v3 a(0,7,7)m(7,6,13)v3 l(-256,6)m(6,5,10)m(4,6,14)l(-224,7)m(7,5,11)m(4,7,15)l(-320,6)l(-288,7)m(6,4,12)m(6,5,8)m(7,5,9)m(7,4,13)v3 l(64,7)l(96,6)v3 a(7,1,5)v3 a(2,7,4)a(6,3,7)a(6,0,6)m(5,6,14)l(128,5)a(5,1,1)v3 l(160,6)v3 a(6,0,0)a(6,3,3)d4 b(4,6)v3 a(5,2,2)d4 l(-32,5)m(4,7,10)m(0,1,15)m(2,3,11)l(32,3)v3 l(-64,1)b(36,4)b(104,0)m(6,1,8)m(1,4,12)m(6,5,9)m(5,4,13)l(0,7)m(6,7,10)b(108,1)b(76,2)m(7,4,14)m(3,4,15)m(3,6,11)d4 b(72,3)"4:\n"l(320,4)l(352,5)a(3,5,6)v3 a(4,2,7)m(7,6,8)a(5,0,5)a(4,1,4)v3 d4 l(384,6)l(416,7)m(4,5,12)v3 a(2,6,4)a(7,3,5)m(4,5,9)d4 b(8,5)b(40,4)v3 a(6,1,6)v3 a(0,7,7)m(7,6,13)v3 l(256,6)m(6,5,10)m(4,6,14)l(288,7)m(7,5,11)m(4,7,15)l(192,6)l(224,7)m(6,4,12)m(6,5,8)m(7,5,9)m(7,4,13)v3 l(576,7)l(608,6)v3 a(7,1,5)v3 a(2,7,4)a(6,3,7)a(6,0,6)m(5,6,14)l(640,5)a(5,1,1)v3 l(672,6)v3 a(6,0,0)a(6,3,3)d4 b(12,6)v3 a(5,2,2)d4 l(480,5)m(4,7,10)m(0,1,15)m(2,3,11)l(544,3)v3 l(448,1)b(44,4)b(112,0)m(6,1,8)m(1,4,12)m(6,5,9)m(5,4,13)l(512,7)m(6,7,10)b(116,1)b(84,2)m(7,4,14)m(3,4,15)m(3,6,11)d4 b(80,3)l(832,4)l(864,5)a(3,5,6)v3 a(4,2,7)m(7,6,8)a(5,0,5)a(4,1,4)v3 d4 l(896,6)l(928,7)m(4,5,12)v3 a(2,6,4)a(7,3,5)m(4,5,9)d4 b(16,5)b(48,4)v3 a(6,1,6)v3 a(0,7,7)m(7,6,13)v3 l(768,6)m(6,5,10)m(4,6,14)l(800,7)m(7,5,11)m(4,7,15)l(704,6)l(736,7)m(6,4,12)m(6,5,8)m(7,5,9)m(7,4,13)v3 l(1088,7)l(1120,6)v3 a(7,1,5)v3 a(2,7,4)a(6,3,7)a(6,0,6)m(5,6,14)l(1152,5)a(5,1,1)v3 l(1184,6)v3 a(6,0,0)a(6,3,3)d4 b(20,6)v3 a(5,2,2)d4 l(992,5)m(4,7,10)m(0,1,15)m(2,3,11)l(1056,3)v3 l(960,1)b(52,4)b(120,0)m(6,1,8)m(1,4,12)m(6,5,9)m(5,4,13)l(1024,7)m(6,7,10)b(124,1)b(92,2)m(7,4,14)m(3,4,15)m(3,6,11)d4 b(88,3)"decl %eax\nje 3f\n"l(1344,4)l(1376,5)a(3,5,6)v3 a(4,2,7)m(7,6,8)a(5,0,5)a(4,1,4)v3 d4 l(1408,6)l(1440,7)m(4,5,12)v3 a(2,6,4)a(7,3,5)m(4,5,9)d4 b(24,5)b(56,4)v3 a(6,1,6)v3 a(0,7,7)m(7,6,13)v3 l(1280,6)m(6,5,10)m(4,6,14)l(1312,7)m(7,5,11)m(4,7,15)l(1216,6)l(1248,7)m(6,4,12)m(6,5,8)m(7,5,9)m(7,4,13)v3 l(1600,7)l(1632,6)v3 a(7,1,5)v3 a(2,7,4)a(6,3,7)a(6,0,6)m(5,6,14)l(1664,5)a(5,1,1)v3 l(1696,6)v3 a(6,0,0)a(6,3,3)d4 b(28,6)v3 a(5,2,2)d4 l(1504,5)m(4,7,10)m(0,1,15)m(2,3,11)l(1568,3)v3 l(1472,1)b(60,4)b(224,0)m(6,1,8)m(1,4,12)m(6,5,9)m(5,4,13)l(1536,7)m(6,7,10)b(228,1)b(196,2)m(7,4,14)m(3,4,15)m(3,6,11)d4 b(192,3)"add $128,%rcx\nadd $2048,%rdi\njmp 2b\n.fill 5,1,0x90\n3:\n"l(1344,4)l(1376,5)v3 a(5,3,6)a(2,4,7)m(6,7,8)a(5,0,5)a(4,1,4)v3 l(1440,7)v3 d4 l(1408,6)m(5,4,12)v3 a(6,2,4)a(7,3,5)m(5,4,9)a(7,0,7)d4 b(24,4)b(56,5)a(6,1,6)m(7,6,13)v3 l(1280,6)m(6,4,10)m(6,5,14)l(1312,6)m(6,4,11)m(6,5,15)v3 l(1216,6)v3 l(1248,7)m(6,4,8)m(6,5,12)m(7,5,13)m(7,4,9)v3 l(1600,4)l(1632,5)a(4,1,6)a(4,2,4)a(5,3,7)v3 a(0,5,5)m(5,6,14)l(1664,5)v3 a(5,1,1)v3 l(1696,6)a(0,6,0)v3 a(6,3,3)d4 b(28,6)v3 a(2,5,2)d4 l(1504,5)m(7,4,10)m(0,1,15)m(2,3,11)b(60,4)l(1472,1)v3 l(1568,3)b(224,0)m(1,6,8)m(1,4,12)l(1536,7)b(196,2)m(5,4,13)m(5,6,9)m(7,6,10)b(228,1)m(3,4,15)m(3,6,11)d4 b(192,3)m(7,4,14)l(-14528,4)l(-14496,5)"add $-14336,%rdi\n"v3 a(4,2,7)v3 a(5,3,6)t(0,8)a(0,5,5)x(6,7,8)a(4,1,4)"add $128,%rcx\n"v3 d4 l(-128,6)l(-96,7)t(128,12)"add $256,%rdx\n"x(5,4,12)"movl $8,%eax\n"a(2,6,4)v3 t(-224,9)a(7,3,5)x(5,4,9)d4 b(0,4)b(32,5)v3 a(6,1,6)a(7,0,7)t(-96,13)x(7,6,13)l(-256,6)v3 t(-64,14)t(-192,10)x(6,4,10)x(6,5,14)v3 l(-288,7)l(-224,6)v3 t(-160,11)x(6,4,11)t(-32,15)x(6,5,15)v3 l(-320,6)m(6,4,8)m(6,5,12)m(7,5,13)m(4,7,9)l(96,5)v3 l(64,4)a(5,3,7)a(4,1,6)v3 a(4,2,4)a(5,0,5)m(5,6,14)l(128,5)l(160,6)a(5,2,2)a(5,1,1)v3 a(6,0,0)v3 a(6,3,3)d4 b(4,6)d4 l(-32,5)m(4,7,10)m(3,2,11)m(0,1,15)v3 l(32,3)l(-64,1)b(36,4)b(104,0)m(1,6,8)m(1,4,12)l(0,7)m(6,5,9)m(4,5,13)m(3,6,11)m(3,4,15)m(7,4,14)m(7,6,10)b(108,1)b(76,2)d4 b(72,3)"decl %r9d\njne 4b\nret\n"
);
#undef l
#undef b
#undef t
#undef m
#undef a
#undef x
#undef z
#undef v3
#undef d4
void p128_snb_(const float*,const float*,float*,const float*,const float*,unsigned long,const float*);
void p128_snbq_(const float*,const float*,float*,const float*,const float*,unsigned long,const float*,const float*);
#define p128_snb(b,ne,c,nx,l,a,x,i) p128_snb_(b,ne,c,a,x,i,nx)
#define p128_snbq(b,ne,c,qq,nx,l,a,x,i) p128_snbq_(b,ne,c,a,x,i,nx,qq)
#define G2(X,Y,U,V) L(X,0,4)L(X,32,5)A(4,1,6)A(5,3,7)M(7,6,8)A(4,2,4)A(5,0,5)L(X,64,6)L(X,96,7)M(5,4,12)A(7,3,4)A(6,1,5)M(4,5,9)B(Y,0,4)B(Y,32,5)A(7,0,7)A(6,2,6)M(7,6,13)\
L(X,-64,6) L(X,-32,7) M(6,5,14) M(6,4,10) M(7,5,15) M(7,4,11) L(X,-128,6) L(X,-96,7) M(6,5,12) M(6,4,8) M(7,4,9) M(7,5,13) L(X,256,4) A(4,2,5) A(4,1,4) L(X,288,6)\
W3 A(6,3,7) A(6,0,6) M(6,5,14) M(7,4,10) L(X,352,4) L(X,320,5) W3 A(4,0,0) A(5,2,2) B(Y,36,6) L(X,128,7) A(5,1,1) A(4,3,3) M(3,1,11) M(0,2,15) L(X,160,2) B(Y,4,3)\
B(V,96,0) B(V,68,1) L(X,192,4) M(7,3,8) M(7,6,12) M(2,3,9) M(2,6,13) M(4,6,14) M(4,3,10) B(V,100,2) L(X,224,4) M(4,3,11) M(4,6,15) B(V,64,3)
#define H2(X,Y) B(Y,96,0) B(Y,68,1) B(Y,100,2) B(Y,64,3)
#define Z2(X,Y) L(X,0,4) L(X,32,5) A(1,4,6) A(2,4,4) A(5,3,7) M(7,6,8) L(X,96,7) A(5,0,5) M(5,4,12) W3 A(7,3,4) W3 L(X,64,6) W3 A(6,1,5) A(0,7,7) M(4,5,9) W3 A(2,6,6) B(Y,0,4) M(7,6,13) W3 L(X,-32,7) W4 B(Y,32,5) M(5,7,15) F(t0,256(%%rsi)) L(X,-64,6) M(5,6,14) M(6,4,10) L(X,-96,6) M(4,7,11) F(t0,320(%%rsi)) L(X,-128,7) M(5,7,12) M(4,6,9) M(6,5,13) L(X,288,6) W3 L(X,256,5) M(7,4,8) A(0,6,7) F(t0,384(%%rsi)) W3 A(2,5,4) M(4,7,14) A(3,6,6) A(5,1,7) L(X,352,5) W3 A(0,5,4) A(5,3,3) L(X,320,0) L(X,128,5) M(7,6,10) A(1,0,6) A(2,0,2) L(X,160,0) M(4,2,15) R(32,%%rcx,7) M(6,3,11) F(H,(%%r8,%%r11)) B(Y,36,3) L(X,192,6) F(t0,448(%%rsi)) W3 L(X,224,4) M(3,5,12) B(Y,4,1) W3 P(128,%%rsi,12) F(H,(%%r8)) M(4,1,11) M(6,1,10) Q(12,2) M(1,5,8) P(0,%%rsi,8) W3 R(96,%%rcx,5) P(224,%%rsi,15) M(0,1,9) M(6,3,14) W3 P(32,%%rsi,9) W3 R(0,%%rcx,1) S(0,%%rsi,8) Q(8,6) S(32,%%rsi,9) W3 S(128,%%rsi,12) D(6,1,8) M(0,3,13) W3 P(192,%%rsi,14) P(64,%%rsi,10) W3 P(160,%%rsi,13) W3 S(160,%%rsi,13) W3 P(96,%%rsi,11) S(64,%%rsi,10) R(64,%%rcx,0) S(192,%%rsi,14) M(4,3,15) S(224,%%rsi,15) D(6,0,10) D(6,7,9) D(2,0,14) D(2,5,15) D(2,7,13) W3 D(2,1,12) S(96,%%rsi,11) D(6,5,11)
#undef H
#define H t1
#define QS_ ""
TF_(p128_add,IN_ INC_,T4_(13,G2,H2,Z2),,0)
#undef H
#undef QS_
#define G3(X,Y,U,V) W3 L(X,0,4)W3 L(X,32,5)A(4,1,6)W3 A(5,3,7)A(5,0,5)A(4,2,4)M(7,6,8)W3 L(X,64,6)L(X,96,7)M(5,4,12)A(7,3,4)W3 A(6,1,5)M(4,5,9)A(7,0,4)BL(Y,0,5)B(Y,32,7)\
W3 A(6,2,6) M(4,6,13) L(X,-64,4) L(X,-32,6) M(4,5,10) M(4,7,14) M(6,7,15) M(6,5,11) L(X,-128,4) M(4,7,12) M(4,5,8) L(X,-96,4) M(4,5,9) M(4,7,13) W3 L(X,256,4) W3 A(4,1,5)\
A(4,2,4) W3 L(X,288,6) A(6,0,7) W3 A(6,3,6) M(6,5,10) W3 L(X,320,5) L(X,352,6) W3 A(6,3,3) A(6,0,6) M(7,4,14) B(V,96,0) W3 L(X,128,4) A(5,2,2) A(5,1,1) M(6,2,15)\
M(3,1,11) L(X,160,2) B(Y,4,3) B(V,68,1) L(X,192,5) B(Y,36,6) M(4,3,8) M(4,6,12) M(2,3,9) M(2,6,13) M(5,3,10) B(V,100,2) L(X,224,4) M(5,6,14) M(4,6,15) M(4,3,11) B(V,64,3)
#define H3(X,Y) B(Y,96,0) B(Y,68,1) B(Y,100,2) B(Y,64,3)
#define Z3(X,Y) L(X,0,4) W3 A(4,1,6) A(4,2,5) L(X,32,7) A(0,7,4) W3 A(3,7,7) M(7,6,8) M(5,4,12) W3 L(X,96,4) W3 A(4,3,7) A(0,4,6) L(X,64,5) A(1,5,4) M(7,4,9) A(5,2,5) W4 B(Y,32,7) B(Y,0,4) M(6,5,13) L(X,-64,5) M(5,7,14) W3 L(X,-32,6) M(4,6,11) M(6,7,15) L(X,-128,6) M(5,4,10) M(6,7,12) M(6,4,8) L(X,-96,5) M(4,5,9) M(5,7,13) L(X,256,4) A(4,2,7) W3 A(4,1,6) L(X,288,5) W3 A(5,0,4) W3 A(5,3,5) M(7,4,14) L(X,320,4) A(1,4,1) W3 L(X,352,7) W3 A(3,7,3) A(4,2,2) A(7,0,4) W3 L(X,128,7) B(Y,36,0) M(4,2,15) M(3,1,11) M(0,7,12) M(6,5,10) W3 L(X,224,4) B(Y,4,6) W3 L(X,160,2) L(X,192,1) M(6,7,8) R(68352,%%rbx,7) W3 A(7,8,3) M(6,2,9) S(68352,%%rsi,3) P(0,%%rbx,8) M(4,0,15) M(0,2,13) R(68480,%%rbx,3) M(1,0,14) M(4,6,11) A(7,8,2) W3 R(68384,%%rbx,7) W4 Q(8,4) W3 A(7,9,5) W3 S(68384,%%rsi,5) A(3,12,5) M(1,6,10) W3 P(128,%%rbx,12) W3 P(32,%%rbx,9) W3 S(32,%%rbx,9) W3 S(68352,%%rbx,2) S(0,%%rbx,8) W3 A(7,9,6) A(12,3,1) W3 R(68512,%%rbx,7) W3 S(128,%%rbx,12) W3 S(68384,%%rbx,6) W3 S(68480,%%rsi,5) R(68416,%%rbx,2) S(68480,%%rbx,1) A(7,13,5) W3 A(2,10,3) P(160,%%rbx,13) W3 S(160,%%rbx,13) P(64,%%rbx,10) A(13,7,6) S(68512,%%rsi,5) S(68512,%%rbx,6) R(68544,%%rbx,1) W3 S(68416,%%rsi,3) A(1,14,5) R(68448,%%rbx,7) A(2,10,0) A(7,11,6) S(68544,%%rsi,5) W4 Q(12,2) R(68576,%%rbx,5) W3 S(68416,%%rbx,0) W3 P(96,%%rbx,11) P(192,%%rbx,14) S(68448,%%rsi,6) A(1,14,3) A(5,15,6) P(224,%%rbx,15) W3 S(96,%%rbx,11) W3 R(0,%%rcx,0) W3 D(4,0,8) R(32,%%rcx,1) A(11,7,7) S(68544,%%rbx,3) P(256,%%rsi,8) W3 D(2,1,13) P(416,%%rsi,13) R(96,%%rcx,3) W3 S(68448,%%rbx,7) R(64,%%rcx,7) W3 D(2,0,12) P(384,%%rsi,12) S(68576,%%rsi,6) D(4,1,9) S(192,%%rbx,14) P(288,%%rsi,9) F(H,(%%r8,%%r11)) S(64,%%rbx,10) D(2,7,14) P(448,%%rsi,14) W3 A(5,15,6) D(4,3,11) P(352,%%rsi,11) W3 S(68576,%%rbx,6) D(4,7,10) S(224,%%rbx,15) W3 D(2,3,15) P(480,%%rsi,15) P(320,%%rsi,10) F(H,(%%r8))
#undef H
#define H t1
#define QS_ "addq $256,%%rbx\n\t"
TF_(p128_u3_,IN_ P(0,%%rsi,8)P(32,%%rsi,9)P(64,%%rsi,10)P(96,%%rsi,11)P(128,%%rsi,12)P(160,%%rsi,13)P(192,%%rsi,14)P(224,%%rsi,15),T4_(20,G3,H3,Z3),float *d COMMA_,d)
#undef H
#undef QS_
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
#undef BL
#undef BL1
#undef BL_0
#undef BL_8
#undef BL_16
#undef BL_24
#undef BL_128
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
#define p128_u3(b,ne,c,d,nx,l) p128_u3_(b,ne,c,d,nx,l,a11,xi,64)
#define H 128
#undef INIT8_512
#undef GR_WP
AI void sa_finish(float *dst,V a,V b) {
V t=VA(a,b);
__m128 l=_mm_add_ps(_mm256_castps256_ps128(t),_mm256_extractf128_ps(t,1));
_mm_storel_pi((__m64 *)dst,_mm_add_ps(_mm_shuffle_ps(l,l,0x88),_mm_shuffle_ps(l,l,0xdd)));
}
AI void sa_twins(float *dst,float *other,V p,V q) {
__m128 a=_mm_add_ps(_mm256_castps256_ps128(p),_mm256_extractf128_ps(p,1));
__m128 b=_mm_add_ps(_mm256_castps256_ps128(q),_mm256_extractf128_ps(q,1));
__m128 sums=_mm_add_ps(_mm_shuffle_ps(a,b,0x88),_mm_shuffle_ps(a,b,0xdd));
_mm_storel_pi((__m64 *)dst,sums);
_mm_storeh_pi((__m64 *)other,sums);
}
AI V sa_dot(V a,V b,V c) {
return _mm256_fmadd_ps(_mm256_shuffle_ps(a,b,0x88),_mm256_shuffle_ps(a,b,0xdd),c);
}
/* After P5, C12 is dead until P6. Store S3 there for P7.
 * A11 becomes S2, S1 becomes S4. Keep their biases separate. */
static V S2peak,risks;
static float capL,capR;static V Band;
_Static_assert(RT>=H*H+32,"packed S3, including speculative loads");
static __attribute__((noinline,hot,aligned(64),optimize("O2,no-associative-math")))
void sa_all(float *restrict a,float *restrict b,const float *restrict d,
            const float *restrict h,float *restrict s3) {
V peak={};
for(int r=0;r<H;r+=2){
V x={0},y={0},p={0},q={0},t={0},u1={0},u5={0};
_Pragma("GCC unroll 1")
for(int j=r*H;j<(r+2)*H;j+=32){
_Pragma("GCC unroll 2")
for(int i=j;i<j+32;i+=16){
V va=VL(a+i),vb=VL(a+i+8),vc=VL(b+i),vd=VL(b+i+8);
if(i!=j){u1=sa_dot(va,vb,u1);u5=sa_dot(vc,vd,u5);}
V l=VD(vc,va),u=VD(vd,vb);
V sq=_mm256_fmadd_ps(l,l,VM(u,u));peak=_mm256_max_ps(peak,sq);
if(i==j){
sq=VA(sq,_mm256_permute_ps(sq,0xb1));
sq=VA(sq,_mm256_permute_ps(sq,0x4e));
peak=_mm256_max_ps(peak,VM(sq,_mm256_set1_ps(.75f)));
}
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
sa_finish(POOL.x3+r,t,_mm256_setzero_ps());
}
S2peak=peak;
}
#define DOT7_LOAD(O,I) "prefetcht0 1024+" #O "(%[x],%[" #I "])\n\tprefetcht0 1024+" #O "(%[y],%[" #I "])\n\tprefetcht0 1024+" #O "(%[p],%[" #I "])\n\t" LDY(#O "(%[x],%[" #I "])",10) LDY("32+" #O "(%[x],%[" #I "])",11)
#define DOT7_DIFF(O,I,L) "vsubps " #O "(%[" #L "],%[" #I "]),%%ymm10,%%ymm10\n\tvsubps 32+" #O "(%[" #L "],%[" #I "]),%%ymm11,%%ymm11\n\t" STY(10,#O "(%[" #L "],%[" #I "])") STY(11,"32+" #O "(%[" #L "],%[" #I "])")
#define DOT7_PLAIN(O,D) DOT7_LOAD(O,i) BC(#D "(%[a])",12) BC("32+" #D "(%[a])",13) DOT7_DIFF(O,i,y) DOT7_DIFF(O,i,p) FMA(10,12,6) FMA(11,12,7) FMA(10,13,8) FMA(11,13,9)
#define DOT7_PAIR(O,H,F,E,R,S) DOT7_LOAD(O,j) FNMA(10,11,H) DOT7_DIFF(O,j,y) FNMA(10,11,F) DOT7_DIFF(O,j,p) FNMA(10,11,E) FMA(10,12,R) FMA(10,13,S) FMA(11,14,R) FMA(11,15,S)
#define DOT7_GROUP(O,D) DOT7_PLAIN(O,D) BC("64+" #D "(%[a])",12) BC("96+" #D "(%[a])",13) BC("68+" #D "(%[a])",14) BC("100+" #D "(%[a])",15) DOT7_PAIR(128+O,0,2,4,6,8) DOT7_PAIR(192+O,1,3,5,7,9) DOT7_PLAIN(256+O,4+D)
#define DOT7_STEP(D) DOT7_GROUP(-256,D) "addq $512,%[j]\n\taddq $512,%[i]\n\t"
static __attribute__((noinline,hot,aligned(256),optimize("O2"))) void packed_t23(
float *x,float *y,float *p,float *bias,const float *left,float *out) {
for (long half=0;half<2;++half) {
long i=256,j=192*half+256;
const float *a=left;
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
AI void vplus(float *d,const float *a,int n) {for (int i=0;i<n;i+=8) _mm256_store_ps(d+i,_mm256_add_ps(_mm256_load_ps(d+i),_mm256_load_ps(a+i)));}
AI void vminus(float *d,const float *a,int n) {for (int i=0;i<n;i+=8) _mm256_store_ps(d+i,_mm256_sub_ps(_mm256_load_ps(d+i),_mm256_load_ps(a+i)));}
/* Terry-Ding: the largest correction sums of all leaves, for A and for B. */
static __m256 KP,KQ;
AI float top8(__m256 v) {__m128 a=_mm_max_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1));a=_mm_max_ps(a,_mm_movehl_ps(a,a));return _mm_cvtss_f32(_mm_max_ss(a,_mm_movehdup_ps(a)));}
#define ROW2(F,c,n) do {F(c,n,32);F((c)+32,n,32);}while (0)
static float nS[4][32] __attribute__((aligned(64)));
static __attribute__((noinline,noclone,hot,aligned(256),optimize("O2"))) void packed256(
float *A,float *B,float *C,const float *next_b,int next_lb) {
float *a11=A,*a12=A+SAQ,*a21=A+2*SAQ,*a22=A+3*SAQ;
float *b12=B+4*PANEL,*b21=B+8*PANEL,*b22=B+12*PANEL;
float *c12=C+RT,*c21=C+DN,*c22=c21+RT,*x1=POOL.x1[0],*x5=POOL.x31[0];
for (int k=3;k>=0;--k) {
float *p=B+k*PANEL;
first_panel(C+CP(k),a11,p,p+4096);ROW2(vminus,C+CP(k),p+4096);
p128_snbq(p,p+4096,C+CP(k)+2*PAD_STRIDE,a21+(3-k)*63*128,k?p-PANEL:b12+3*PANEL,32,a11+2*H,x1+2,63);
}
for (int k=3;k>=0;--k) {
float *t=b12+k*PANEL;
first_panel(c22+CP(k),a21,t,ny[k]);
p128_store(t,ny[k],c22+CP(k)+2*PAD_STRIDE,k?t-PANEL:b22,32,a21+2*H,x5+2,63);
}
sa_all(a11,a21,a22,a12,c12);
for (int k=0;k<4;++k) {

packed_t23(b22+k*PANEL,b12+k*PANEL,B+k*PANEL,ny[k],c12,c21+CP(k));vplus(ny[k],B+k*PANEL+4096,32);
p128_store(B+k*PANEL,ne_buf,c21+CP(k)+2*PAD_STRIDE,k<3?b22+(k+1)*PANEL:a11+8,32,c12+2*H,POOL.x7+2,63);
}
/* P6 uses all three unpaid corrections. P3 returns P7's,
   P4 returns P5's, and P2 consumes P1's. Check before subtraction. */
for(int i=0;i<H;i+=8){
V d1=VL(x1+i),d5=VL(x5+i),d7=VL(POOL.x7+i),d2=VA(VL(POOL.x2+i),d1);
V d3=VL(POOL.x3+i),d4=VL(POOL.x4+i);
#define WATCH(v) KP=_mm256_max_ps(KP,_mm256_max_ps((v),-(v)))
WATCH(d2);WATCH(d3);WATCH(d4);WATCH(d5);WATCH(d7);WATCH(d1);
#undef WATCH
VS(xi+i,VA(VA(VL(xi+i),d1),VA(d5,d7)));
VS(POOL.x2+i,d2);VS(POOL.x3+i,VD(d3,d7));VS(POOL.x4+i,VD(d4,d5));
}
for (int k=3;k>=0;--k)
p128_u3(b12+k*PANEL,ny[k],C+CP(k),c21+CP(k),k?b12+(k-1)*PANEL:b22,32);

for (int k=0;k<4;++k) {
float *p=b22+k*PANEL;
p128_add(p,p+4096,c12+CP(k),k<3?p+PANEL:b21,32,a21,POOL.x3,64);
}
for (int k=0;k<4;++k) {
float *p=b21+k*PANEL;

first_panel_dual(C+CP(k),p,b12+k*PANEL,ny[k],a12);ROW2(vplus,C+CP(k),B+k*PANEL+4096);vplus(p+4096,B+k*PANEL+4096,32);
p128_add(p,p+4096,C+CP(k)+2*PAD_STRIDE,k<3?p+PANEL:a22,32,a12+2*H,POOL.x2+2,63);
}
for (int k=3;k>=0;--k)
p128_add(b12+k*PANEL,ny[k],c21+CP(k),k?b12+(k-1)*PANEL:next_b,k?32:next_lb,a22,POOL.x4,64);
for(int j=0;j<4;++j)for(int i=0;i<32;i+=8){V v=VL(ny[j]+i);KQ=_mm256_max_ps(KQ,_mm256_max_ps(v,-v));}
__asm__ volatile("jmp 1f\n\t.skip 64,0xcc\n1:");}
static union {float f[8][16][PBUF];char _hp[35651584];}TOP2 __attribute__((aligned(2097152)));
static int hp_init;
/*! tcb_dna: Zen finds an L1 way by a hash of address bits 12..19 and 20..27. Lines of one set with the same hash evict each other.
* PO/PS: which buffer sits where in the free list,optimised offline for the 343 products,one row per address of AR modulo 16 MB. */
static const unsigned char PO[8][35]={{14,9,4,5,30,2,10,21,19,23,3,20,29,11,34,17,0,26,32,33,1,15,12,28,22,25,24,6,31,13,7,18,16,8,27},
{11,13,18,2,31,23,21,14,24,17,22,16,26,0,5,33,6,28,29,27,20,15,12,1,34,4,9,10,19,30,25,7,32,8,3},
{29,22,27,7,15,9,34,13,28,16,0,5,14,3,1,4,12,25,32,30,33,11,19,6,2,21,18,23,24,31,8,10,17,26,20},
{3,34,28,1,14,10,15,6,8,20,9,11,23,27,7,0,32,2,13,30,18,17,4,22,21,25,5,24,12,19,31,29,16,33,26},
{2,23,5,3,8,26,12,18,34,13,16,14,9,15,10,19,25,17,21,0,30,29,28,22,32,33,4,31,7,11,1,20,24,6,27},
{22,0,32,29,19,15,11,26,16,21,3,12,1,25,23,9,24,34,14,28,5,13,27,4,30,2,18,6,10,20,8,17,33,7,31},
{14,0,24,22,7,26,11,3,15,1,28,6,29,9,2,17,5,31,18,32,8,25,34,23,19,4,27,13,16,12,10,20,30,33,21},
{22,19,13,23,20,12,7,31,15,21,17,4,10,8,16,1,9,2,34,27,11,5,26,24,14,32,28,6,29,18,25,0,30,3,33}},
PS[8][35]={{23,11,9,29,2,24,4,25,17,16,21,10,5,20,31,1,19,26,15,30,0,12,7,33,14,3,13,34,22,18,27,8,6,28,32},
{25,31,32,23,3,11,1,2,6,4,21,26,14,30,20,5,22,16,27,33,18,0,7,24,15,9,29,10,28,12,8,34,17,13,19},
{9,13,28,20,2,1,11,14,32,0,6,4,5,23,3,33,7,34,31,10,27,21,24,12,15,17,26,25,22,18,29,8,19,30,16},
{28,27,26,20,8,31,23,25,33,24,6,17,32,0,29,15,30,19,3,2,11,5,9,7,22,4,12,14,16,10,34,21,13,18,1},
{5,11,26,15,2,27,7,31,14,16,21,22,9,28,32,24,6,4,13,10,0,20,3,8,30,1,18,19,34,12,25,29,23,17,33},
{9,6,7,8,11,3,1,14,18,13,27,17,22,32,0,16,5,30,31,23,26,4,20,12,34,28,10,2,21,15,25,24,33,19,29},
{3,7,17,16,32,18,0,29,5,10,1,21,23,27,11,15,20,13,26,12,19,4,14,30,25,28,9,34,24,31,22,8,6,2,33},
{22,31,29,12,3,30,1,17,21,6,4,28,26,2,10,11,24,32,18,16,9,15,25,27,33,8,19,0,7,34,23,5,13,20,14}};
static float *FL[NB];
static int FN;
AI float *get(void) {return FL[--FN];}
AI void put(float *p) {if ((uintptr_t)p-(uintptr_t)AR.s.b<sizeof AR.s.b) FL[FN++]=p;}
static float *OA[7],*OB[7],*OP[7];
AI int ia(int i,int j) {return ((i >> 7)*2+((j >> 7) & 1))*SAQ+(i & 126)*H+((j & 64)?0:16)+4*(j & 63);}
AI int blk(int i,int j,int nb) {return nb==2?(i >> 8)*2+(j >> 8):((i >> 9)*2+(j >> 9))*4+((i >> 8) & 1)*2+((j >> 8) & 1);}
AI void wr(float *p,V v,const int nt) {if (nt) VST(p,v);else VS(p,v);}
AI void sum4(V a,V b,V c,V d,V *r,const int bs,const int lvl1) {
const V half=_mm256_set1_ps(0.5f);
if (!bs) {r[0]=VA(c,d);r[1]=VD(r[0],a);r[2]=VD(a,c);r[3]=VM(VD(b,r[1]),half);}
else {r[0]=VD(b,a);r[1]=VD(d,r[0]);r[2]=VD(d,b);r[3]=lvl1?VM(VD(r[1],c),half):VM(VD(c,r[1]),half);}
}
#define PFS 2
#undef PFS
#define PFS 1
#define PFX(p) do {const float *p_ = (p);PF1(p_);PF1(p_ + qd); }while (0)
#define S4(p,r) sum4(VLU(p),VLU((p) + h),VLU((p) + qd),VLU((p) + qd + h),r,bs,nt)
#define W4(o,r) do {wr(d0 + (o),(r)[0],nt);wr(d1 + (o),(r)[1],nt);wr(d2 + (o),(r)[2],nt);wr(d3 + (o),(r)[3],nt); }while (0)
/* For each line, E +/- 2D are the squared norms of the sum and
   difference of its two K halves. Peak is the squared input peak. */
typedef struct {V e,d;} Line;
typedef struct{V e,d,l;} BLine;
AI V lpair(V x,V y){
V m=_mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
return VA(_mm256_and_ps(x,m),_mm256_and_ps(y,m));
}
AI void observe(V x,V y,Line *w,V *m){
V xx=VM(x,x),yy=VM(y,y);
*m=_mm256_max_ps(*m,_mm256_max_ps(xx,yy));
w->e=VA(w->e,VA(xx,yy));
w->d=VA(w->d,_mm256_hadd_ps(VM(x,y),lpair(x,y)));
__asm__("" : "+x"(w->e),"+x"(w->d),"+x"(*m));
}
AI void observe_b(V x,V y,BLine *w,V *m){
V xx=VM(x,x),yy=VM(y,y);
*m=_mm256_max_ps(*m,_mm256_max_ps(xx,yy));
w->e=VA(w->e,VA(xx,yy));w->d=_mm256_fmadd_ps(x,y,w->d);
w->l=VA(w->l,lpair(x,y));
__asm__("" : "+x"(*m));
}
AI float sumlane(V x) {
__m128 u=_mm_add_ps(_mm256_castps256_ps128(x),_mm256_extractf128_ps(x,1));
u=_mm_add_ps(u,_mm_movehl_ps(u,u));
return _mm_cvtss_f32(_mm_add_ss(u,_mm_movehdup_ps(u)));
}
AI int accept(float m,float lo,float hi){
unsigned u;__builtin_memcpy(&u,&m,4);
return u>=(47u<<23)&&u<(207u<<23)&&lo>440*m&&hi<930*m;
}
#define S4T(p,r,g,o) do {V a_=VLU(p),b_=VLU((p)+h),c_=VLU((p)+qd),d_=VLU((p)+qd+h);\
if(nt){observe(a_,b_,&w0##g,&top);observe(c_,d_,&w1##g,&top);}\
if(lo){a_=VA(a_,VLU((p)+H));b_=VA(b_,VLU((p)+h+H));c_=VA(c_,VLU((p)+qd+H));d_=VA(d_,VLU((p)+qd+h+H));}\
if(nt){r[0]=VD(d_,c_);r[1]=VD(d_,a_);r[2]=VD(c_,a_);r[3]=VM(VD(b_,d_),_mm256_set1_ps(.5f));\
VST(d4+(o),VD(b_,a_));}else sum4(a_,b_,c_,d_,r,0,0);W4(o,r);}while(0)
AI int st_(int u){return (u&15)+((u&16)?256:0)+((u>>1)&240);}
AI float suma(const float *restrict X,int h,float *const *S,int nt){
const int s=2048,nb=h/256,nn=nb*nb;
const ptrdiff_t qd=(ptrdiff_t)h*s;
V top=_mm256_setzero_ps();float low=0x1p110f,high=0,floorE=low;int dense=1;
for(int u=0;u<h;u+=2){
const int i=nt?u:st_(u),nx=u+2<h?(nt?2:st_(u+2)-i):0;
float e0[4],l0[4],d0_[4],p0[4];
for(int step=0;step<=nt;++step){
Line w00={},w01={},w10={},w11={};
for(int j=0;j<h;j+=H){
const float *x=X+(size_t)i*s+j+(nt&&!step?64:0);
const int b=blk(i,j,nb),o0=ia(i&255,(j&255)+64),lo=(i&H)&&!(j&H);
float *d0=S[b]+o0,*d1=S[nn+b]+o0,*d2=S[2*nn+b]+o0,*d3=S[3*nn+b]+o0,*d4=nt?S[64+b]+o0:0;
for(int c=0;c<64;c+=8){
V r[4];int k=4*c+16*step;
if(!(c&8)){PFX(x+c+nx*s);PFX(x+c+(nx+1)*s);}
if(!nt){
if(!(c&8)){PFX(x+c+64+nx*s);PFX(x+c+64+(nx+1)*s);}
S4T(x+c+64,r,0,4*c);S4T(x+c+64+s,r,1,4*c+8);k+=16;
}
S4T(x+c,r,0,k);S4T(x+c+s,r,1,k+8);
if(nt)__asm__("" : "+x"(w00.e),"+x"(w00.d),"+x"(w01.e),"+x"(w01.d),
"+x"(w10.e),"+x"(w10.d),"+x"(w11.e),"+x"(w11.d),"+x"(top));
}
}
if(nt){
#define METER(j,W) do {\
__m128 t=_mm_add_ps(_mm256_castps256_ps128((W).d),_mm256_extractf128_ps((W).d,1));\
t=_mm_add_ps(t,_mm_movehdup_ps(t));\
V sg=_mm256_setr_ps(1,-1,1,-1,1,-1,1,-1);\
float a=sumlane((W).e),l=t[2],z=t[0],p=sumlane(VM(sg,(W).e));\
dense&=l*l>576*a;\
if(!step){e0[j]=a;l0[j]=l;d0_[j]=z;p0[j]=p;}\
else{\
float e=a+e0[j],d=2*__builtin_fabsf(z+d0_[j]);\
l+=l0[j];p=__builtin_fabsf(p+p0[j]);d=d>p?d:p;\
dense&=l*l>1152*e&&a>.33f*e&&e0[j]>.33f*e;\
floorE=e<floorE?e:floorE;\
low=low<e-d?low:e-d;high=high>e+d?high:e+d;\
}\
}while(0)
METER(0,w00);METER(1,w01);METER(2,w10);METER(3,w11);
#undef METER
}
}
}
if(!nt)return 0;
_mm_sfence();float m=top8(top);return dense&&floorE>560*m&&accept(m,low,high)?m:0;
}
#undef S4T
#define FN2 static __attribute__((noinline,noclone,hot,aligned(64),optimize("O3")))
FN2 float sums_a_nt(const float *restrict X,float *const *S){return suma(X,1024,S,1);}
FN2 void sums_a_raw(const float *restrict X,float *const *S){suma(X,512,S,0);}
FN2 void sums_b_raw(const float *restrict X,float *const *S) {
enum {h=512,s=2048,bs=1,nt=0 };const ptrdiff_t qd=(ptrdiff_t)h*s;
#define PUT4(o,r) do {VST(d0 + (o),(r)[0]);VST(d1 + (o),(r)[1]);VS(d2 + (o),(r)[2]);VST(d3 + (o),(r)[3]); }while (0)
for (int i=0;i<h;i+=2) {
const int ri=i & 255;
const float *x=X+(size_t)i*s;
for (int bj=0;bj<h;bj+=H) {
const int b=blk(i,bj,2),up=ri<H&&(bj & H);
const int o0=(ri >> 7)*8*PANEL+((ri & 63) >> 1)*128+((bj >> 7) & 1)*4*PANEL+((i & 64)?0:32);
float *d0=S[b]+o0,*d1=S[4+b]+o0,*d2=S[8+b]+o0,*d3=S[12+b]+o0;
for (int c=0;c<H;c+=16) {
const float *p=x+bj+c,*f=i+4<h?p+4*s:p;
PF1(f);PF1(f+h);PF1(f+qd);PF1(f+qd+h);
PF1(f+s);PF1(f+s+qd);
V l[2][4],r[2][4];
_Pragma("GCC unroll 2") for (int g=0;g<2;++g) {
const float *w=p+g*s;
S4(w,l[g]);S4(w+8,r[g]);
if (up) {V e[4];S4(w-H,e);for (int z=0;z<4;++z) l[g][z]=VD(l[g][z],e[z]);S4(w-H+8,e);for (int z=0;z<4;++z) r[g][z]=VD(r[g][z],e[z]);}
}
const int k=(c >> 5)*PANEL+((i & 64)?c & 31:(c & 16)*4);
if (i & 64) {PUT4(k,l[0]);PUT4(k+8,r[0]);PUT4(k+64,l[1]);PUT4(k+72,r[1]);}
else {PUT4(k,l[0]);PUT4(k+8,l[1]);PUT4(k+16,r[0]);PUT4(k+24,r[1]);}
}
}
}
#undef PUT4
_mm_sfence();
}
#undef S4
#undef W4
#undef PFX
#undef PFS
#define PFS 2
/* Pair adjacent raw K rows before moving to the next column group.
   Reuse the two lines of column statistics, reducing live vector count. */
AI void bduo(const float *restrict x,float *const *out,int upper,int lo,BLine *w,V *top,int pf,V *delta){
const int s=2048,h=1024,qd=h*s;
const V half=_mm256_set1_ps(0.5f);
for(int side=0;side<2;side++){
_Pragma("GCC unroll 1") for(int c=0;c<H;c+=8){
int k=(c>>5)*PANEL+(lo?(c&31):32+(c&16)*4+2*(c&8));
_Pragma("GCC unroll 2") for(int i=0;i<2;i++){
const int o=k+(lo?64:8)*i+4*PANEL*side;
const float *p=x+c+side*H+i*s;
if(!(c&8)){const float *r=p+pf;PF1(r);PF1(r+h);PF1(r+qd);PF1(r+qd+h);}
V a=VLU(p),b=VLU(p+h),g=VLU(p+qd),d_=VLU(p+qd+h);
observe_b(a,g,w+(c>>3)+side*16,top);observe_b(b,d_,w+(c>>3)+side*16+128,top);
V mask=_mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
V r0=VD(_mm256_and_ps(a,mask),_mm256_and_ps(b,mask));
V r1=VD(_mm256_and_ps(g,mask),_mm256_and_ps(d_,mask));
V *dd=delta+(c>>3)+side*16;
*dd=_mm256_fmadd_ps(r0,r0,_mm256_fmadd_ps(r1,r1,*dd));
if(upper&&side){a-=VLU(p-H);b-=VLU(p-H+h);g-=VLU(p-H+qd);d_-=VLU(p-H+qd+h);}
{
V d=d_;
V p=VA(a,g),t=VD(p,b),f=VM(VD(d,t),half),q=VM(VD(a,b),half);
VST(out[0]+o,f);VST(out[1]+o,t);VST(out[2]+o,p);VST(out[3]+o,q);
}
}
}
}
}
FN2 float sums_b_nt(const float *restrict X,float *const *S){
BLine w[512]={};V delta[128]={};V top=_mm256_setzero_ps();
for(int j=0;j<1024;j+=256)for(int i=0;i<1024;i+=2){
int ri=i&255,b=blk(i,j,4),o=(ri>>7)*8*PANEL+((ri&63)>>1)*128;
const float *x=X+(size_t)i*2048+j;
float *d[4]={S[b]+o,S[16+b]+o,S[32+b]+o,S[48+b]+o};
#define BP(u,l) bduo(x,d,u,l,w+j/8+((i&64)?256:0),&top,i<1022?4096:0,delta+j/8)
if(ri<H){if(i&64)BP(1,1);else BP(1,0);}
else{if(i&64)BP(0,1);else BP(0,0);}
#undef BP
}
_mm_sfence();
V low=_mm256_set1_ps(0x1p110f),high=_mm256_setzero_ps(),floorE=low,bad=high;
for(int j=0;j<256;++j){
V a=w[j].e,b=w[j+256].e,x=w[j].l,y=w[j+256].l;
V e=VA(a,b),d=VA(w[j].d,w[j+256].d),l=VA(x,y);
d=VA(d,d);d=_mm256_max_ps(d,-d);
#define RISK(t,h) bad=_mm256_or_ps(bad,_mm256_cmp_ps(t,h,_CMP_LE_OQ))
RISK(VM(l,l),VM(e,_mm256_set1_ps(1152)));
RISK(VM(x,x),VM(a,_mm256_set1_ps(576)));
RISK(VM(y,y),VM(b,_mm256_set1_ps(576)));
RISK(_mm256_min_ps(a,b),VM(e,_mm256_set1_ps(.33f)));
if(j<128)RISK(delta[j],VM(_mm256_set1_ps(.10f),VA(e,VA(w[j+128].e,w[j+384].e))));
#undef RISK
floorE=_mm256_min_ps(floorE,e);low=_mm256_min_ps(low,VD(e,d));high=_mm256_max_ps(high,VA(e,d));
}
float m=top8(top);return !_mm256_movemask_ps(bad)&&-top8(-floorE)>560*m&&accept(m,-top8(-low),top8(high))?m:0;
}
#define PQ(p,o) PF0((p)+(o)+64);PF0((p)+(o)+80)
#define EACH_A(o) for (int m_ = 0;m_ < 4;++m_) for (int o = m_ * SAQ,e_ = o + H * H;o < e_;o += 16)
#define EACH_B(o) for (int m_ = 0;m_ < 16;++m_) for (int o = m_ * PANEL,e_ = o + H * 32;o < e_;o += 16)
#define EACH_P(o) for (int m_ = 0;m_ < 16;++m_) for (int o = CP(m_),e_ = o + H * 32;o < e_;o += 16)
FN2 void sums_a_pk(float *restrict a,float *restrict b,float *restrict c,float *restrict d,float *restrict s2,float *restrict s3,float *restrict s4) {
EACH_A(o) _Pragma("GCC unroll 2") for (int k=o;k<o+16;k+=8) {
V r[4],va=VL(a+k),vb=VL(b+k),vc=VL(c+k),vd=VL(d+k);
sum4(va,vb,vc,vd,r,0,0);VS(c+k,r[0]);VS(s2+k,r[1]);VS(s3+k,r[2]);VS(s4+k,r[3]);
}
}
FN2 void sums_b_pk(float *restrict a,float *restrict b,float *restrict c,float *restrict d,float *restrict t2,float *restrict t3,float *restrict t4) {
EACH_B(o) _Pragma("GCC unroll 2") for (int k=o;k<o+16;k+=8) {
V r[4],va=VL(a+k),vb=VL(b+k),vc=VL(c+k),vd=VL(d+k);
sum4(va,vb,vc,vd,r,1,0);VS(b+k,r[0]);VS(t2+k,r[1]);VS(t3+k,r[2]);VS(t4+k,r[3]);
}
__asm__ volatile("jmp 1f\n\t.skip 2752,0xcc\n1:");}
AI void op_a(const int cl,const int inpl,const int mode,float *const *q,float *const *y) {
const V half=_mm256_set1_ps(0.5f);
float *restrict a=q[0],*restrict b=q[1],*restrict c=q[2],*restrict d=q[3];
const float *restrict a_=y[0],*restrict b_=y[1],*restrict c_=y[2],*restrict d_=y[3];
float *restrict o1=get(),*restrict o2=get(),*restrict o3=get();
float *restrict o0=inpl?c:get(),*restrict o4=inpl?d:get(),*restrict o5=inpl?a:get(),*restrict o6=inpl?b:get();
for(int m=0;m<4;++m)for(int o=m*SAQ;o<m*SAQ+H*H;o+=32){
PQ(a,o);PQ(b,o);PQ(c,o);PQ(d,o);if (mode) {PQ(a_,o);PQ(b_,o);PQ(c_,o);PQ(d_,o);}
_Pragma("GCC unroll 4")
for (int k=o;k<o+32;k+=8) {
#define G_(u) (mode == 0 ? VL(u + k) : mode == 1 ? VA(VL(u + k),VL(u##_ + k)) : VD(VL(u + k),VL(u##_ + k)))
V va=G_(a),vb=G_(b),vc=G_(c),vd=G_(d);
V u,v,s,t;
if (cl) {u=VA(va,vd);v=VD(vc,va);s=VD(vb,vd);t=VA(va,vb);vb=VA(vc,vd);}
else {u=VA(vc,vd);v=VD(u,va);s=VD(va,vc);t=VM(VD(vb,v),half);}
VS(o0+k,u);VS(o1+k,v);VS(o2+k,s);VS(o3+k,t);
if (!inpl) {VS(o4+k,vd);VS(o5+k,va);}if (cl || !inpl) VS(o6+k,vb);
}
}
OA[0]=o0;OA[1]=o1;OA[2]=o2;OA[3]=o3;OA[4]=o4;OA[5]=o5;OA[6]=o6;
}
AI V mass(V m,V a,V b,V c,V d){
return _mm256_fmadd_ps(d,d,_mm256_fmadd_ps(c,c,_mm256_fmadd_ps(b,b,_mm256_fmadd_ps(a,a,m))));
}
#define MX _mm256_max_ps
AI void op_b(const int cl,const int inpl,const int mode,float *const *q,float *const *y) {
const V half=_mm256_set1_ps(0.5f);
float *restrict a=q[0],*restrict b=q[1],*restrict c=q[2],*restrict d=q[3];
const float *restrict a_=y[0],*restrict b_=y[1],*restrict c_=y[2],*restrict d_=y[3];
float *restrict o1=get(),*restrict o2=get(),*restrict o3=get();
float *restrict o0=inpl?b:get(),*restrict o4=inpl?(cl?c:a):get(),*restrict o5=inpl?(cl?a:c):get(),*restrict o6=inpl?d:get();
V z={},hi=z;
for(int m=0;m<16;m++)for(int e=m*PANEL;e<m*PANEL+4096;e+=512){
V ss[4]={};
_Pragma("GCC unroll 1") for(int o=e;o<e+512;o+=64){
PQ(a,o);PQ(b,o);PQ(c,o);PQ(d,o);if(mode){PQ(a_,o);PQ(b_,o);PQ(c_,o);PQ(d_,o);}
_Pragma("GCC unroll 8") for(int j=0;j<8;j++){
int k=o+8*j;
V va=G_(a),vb=G_(b),vc=G_(c),vd=G_(d);
if(j<4)ss[j]=mass(ss[j],va,vb,vc,vd);
if (cl) {VS(o0+k,VA(va,vd));VS(o1+k,VA(va,vb));VS(o2+k,VA(vc,vd));VS(o3+k,VD(vc,va));VS(o4+k,VD(vb,vd));if (!inpl) {VS(o5+k,va);VS(o6+k,vd);} }
else {V t1=VD(vb,va),t2=VD(vd,t1);VS(o0+k,t1);VS(o1+k,t2);VS(o2+k,VD(vd,vb));VS(o3+k,VM(VD(vc,t2),half));if (!inpl) {VS(o4+k,va);VS(o5+k,vc);VS(o6+k,vd);} }
} }
V w=MX(MX(ss[0],ss[1]),MX(ss[2],ss[3]));
hi=MX(hi,m/4==1?VM(w,_mm256_set1_ps(0.5f)):w);
}
Band=hi;
OB[0]=o0;OB[1]=o1;OB[2]=o2;OB[3]=o3;OB[4]=o4;OB[5]=o5;OB[6]=o6;
}
#undef G_
FN2 void opa_in(float *const *q) {op_a(0,1,0,q,q);__asm__ volatile("jmp 1f\n\t.skip 3904,0xcc\n1:");}
FN2 void opb_in(float *const *q) {op_b(0,1,0,q,q);}
FN2 void opa_cp(float *const *q) {op_a(1,0,0,q,q);__asm__ volatile("jmp 1f\n\t.skip 3904,0xcc\n1:");}
FN2 void opb_cp(float *const *q) {op_b(1,0,0,q,q);__asm__ volatile("jmp 1f\n\t.skip 128,0xcc\n1:");}
FN2 void opa_add(float *const *q,float *const *y) {op_a(1,0,1,q,y);__asm__ volatile("jmp 1f\n\t.skip 3840,0xcc\n1:");}
FN2 void opb_add(float *const *q,float *const *y) {op_b(1,0,1,q,y);__asm__ volatile("jmp 1f\n\t.skip 3968,0xcc\n1:");}
FN2 void opa_sub(float *const *q,float *const *y) {op_a(1,0,2,q,y);__asm__ volatile("jmp 1f\n\t.skip 3840,0xcc\n1:");}
FN2 void opb_sub(float *const *q,float *const *y) {op_b(1,0,2,q,y);__asm__ volatile("jmp 1f\n\t.skip 1024,0xcc\n1:");}
FN2 __attribute__((section(".text.k"))) void opa_k(float *const *q) {op_a(1,1,0,q,q);}
FN2 __attribute__((section(".text.k"))) void opb_k(float *const *q) {op_b(1,1,0,q,q);}
#define L_(p) (lo?VA(VLU(p),VLU((p)+H)):VLU(p))
FN2 void opa_raw(const float *restrict X) {
const ptrdiff_t s=2048,q=256*s;
const V half=_mm256_set1_ps(0.5f);
_Pragma("GCC unroll 7") for (int k=0;k<7;++k) OA[k]=get();
float *restrict o0=OA[0],*restrict o1=OA[1],*restrict o2=OA[2],*restrict o3=OA[3],*restrict o4=OA[4],*restrict o5=OA[5],*restrict o6=OA[6];
for (int i=0;i<256;i+=2) for (int h=0;h<256;h+=64) {
const float *x=X+(size_t)i*s+h;const int base=ia(i,h),lo=i>=H&&h<H;
{
for (int j=0;j<64;j+=16) {
const float *px=x+(i<254?PFS:0)*s+j;PF0(px);PF0(px+256);PF0(px+q);PF0(px+q+256);px+=s;PF0(px);PF0(px+256);PF0(px+q);PF0(px+q+256);
_Pragma("GCC unroll 2") for (int c=j;c<j+16;c+=8) {
const int o=base+4*c;
_Pragma("GCC unroll 2") for (int r=0;r<2;++r) {
const float *w=x+r*s+c;const int k=o+8*r;
V va=L_(w),vb=L_(w+256),vc=L_(w+q),vd=L_(w+q+256),u=VA(vc,vd),v=VD(u,va),t=VD(va,vc),g=VM(VD(vb,v),half);
VS(o0+k,u);VS(o1+k,v);VS(o2+k,t);VS(o3+k,g);VS(o4+k,vd);VS(o5+k,va);VS(o6+k,vb);
}
}
}
}
}
__asm__ volatile("jmp 1f\n\t.skip 2555,0xcc\n1:");}
FN2 void opb_raw(const float *restrict X) {
const ptrdiff_t s=2048,q=256*s;
const V half=_mm256_set1_ps(0.5f);
_Pragma("GCC unroll 7") for (int k=0;k<7;++k) OB[k]=get();
float *restrict o0=OB[0],*restrict o1=OB[1],*restrict o2=OB[2],*restrict o3=OB[3],*restrict o4=OB[4],*restrict o5=OB[5],*restrict o6=OB[6];
#define ST7(o,a,b,c,d) do {const int k_ = (o);V t1 = VD(b,a),t2 = VD(d,t1);VS(o0+k_,t1);VS(o1+k_,t2);VS(o2+k_,VD(d,b));\
VS(o3+k_,VM(VD(c,t2),half));VS(o4+k_,a);VS(o5+k_,c);VS(o6+k_,d);}while (0)
V hi={},u[16],v[16];
for (int i=0;i<256;i+=2) {
const float *x=X+(size_t)i*s;
const int up=i<H,off=(i >> 7)*8*PANEL+((i & 63) >> 1)*128;
for (int j=0;j<H;j+=8) {
const int h=j & 31,k=off+(j >> 5)*PANEL;
const int e0=(i & 64)?k+h:k+32+(h & 16)*4+(h & 8)*2,e1=(i & 64)?e0+64:e0+8;
if (!(j & 8)) _Pragma("GCC unroll 2") for (int g=0;g<2;++g) {
const float *p=x+j+((i<254?PFS:0)+g)*s;
PF0(p);PF0(p+256);PF0(p+q);PF0(p+q+256);PF0(p+H);PF0(p+H+256);PF0(p+H+q);PF0(p+H+q+256);
}
int t=j>>3;
V a0={},a1={};
if((i&64)&&(i&7)){a0=u[t];a1=v[t];}
_Pragma("GCC unroll 2")
for (int r=0;r<2;++r) {
const float *w=x+r*s+j;const int e=r?e1:e0;
V a=VLU(w),b=VLU(w+256),c=VLU(w+q),d=VLU(w+q+256);
ST7(e,a,b,c,d);
V a2=VLU(w+H),b2=VLU(w+H+256),c2=VLU(w+H+q),d2=VLU(w+H+q+256);
if (up) {a2=VD(a2,a);b2=VD(b2,b);c2=VD(c2,c);d2=VD(d2,d);}
ST7(e+4*PANEL,a2,b2,c2,d2);
if(i&64){a0=mass(a0,a,b,c,d);a1=mass(a1,a2,b2,c2,d2);}
}
if(i&64){
if((i&7)==6)hi=MX(hi,MX(a0,up?VM(a1,_mm256_set1_ps(0.5f)):a1));else{u[t]=a0;v[t]=a1;}
}
}
}
Band=hi;
#undef MX
#undef ST7
}
static __attribute__((noinline,noclone,hot,aligned(64))) void leaves(int l,int r,int classic) {
static const unsigned char d[]={1,1,1,2,3,1,2},ca[]={1,2,2,2,2,1,2};risks=_mm256_or_ps(risks,_mm256_cmp_ps(Band,_mm256_set1_ps(capR*r),_CMP_GT_OQ));
static const signed char ka[7]={4,3,6,0,1,5,2},kb[7]={3,6,5,0,1,4,2};
for (int n=0;n<7;++n) {
float *a=OA[ka[n]],*b=OB[kb[n]],*p=get();
packed256(a,b,p,n<6?OB[kb[n+1]]+3*PANEL:b,32);
#define LIMIT(x,e) risks=_mm256_or_ps(risks,_mm256_cmp_ps(x,_mm256_set1_ps(e),_CMP_GT_OQ))
LIMIT(S2peak,capL*l*(classic?ca[n]:d[n]));
#undef LIMIT
OP[ka[n]]=p;put(b);put(a);
}
}
#define PV(n) VL(P##n + k)
#define QVALS V p1 = PV(1),u2 = VA(p1,PV(6)),p5 = PV(5),u3 = VA(u2,PV(7)),p3 = PV(3),p4 = PV(4);\
const V tw=_mm256_set1_ps(2);V q11=VA(p1,PV(2)),q12=_mm256_fmadd_ps(p3,tw,VA(u2,p5)),q21=_mm256_fmadd_ps(p4,tw,u3),q22=VA(u3,p5);
#define PDECL float *restrict P5 = OP[0],*restrict P6 = OP[1],*restrict P7 = OP[2],*restrict P3 = OP[3],*restrict P4 = OP[4],*restrict P1 = OP[5],*restrict P2 = OP[6];
FN2 void cmb_keep(float **R) {
PDECL
EACH_P(o) {if (!(o&16)) {PQ(P1,o);PQ(P2,o);PQ(P3,o);PQ(P4,o);PQ(P5,o);PQ(P6,o);PQ(P7,o);}_Pragma("GCC unroll 2") for (int k=o;k<o+16;k+=8) {QVALS VS(P2+k,q11);VS(P3+k,q12);VS(P4+k,q21);VS(P7+k,q22);}}
R[0]=P2;R[1]=P3;R[2]=P4;R[3]=P7;put(P1);put(P5);put(P6);
__asm__ volatile("jmp 1f\n\t.skip 64,0xcc\n1:");}
#define CL V q11=VA(VD(PV(5),PV(3)),VA(PV(4),PV(7))),q12=VA(PV(1),PV(3)),q21=VA(PV(2),PV(4)),q22=VA(VD(PV(5),PV(2)),VA(PV(1),PV(6)));
FN2 __attribute__((section(".text.k"))) void cmb_k(float **R) {
PDECL
EACH_P(o) {if (!(o&16)) {PQ(P1,o);PQ(P2,o);PQ(P3,o);PQ(P4,o);PQ(P5,o);PQ(P6,o);PQ(P7,o);}_Pragma("GCC unroll 2") for (int k=o;k<o+16;k+=8) {CL VS(P2+k,q11);VS(P3+k,q12);VS(P4+k,q21);VS(P7+k,q22);}}
R[0]=P2;R[1]=P3;R[2]=P4;R[3]=P7;put(P1);put(P5);put(P6);
__asm__ volatile("jmp 1f\n\t.skip 64,0xcc\n1:");}
AI void outc(float *c,V v,const int mode) {VST(c,mode==1?VA(v,VLU(c+1024)):v);}
/*! CR-98 (our N=1024 study): one row of each quadrant at a time, eleven bases share one byte index; doublings are fused into the adds */
#define CF(I,P,O,...) I " " #O "(%[" #P "],%[k])," #__VA_ARGS__ "\n\t"
#define CP2(P) "prefetcht0 128(%[" #P "],%[k])\n\tprefetcht0 192(%[" #P "],%[k])\n\t"
#define C_IN(O) CF("vmovaps",p1,O,%%ymm0) CF("vmovaps",p5,O,%%ymm1) CF("vaddps",p6,O,%%ymm0,%%ymm2) CF("vaddps",p2,O,%%ymm0,%%ymm3)\
CF("vaddps",p7,O,%%ymm2,%%ymm4) ADDY(2,1,5) ADDY(4,1,8) "vmovaps %%ymm4,%%ymm10\n\t" CF("vfmadd231ps",p3,O,%%ymm15,%%ymm5) CF("vfmadd231ps",p4,O,%%ymm15,%%ymm10)
#define C_1(O) CF("vaddps",b0,O,%%ymm3,%%ymm3) CF("vaddps",b1,O,%%ymm5,%%ymm5) CF("vaddps",b2,O,%%ymm10,%%ymm10) CF("vaddps",b3,O,%%ymm8,%%ymm8)
#define C_2(O) CF("vfmadd213ps",b0,O,%%ymm15,%%ymm3) CF("vfmadd213ps",b1,O,%%ymm15,%%ymm5) CF("vfmadd213ps",b2,O,%%ymm15,%%ymm10) CF("vfmadd213ps",b3,O,%%ymm15,%%ymm8)
#define C_O1(O) "vaddps 4096+" #O "(%[d]),%%ymm3,%%ymm3\n\tvaddps 5120+" #O "(%[d]),%%ymm5,%%ymm5\n\t"\
"vaddps 4096+" #O "(%[d],%[w]),%%ymm10,%%ymm10\n\tvaddps 5120+" #O "(%[d],%[w]),%%ymm8,%%ymm8\n\t"
#define C_O2(O)
#define C_S(O,K,M) C_IN(O) C_##K(O) C_O##M(O) "vmovntps %%ymm3," #O "(%[d])\n\tvmovntps %%ymm5,1024+" #O "(%[d])\n\t"\
"vmovntps %%ymm10," #O "(%[d],%[w])\n\tvmovntps %%ymm8,1024+" #O "(%[d],%[w])\n\t"
#define CMBA(K,M) FN2 void cmb_a##K##_##M(float *const *b,float *restrict C,ptrdiff_t sc) {PDECL \
const ptrdiff_t dn=sc*1024;static const float two=2;\
for (int r=0;r<256;++r) {\
size_t k=((r>>7)*DN+(r&127)*32)*4;float *d=C+(size_t)r*sc,*e=d+256;\
if (M==1&&r+2<256) for (int l=0;l<512;l+=16) {PF1(d+2*sc+1024+l);PF1(d+258*sc+1024+l);}\
__asm__ volatile("vbroadcastss %[z],%%ymm15\n\t.p2align 5\n\t1:\n\t"\
CP2(p1) CP2(p2) CP2(p3) CP2(p4) CP2(p5) CP2(p6) CP2(p7) CP2(b0) CP2(b1) CP2(b2) CP2(b3)\
C_S(0,K,M) C_S(32,K,M) C_S(64,K,M) C_S(96,K,M)\
"addq $17088,%[k]\n\taddq $128,%[d]\n\tcmpq %[e],%[d]\n\tjne 1b\n\t"\
: [k]"+&r"(k),[d]"+&r"(d)\
: [w]"r"(dn),[p1]"r"(P1),[p2]"r"(P2),[p3]"r"(P3),[p4]"r"(P4),[p5]"r"(P5),[p6]"r"(P6),[p7]"r"(P7),\
[b0]"r"(b[0]),[b1]"r"(b[1]),[b2]"r"(b[2]),[b3]"r"(b[3]),[e]"m"(e),[z]"m"(two) : CLOB16);\
}\
_Pragma("GCC unroll 7") for (int k=0;k<7;++k) put(OP[k]);\
_Pragma("GCC unroll 4") for (int k=0;k<4;++k) put(b[k]);}
CMBA(1,1) CMBA(1,2) CMBA(2,1) CMBA(2,2)
AI void cmb_u3_2p(float *const *R1,float *const *R5,float *const *R7,float *restrict C,ptrdiff_t sc,const int mode) {
PDECL
float w11[4][256] BUF,w12[4][256] BUF,w21[4][256] BUF,w22[4][256] BUF;
for (int r0=0;r0<256;r0+=4) {
for (int br=0;br<4;++br) {
const int r=r0+br;
const int rb=(r >> 7)*DN+(r & 127)*32,rn=((r+1) >> 7)*DN+((r+1) & 127)*32;
if (mode==1&&r+2<256) {
float *c0p=C+(size_t)(r+2)*sc+1024,*c2p=c0p+256*sc;
for (int l=0;l<512;l+=16) {PF1(c0p+l);PF1(c2p+l);}
}
for (int s=0;s<8;++s) {
if (r+1<256) {
const int v=rn+CP(s);
PF0(P1+v);PF0(P2+v);PF0(P3+v);PF0(P4+v);PF0(P5+v);PF0(P6+v);PF0(P7+v);
PF0(P1+v+16);PF0(P2+v+16);PF0(P3+v+16);PF0(P4+v+16);PF0(P5+v+16);PF0(P6+v+16);PF0(P7+v+16);
}
_Pragma("GCC unroll 4")
for (int x=0;x<32;x+=8) {
const int k=rb+CP(s)+x,j=s*32+x;CL
VS(w11[br]+j,q11);VS(w12[br]+j,q12);VS(w21[br]+j,q21);VS(w22[br]+j,q22);
}
}
}
#define U3Q(z,W,COFF) do {float *restrict r1=R1[z],*restrict r5=R5[z],*restrict r7=R7[z];\
for (int br=0;br<4;++br) {const int r=r0+br;float *restrict d_=C+(size_t)r*sc+(COFF);\
const int rb=(r>>7)*DN+(r&127)*32,rn=((r+1)>>7)*DN+((r+1)&127)*32;\
for (int s=0;s<8;++s) {if (r+1<256) {int v=rn+CP(s);PF0(r1+v);PF0(r1+v+16);PF0(r5+v);PF0(r5+v+16);PF0(r7+v);PF0(r7+v+16);}\
_Pragma("GCC unroll 4") for (int x=0;x<32;x+=8) {int k=rb+CP(s)+x,j=s*32+x;\
V o1=VL(r1+k),o5=VL(r5+k),u=VA(o1,VL((W)[br]+j)),v=VA(u,VL(r7+k));\
VS(r5+k,VA(u,o5));VS(r7+k,v);outc(d_+j,VA(v,o5),mode);} } } }while (0)
U3Q(0,w11,0);U3Q(1,w12,256);U3Q(2,w21,256*sc);U3Q(3,w22,256*sc+256);
#undef U3Q
}
if (mode==2) __asm__ volatile("jmp 1f\n\t.skip 891,0xcc\n1:");
_Pragma("GCC unroll 7") for (int k=0;k<7;++k) put(OP[k]);
}
#define CMBN(m)\
FN2 void cmb_u3_##m(float *const *a,float *const *b,float *const *c,float *C,ptrdiff_t sc) {cmb_u3_2p(a,b,c,C,sc,m);}
CMBN(1) CMBN(2)
#define BYMODE(f,...) do {if (mode==1) f##_1(__VA_ARGS__);else f##_2(__VA_ARGS__);}while (0)
static __attribute__((noinline,noclone)) void child(const float *Ar,float (*Ap)[PBUF],const float *Br,float (*Bp)[PBUF],float *C,ptrdiff_t ldc,int mode) {
float *S[16],*T[16],*a[16],*b[16],*R1[4],*R5[4],*R7[4];
float *c12=C+512,*c21=C+512*ldc,*c22=c21+512;
if (Ar) {for (int k=0;k<16;++k) S[k]=get();sums_a_raw(Ar,S);}
else for (int k=0;k<16;++k) a[k]=Ap[k];
if (!Ar) for (int z=0;z<4;++z) {S[z]=a[8+z];for (int k=1;k<4;++k) S[4*k+z]=get();sums_a_pk(a[z],a[4+z],a[8+z],a[12+z],S[4+z],S[8+z],S[12+z]);}
if (Br) {for (int k=0;k<16;++k) T[k]=get();sums_b_raw(Br,T);}
else for (int k=0;k<16;++k) b[k]=Bp[k];
if (!Br) for (int z=0;z<4;++z) {T[z]=b[4+z];for (int k=1;k<4;++k) T[4*k+z]=get();sums_b_pk(b[z],b[4+z],b[8+z],b[12+z],T[4+z],T[8+z],T[12+z]);}
const ptrdiff_t dn=512*2048;
opa_in(S+8);opb_in(T+8);leaves(2,2,0);cmb_keep(R7);
if (Ar) opa_raw(Ar);else opa_in(a);if (Br) opb_raw(Br);else opb_in(b);leaves(1,1,0);cmb_keep(R1);
opa_in(S);opb_in(T);leaves(2,2,0);cmb_keep(R5);
{float *x[4],*y[4];for(int k=0;k<4;k++){x[k]=S[4+(k^1)];y[k]=T[4+(k^2)];}opa_k(x);opb_k(y);}leaves(3,3,1);BYMODE(cmb_u3,R1,R5,R7,c22,ldc);
if (Ar) opa_raw(Ar+dn+512);else opa_in(a+12);opb_in(T+12);leaves(1,1,0);BYMODE(cmb_a2,R7,c21,ldc);
opa_in(S+12);if (Br) opb_raw(Br+dn+512);else opb_in(b+12);leaves(1,1,0);BYMODE(cmb_a2,R5,c12,ldc);
if (Ar) opa_raw(Ar+512);else opa_in(a+4);if (Br) opb_raw(Br+dn);else opb_in(b+8);leaves(1,1,0);BYMODE(cmb_a1,R1,C,ldc);
_mm_sfence();
}
/*! saatvik-viniak: the seven level-2 products of the last 1024 product stay as four packed 256 x 256 quadrants
* (cmb_keep writes them in place,into lines the leaves have just written) and this pass reads that layout.
* Before,a row-major store put each of them into a buffer that had left the caches. Same values,same sums. */
static __attribute__((noinline,noclone,aligned(64),optimize("O3"))) void strassen_finish(float*restrict C,float *(*R)[4]) {
const ptrdiff_t ldc=2048;
const size_t RD=(size_t)1024*ldc;
for (int i=0;i<512;i++) {
float *c11=C+(size_t)i*ldc,*c12=c11+512;
float *c21=c11+(size_t)512*ldc,*c22=c21+512;
size_t xb=(size_t)i*LD2;
const int qi=(i >> 8)*2,pr=((i >> 7) & 1)*8;
const size_t row=(size_t)(i & 127)*32;
const int pfc=(i<511);
if (i<510) {const float *f=c11+2*ldc,*g=c21+2*ldc;PF0(f);PF0(f+RD-1024);PF0(f+RD);PF0(g);PF0(g+RD-1024);PF0(g+RD);} /*! tcb_dna: next row's pages */
#define FB(ptr,val,xo) do {V p6_ = (val);float *q_ = (ptr) + jk;\
V p5_=VLU(q_+RD-1024)*2,u2_=VA(p6_,VLU(q_)),u3_=VA(u2_,VLU(q_+RD));\
V xa_=VL(TOP2.f[6][0]+(xo)+jk);\
V xb_=VL(TOP2.f[2][0]+(xo)+jk);const V tw_=_mm256_set1_ps(2);\
VSU(q_+RD-1024,_mm256_fnmadd_ps(xa_,tw_,u3_));VSU(q_+RD,VA(u3_,p5_));VSU(q_,_mm256_fmadd_ps(xb_,tw_,VA(u2_,p5_)));}while (0)
#define M_(n) VL(m##n + at)
#define FQUAD(C_PTR,XOFF,DECL,PF_M,VAL_EXPR)\
for (int h=0;h<2;++h) {DECL;\
for (int j=0;j<256;j+=16) {\
const size_t at0=CP(pr+(j >> 5))+row+(j & 31);\
if (pfc||h==0||j<128) {\
size_t far=(XOFF)+h*256+j+128;\
PF_M;PF0(TOP2.f[6][0]+far);PF0(TOP2.f[2][0]+far);\
}\
for (int k=0;k<16;k+=8) {const int jk=h*256+j+k;const size_t at=at0+k;FB(C_PTR,VAL_EXPR,XOFF);}\
} }
#define RP(n) const float *const m##n = R[n][qi + h]
FQUAD(c11,xb,
RP(0);RP(5);RP(6);RP(4),
(PF0(m0+at0+64),PF0(m5+at0+64),PF0(m6+at0+64),PF0(m4+at0+64)),
((M_(0)+M_(5))-M_(6))+M_(4))
FQUAD(c12,xb+512,RP(2);RP(6),(PF0(m2+at0+64)),M_(2)+M_(6))
FQUAD(c21,xb+(size_t)512*LD2,RP(1);RP(5),(PF0(m1+at0+64)),M_(1)+M_(5))
FQUAD(c22,xb+(size_t)512*LD2+512,RP(0);RP(1);RP(2);RP(3),(PF0(m3+at0+64)),
(M_(0)-M_(1))+(M_(2)+M_(3)))
#undef FQUAD
#undef FB
#undef RP
#undef M_
}
}
static __attribute__((noinline)) void special(float (*Ap)[PBUF],float (*Bp)[PBUF],float *C) {
float *a[16],*b[16],*R[7][4];
for (int k=0;k<16;++k) {a[k]=Ap[k^1];b[k]=Bp[k^2];}
float **a12=a+4,**a21=a+8,**a22=a+12,**b12=b+4,**b21=b+8,**b22=b+12;
const unsigned char *po=PS[((uintptr_t)&AR >> 21) & 7];FN=0;for (int k=NB-1;k>=0;--k) FL[FN++]=AR.s.b[po[k]];
opa_add(a12,a21);opb_add(b21,b12);leaves(2,2,1);cmb_k(R[0]);
opa_add(a22,a21);opb_cp(b21);leaves(2,1,1);cmb_k(R[1]);
opa_cp(a12);opb_sub(b22,b12);leaves(1,2,1);cmb_k(R[2]);
opa_sub(a22,a12);opb_add(b21,b22);leaves(2,2,1);cmb_k(R[3]);
opa_sub(a,a21);opb_add(b,b12);leaves(2,2,1);cmb_k(R[4]);
opa_k(a21);opb_sub(b,b21);leaves(1,2,1);cmb_k(R[5]);
opa_add(a12,a);opb_k(b12);leaves(2,1,1);cmb_k(R[6]);
strassen_finish(C,R);
}
static __attribute__((noinline,noclone)) int outer2048(const float *A,const float *B,float *C) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
if (__builtin_expect(!hp_init,0)) {
hp_init=1;int saved=errno;
#define MHP(x) do {madvise(&(x),sizeof(x),MADV_HUGEPAGE);madvise(&(x),sizeof(x),23);madvise(&(x),sizeof(x),25); }while (0)
MHP(AR);MHP(TOP2);errno=saved;
#undef MHP
}
#else
(void)hp_init;
#endif
risks=KP=KQ=_mm256_setzero_ps();
float *S[80],*T[64],*Xa=TOP2.f[6][0],*Xb=TOP2.f[2][0];
for (int k=0;k<64;++k) {S[k]=TOP2.f[k >> 4][k & 15];T[k]=TOP2.f[4+(k >> 4)][k & 15];}
const float *a22=A+(size_t)1024*2048+1024,*b21=B+(size_t)1024*2048,*b22=b21+1024;
float *c12=C+1024,*c21=C+(size_t)1024*2048,*c22=c21+1024;
const unsigned char *po=PO[((uintptr_t)&AR >> 21) & 7];FN=0;for (int k=NB-1;k>=0;--k) FL[FN++]=AR.s.b[po[k]];
_Static_assert(16*PBUF<=1024*2048,"P2 fits lower rows");
float (*P2)[PBUF]=(void*)c21;
for(int k=0;k<16;k++)S[64+k]=P2[k];
float ma=sums_a_nt(A,S),mb=sums_b_nt(B,T);
if(__builtin_expect(ma==0||mb==0||ma>1.5625f*mb||mb>1.5625f*ma,0))return 1;
capL=45.f*ma;capR=80*mb;child(A,NULL,NULL,TOP2.f[6],c12,2048,2);
capL=90.f*ma;capR=40*mb;child(NULL,P2,b21,NULL,C,2048,1);
capL=45.f*ma;capR=40*mb;child(a22,NULL,NULL,TOP2.f[4],c21,2048,2);
capL=90.f*ma;capR=40*mb;child(NULL,TOP2.f[2],B+1024,NULL,c22,2048,2);
capL=90.f*ma;capR=20*mb;child(NULL,TOP2.f[0],NULL,TOP2.f[7],Xa,LD2,2);
capL=22.5f*ma;capR=40*mb;child(NULL,TOP2.f[3],b22,NULL,Xb,LD2,2);
capL=90.f*ma;capR=120*mb;special(TOP2.f[1],TOP2.f[5],c12);
return _mm256_movemask_ps(risks)||top8(KP)>740*ma||top8(KQ)>740*mb;
}
#endif
__attribute__((hot,aligned(64)))
void challenge_gemm(const float*restrict A,const float*restrict B,float*restrict C,
int M,int N,int K) {
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
if (__builtin_expect((((M ^ 2048) | (N ^ 2048) | (K ^ 2048))==0) & (((uintptr_t)C & 31u)==0u),1)) {
if (__builtin_expect(outer2048(A,B,C),0)) gemm_fallback(A,B,C,M,N,K);
return;
}
#endif
gemm_fallback(A,B,C,M,N,K);
}

