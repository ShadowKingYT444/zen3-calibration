// Isolated reference checker. Both inputs are widened before any product.
// Every reduction is sequential in the shared inner dimension.
#include <stddef.h>
#include <stdlib.h>
#include <assert.h>
#include <string.h>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif
void strict_reference(const float*a,const float*b,double*d,int m,int n,int k){
 memset(d,0,(size_t)m*n*sizeof(*d));
 if(!k)return;
#if defined(__AVX512F__)
 if(n%16==0&&m%8==0){
  double*panel=aligned_alloc(64,(size_t)16*k*8);assert(panel);
  for(int j=0;j<n;j+=16){
   for(int l=0;l<k;l++){
    _mm512_store_pd(panel+16*l,_mm512_cvtps_pd(_mm256_loadu_ps(b+l*n+j)));
    _mm512_store_pd(panel+16*l+8,_mm512_cvtps_pd(_mm256_loadu_ps(b+l*n+j+8)));
   }
   for(int i=0;i<m;i+=8){
    __m512d x[8],y[8];
    for(int r=0;r<8;r++)x[r]=y[r]=_mm512_setzero_pd();
    for(int l=0;l<k;l++){
     __m512d p=_mm512_load_pd(panel+16*l),q=_mm512_load_pd(panel+16*l+8);
     #pragma GCC unroll 8
     for(int r=0;r<8;r++){
      __m512d z=_mm512_set1_pd((double)a[(i+r)*k+l]);
      x[r]=_mm512_fmadd_pd(z,p,x[r]); y[r]=_mm512_fmadd_pd(z,q,y[r]);
     }
    }
    for(int r=0;r<8;r++){
     _mm512_storeu_pd(d+(i+r)*n+j,x[r]);_mm512_storeu_pd(d+(i+r)*n+j+8,y[r]);
    }
   }
  }
  free(panel);return;
 }
#endif
 for(int i0=0;i0<m;i0+=32)for(int j0=0;j0<n;j0+=128)
  for(int l=0;l<k;l++)for(int i=i0;i<m&&i<i0+32;i++){
   double x=a[(size_t)i*k+l];
   int end=j0+128<n?j0+128:n;
   for(int j=j0;j<end;j++)d[(size_t)i*n+j]+=x*(double)b[(size_t)l*n+j];
  }
}
