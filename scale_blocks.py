"""One block of A or B at a larger scale than the rest: error over max|A| max|B|, limit 1e-4. scale64.py N so..."""
import ctypes as c,sys
import numpy as np
n=int(sys.argv[1]);P=c.POINTER(c.c_float)
def al(x):
    r=np.zeros(x.size*4+64,np.uint8);o=(-r.ctypes.data)%64;v=r[o:o+x.size*4].view(np.float32).reshape(x.shape);v[:]=x;return r,v
for so in sys.argv[2:]:
    f=c.CDLL(so).challenge_gemm;f.argtypes=[P,P,P,c.c_int,c.c_int,c.c_int];f.restype=None;w=(0,'');bad=0;tot=0
    for seed in range(4):
        g=np.random.default_rng(seed)
        for side in 'AB':
            for scale in (8,32,128,1024,1/8,1/32,1/1024):
                for kind in ('one','row','col','inner','most'):
                    A=g.uniform(-1,1,(n,n));B=g.uniform(-1,1,(n,n));X=A if side=='A' else B;i,j=g.integers(n//4,n//2,2)
                    m=np.zeros((n,n),bool)
                    if kind=='one':m[i,j]=1
                    if kind=='row':m[i]=1
                    if kind=='col':m[:,j]=1
                    if kind=='inner':m[n//4:n//2,n//4:n//2]=1
                    if kind=='most':m[1:-1]=1
                    X[m]*=scale;ra,a=al(A);rb,b=al(B);rc,o=al(np.full((n,n),np.nan));f(*[v.ctypes.data_as(P) for v in(a,b,o)],n,n,n)
                    e=np.abs(o-a.astype(float)@b.astype(float)).max()/(np.abs(a).max()*np.abs(b).max());tot+=1;bad+=not e<=1e-4;w=max(w,(float(e),f'{side} {kind} x{scale}'))
    print(so.split('/')[-1],'failed',bad,'of',tot,'worst %.2e'%w[0],w[1])
