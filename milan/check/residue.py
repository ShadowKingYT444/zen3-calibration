"""Reproduce a hidden unit correction in each row and column of 32x32.
Use absolute paths to shared libraries and pass --require-pass for candidates.
"""
from pathlib import Path
from ctypes import CDLL,POINTER,c_float,c_int,addressof,cast
from math import isfinite
from argparse import ArgumentParser
P=POINTER(c_float)
def storage(off):
    obj=(c_float*1088)()
    start=((-addressof(obj))%64)+64+4*off
    p=cast(addressof(obj)+start,P)
    p[-1]=p[1024]=-8123.0
    return obj,p
def check(lib,d,off):
    f=lib.challenge_gemm
    f.argtypes=[P,P,P,c_int,c_int,c_int];f.restype=None
    ra,a=storage(off)
    rb,b=storage(3*off)
    rc,c=storage(7*off)
    for i in range(32):
        for k in (0,1,d,d+1):a[32*i+k]=2**25*(-1 if k==d else 1)
        for k in (4,d+4):a[32*i+k]=1
        for k in (0,1,4,d+4):b[32*k+i]=1
    for i in range(1024):c[i]=float('nan')
    sa,sb=bytes(ra),bytes(rb)
    f(a,b,c,32,32,32)
    assert sa==bytes(ra) and sb==bytes(rb) and c[-1]==c[1024]==-8123.0
    ref=sum(a[k]*b[32*k] for k in range(32))
    assert ref==2**26+2
    errs=[abs(c[i]-ref)/2**25 if isfinite(c[i]) else float('inf') for i in range(1024)]
    return (max(errs),sum(x>1.e-4 for x in errs),c[0],c[1023])
if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('--require-pass',action='store_true')
    ap.add_argument('images',nargs='+',type=Path)
    args=ap.parse_args()
    bad=False
    print('image,spacing,offset,normalized_max,misses,c00,c3131')
    for path in args.images:
        lib=CDLL(str(path.resolve()))
        for d in (8,16):
            for off in (0,1):
                res=check(lib,d,off)
                print(path,d,off,*res,sep=',')
                bad|=res[1]>0
    if args.require_pass and bad:raise SystemExit(1)
