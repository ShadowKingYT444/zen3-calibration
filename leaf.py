"""Cycles per 16 K steps of a 2x32 inner-product tile on Zen 3, for several instruction mixes, with an order search on each.
p pairs of K use (a0+b1)(a1+b0), c of them read both A values with one 64-bit broadcast and one shuffle, the rest are plain FMAs.
Usage: leaf.py --seconds S --seed N [--jobs mixes, e.g. 4.0 5.2 5.3 5.4]"""
import argparse,ctypes as C,json,os,pathlib,random,subprocess as sp,time,numpy as np
K=128;H=4
HARN=r'''
#include <time.h>
#include <stdint.h>
typedef void(*F)(const float*,const float*,float*,const float*);
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC_RAW,&t);return t.tv_sec*1e9+t.tv_nsec;}
static double chain(void){double a=now();uint64_t x=1;for(int i=0;i<2000;i++)__asm__ volatile(".rept 20\n imul %0,%0\n .endr":"+r"(x));return (now()-a)/120000.;}
/* median over trials of cycles per block for each of n functions, visited in turn */
void timeall(F*f,F ref,int n,const float*a,const float*b,float*c,const float*z,int tiles,int reps,int trials,double*out){
 for(int t=0;t<trials;t++)for(int i=0;i<n;i++){f[i](a,b,c,z);ref(a,b,c,z);double s=now();for(int r=0;r<reps/2;r++)ref(a,b,c,z);double m=now();f[i](a,b,c,z);double g=now();for(int r=0;r<reps;r++)f[i](a,b,c,z);double e=now();ref(a,b,c,z);double u=now();for(int r=0;r<reps/2;r++)ref(a,b,c,z);double w=now();out[i*trials+t]=48.*(e-g)/(m-s+w-u);}
}'''
def ops(order,cmpr,rng,pat):
    """instruction list: (kind,dst,srcs,mem). virtual temps are ints, accumulators 'A0'..'A7'"""
    L=[];v=[0];d=0;j=0;pi=0
    def new(): v[0]+=1;return v[0]
    for g in order:
        if g=='p':
            a=[]
            for q in (0,1):
                x=new()
                if pi<cmpr: L.append(('bsd',x,(),('a',q,j)));y=new();L.append(('shuf',y,(x,),None))
                else: L.append(('bss',x,(),('a',q,j)));y=new();L.append(('bss',y,(),('a',q,j+1)))
                a.append((x,y))
            for h in range(H):
                X=new();Y=new();L+= [('ld',X,(),('b',j,h)),('ld',Y,(),('b',j+1,h))]
                t=[new() for _ in range(4)]
                A=[('add',t[0],(Y,a[0][0]),None),('add',t[1],(X,a[0][1]),None),('add',t[2],(Y,a[1][0]),None),('add',t[3],(X,a[1][1]),None),('fma','A%d'%h,(t[0],t[1]),None),('fma','A%d'%(4+h),(t[2],t[3]),None)]
                L+=[A[i] for i in ((0,1,4,2,3,5),(0,1,2,3,4,5),(0,2,1,3,4,5))[pat]]
            j+=2;pi+=1
        elif g=='D':  # two plain steps folded into one product sum, then one add: 3 cycles on the accumulator chain, not 8
            a=[new() for _ in range(4)]
            for q in range(4): L.append(('bss',a[q],(),('a',q&1,j+(q>>1))))
            for h in range(H):
                X=new();Y=new();L+=[('ld',X,(),('b',j,h)),('ld',Y,(),('b',j+1,h))]
                for q in (0,1): t=new();u=new();L+=[('mul',t,(X,a[q]),None),('fm2',u,(Y,a[2+q],t),None),('acc','A%d'%(4*q+h),(u,),None)]
            j+=2
        else:
            a=[new(),new()]
            for q in (0,1): L.append(('bss',a[q],(),('a',q,j)))
            for h in range(H):
                X=new();L.append(('ld',X,(),('b',j,h)))
                for q in (0,1): L.append(('fma','A%d'%(4*q+h),(X,a[q]),None))
            j+=1
    return L
BB=['%rsi','%r8','%r9','%r10','%r11','%r12','%r13','%r14']
SWAP=False
def alloc(L):
    last={}
    for i,o in enumerate(L):
        for s in o[2]: last[s]=i
    free=list(range(7,-1,-1));reg={};out=[]
    for i,(k,d,s,m) in enumerate(L):
        for x in s:
            if x not in reg: return None
        r=[reg[x] for x in s]
        for x in set(s):
            if last[x]==i: free.append(reg[x])
        if k=='fm2':  # writes over its addend
            if last[s[2]]!=i: return None
            t=r[2];free.remove(t);reg[d]=t
        elif isinstance(d,str): t=8+int(d[1:])
        else:
            if not free: return None
            t=free.pop();reg[d]=t
        if m and m[0]=='a': ad='%d(%s,%%rcx)'%(4*m[2]-64+0,('%rdi','%rbx')[m[1]])
        elif m: o=m[1]*128+(m[2]^(SWAP and m[1]&1))*32;ad='%d(%s,%%rax)'%(o%256-128,BB[o//256])
        out.append({'bss':lambda:'vbroadcastss %s,%%ymm%d'%(ad,t),'bsd':lambda:'vbroadcastsd %s,%%ymm%d'%(ad,t),'ld':lambda:'vmovaps %s,%%ymm%d'%(ad,t),
         'shuf':lambda:'vshufps $177,%%ymm%d,%%ymm%d,%%ymm%d'%(r[0],r[0],t),'add':lambda:'vaddps %%ymm%d,%%ymm%d,%%ymm%d'%(*sorted(r,reverse=True),t),'mul':lambda:'vmulps %%ymm%d,%%ymm%d,%%ymm%d'%(*sorted(r,reverse=True),t),'fm2':lambda:'vfmadd231ps %%ymm%d,%%ymm%d,%%ymm%d'%(*sorted(r[:2],reverse=True),t),'acc':lambda:'vaddps %%ymm%d,%%ymm%d,%%ymm%d'%(t,r[0],t),'fma':lambda:'vfmadd231ps %%ymm%d,%%ymm%d,%%ymm%d'%(*sorted(r,reverse=True),t)}[k]())
    return out
def sizes(b):
    """encoded length of each instruction"""
    d=pathlib.Path('/dev/shm/lf%d'%id(b));d.with_suffix('.s').write_text('\n'.join(b)+'\n');sp.run(['as',str(d)+'.s','-o',str(d)+'.o'],check=True)
    o=sp.run(['objdump','-d','-w',str(d)+'.o'],capture_output=True,text=True).stdout.splitlines();d.with_suffix('.s').unlink();d.with_suffix('.o').unlink()
    return [len(x.split('\t')[1].split()) for x in o if x.count('\t')>=2]
def pad(b,per=8):
    """per instructions in every 64 byte line, by longer displacements and ignored segment prefixes"""
    out=[]
    for i in range(0,len(b),per):
        g=b[i:i+per];z=sizes(g);need=64-sum(z) if len(g)==per else 0;h=list(g)
        for k,x in enumerate(g):
            if need>=3 and '(' in x and '{disp32}' not in x: h[k]='{disp32} '+x;need-=sizes([h[k]])[0]-z[k]
        k=0
        while need>0: h[k%len(h)]='.byte 0x3e\n'+h[k%len(h)];need-=1;k+=1
        out+=h
    return out
def text(name,body,tiles):
    o=['.p2align 12','.globl '+name,name+':']+['push %'+r for r in('rbx','rbp','r12','r13','r14','r15')]
    o+=['mov %rcx,%rbp','add $128,%rsi']+['lea %d(%%rsi),%s'%(256*i,BB[i]) for i in range(1,8)]+['add $576,%rdi','lea 512(%rdi),%rbx','mov $%d,%%r15d'%tiles,'.p2align 6','2:']
    o+=['vbroadcastss (%rbp),%ymm0','vbroadcastss 4(%rbp),%ymm1']+[x for h in range(4) for x in('vmovaps %d(%%rsi),%%ymm2'%(16256+32*h),'vaddps %%ymm2,%%ymm0,%%ymm%d'%(8+h),'vaddps %%ymm2,%%ymm1,%%ymm%d'%(12+h))]
    o+=['mov $-512,%rcx','xor %eax,%eax','.p2align 6','1:']+body+['add $2048,%rax','add $64,%rcx','jnz 1b']
    o+=['vmovaps %%ymm%d,%d(%%rdx)'%(8+i,512*(i//4)+32*(i%4)) for i in range(8)]+['add $1024,%rdi','add $1024,%rbx','add $1024,%rdx','add $8,%rbp','dec %r15d','jnz 2b','vzeroupper']
    return o+['pop %'+r for r in('r15','r14','r13','r12','rbp','rbx')]+['ret']
def buf(n):
    r=np.zeros(n*4+4096,np.uint8);k=(-r.ctypes.data)%4096;return r,r[k:k+n*4].view(np.float32)
class Lab:
    def __init__(s,tiles,out):
        s.t=tiles;s.d=pathlib.Path(out)/'build';s.d.mkdir(parents=True,exist_ok=True);s.n=0
        (s.d/'h.c').write_text(HARN);sp.run(['gcc','-O2','-shared','-fPIC',str(s.d/'h.c'),'-o',str(s.d/'h.so')],check=True);s.h=C.CDLL(str(s.d/'h.so'))
        g=np.random.default_rng(1);s.b=[buf(tiles*256),buf(K*32+32),buf(tiles*256),buf(1024)]
        for r,x in (s.b[0],s.b[1],s.b[3]): x[:]=g.uniform(-1,1,x.size)
        s.p=[x.ctypes.data_as(C.c_void_p) for _,x in s.b]
        s.ref=None;s.ref=s.load([['vfmadd231ps %%ymm0,%%ymm1,%%ymm%d'%(8+i%8) for i in range(96)]])[0];s.hold=s.keep[-1]
    def load(s,bodies):
        s.n+=1;f=s.d/('v%d_%d'%(s.t,s.n));S=['.text'];[S.extend(text('f%d'%i,b,s.t)) for i,b in enumerate(bodies)]
        f.with_suffix('.s').write_text('\n'.join(S)+'\n.section .note.GNU-stack,"",@progbits\n');sp.run(['as',str(f)+'.s','-o',str(f)+'.o'],check=True);sp.run(['ld','-shared',str(f)+'.o','-o',str(f)+'.so'],check=True)
        l=C.CDLL(str(f)+'.so');s.keep=getattr(s,'keep',[])[-4:]+[l]
        for e in('.s','.o','.so'): f.with_suffix(e).unlink()
        return [C.cast(getattr(l,'f%d'%i),C.c_void_p) for i in range(len(bodies))]
    def time(s,fs,reps=12,trials=15):
        o=(C.c_double*(len(fs)*trials))();s.h.timeall((C.c_void_p*len(fs))(*[f.value for f in fs]),s.ref,len(fs),*s.p,s.t,reps,trials,o);return np.array(o).reshape(len(fs),trials)
    def check(s,f,order):
        A=s.b[0][1].reshape(-1,2,K).astype(float);B=s.b[1][1][:4096].reshape(K,32).astype(float);B[1::2]=B[1::2].reshape(-1,4,8)[:,[1,0,3,2]].reshape(-1,32) if SWAP else B[1::2];z=s.b[3][1];odd=np.arange(32)%2
        C.CFUNCTYPE(None,*[C.c_void_p]*4)(f.value)(*s.p);got=s.b[2][1].reshape(-1,2,128)[:,:,:32]
        want=np.stack([[z[2*t+q]+s.b[1][1][4096:] for q in(0,1)] for t in range(s.t)]).astype(float)
        k=0
        while k<K:
            i=0;pi=0
            for g,cm in order:
                if g=='p':
                    a0=A[:,:,k][...,None];a1=A[:,:,k+1][...,None];U=np.where(odd,a1,a0) if cm else a0;V=np.where(odd,a0,a1) if cm else a1
                    want+=(U+B[k+1])*(V+B[k]);k+=2
                elif g=='D': want+=A[:,:,k][...,None]*B[k]+A[:,:,k+1][...,None]*B[k+1];k+=2
                else: want+=A[:,:,k][...,None]*B[k];k+=1
        return np.abs(got-want).max()
def legal_move(L,rng):
    M=list(L);n=len(M);w=rng.choice((1,1,1,2,3));i=rng.randrange(n-w);blk=M[i:i+w];del M[i:i+w];j=min(len(M),max(0,i+rng.choice((-1,1))*rng.randint(1,rng.choice((3,8,24,60)))));M[j:j]=blk;return M
def grow(b,how):
    """longer encodings without changing the work: d disp32 on loads, v three byte VEX, d8 / dv8 / p8 then fill lines of eight with segment prefixes"""
    o=[]
    for x in b:
        if 'd' in how and '(' in x: x='{disp32} '+x
        elif 'v' in how and not '(' in x and x.startswith(('vadd','vshuf')): x='{vex3} '+x
        o.append(x)
    return pad(o) if '8' in how else o
def exp(a):
    R={};lab=Lab(2,a.out);B={};d=pathlib.Path('tiles')
    # delivery alone: 264 eliminated moves of a given length
    for n,x in (('mov 4B','vmovaps %ymm1,%ymm0'),('mov 5B','{vex3} vmovaps %ymm1,%ymm0'),('mov 6B','.byte 0x3e\n{vex3} vmovaps %ymm1,%ymm0'),('mov 7B','.byte 0x3e,0x3e\n{vex3} vmovaps %ymm1,%ymm0'),('mov 8B','.byte 0x3e,0x3e,0x3e\n{vex3} vmovaps %ymm1,%ymm0')): B[n]=[x]*264
    B['mov 5B/6B']=[y for _ in range(132) for y in (B['mov 5B'][0],B['mov 6B'][0])]
    for f in sorted(d.glob('*.s')):
        b=f.read_text().split('\n')
        for h in ('','d','v','dv','8','d8','dv8'): B[f.stem+' '+h]=grow(b,h) if h else b
        for k in (2,4): B[f.stem+' shift%d'%k]=b[len(b)*0:]+[] if 0 else ['nopw 0(%rax,%rax)']*k+b
    k=list(B);fs=lab.load([B[x] for x in k]);q=lab.time(fs,reps=40,trials=61);m=np.percentile(q,(10,50),1).T
    for x,y in zip(k,m): z=sizes(B[x]) if '.byte' not in ' '.join(B[x]) else [0];R[x]=[float(v) for v in y];print('%-14s %6.2f %6.2f  bytes %d'%(x,*y,sum(z)))
    (pathlib.Path(a.out)/'exp.json').write_text(json.dumps(R))
def main():
    a=argparse.ArgumentParser();a.add_argument('--jobs',nargs='*',default=[]);a.add_argument('--seconds',type=float,default=100);a.add_argument('--seed',type=int,default=1);a.add_argument('--out',default='out');a.add_argument('--tiles',type=int,default=8);a.add_argument('--exp',action='store_true');a.add_argument('--cpu',type=int,default=-1);a=a.parse_args()
    if a.exp: return exp(a)
    rng=random.Random(a.seed);lab=Lab(a.tiles,a.out);res=[];top={}
    if a.cpu>=0: os.sched_setaffinity(0,{a.cpu})
    jobs=a.jobs or ['4.0.0','5.2.0','5.2.1','5.3.1'];t0=time.time()
    P={j:[] for j in jobs};N=dict.fromkeys(jobs,0);turn=0
    while time.time()-t0<a.seconds*len(jobs):
        job=jobs[turn%len(jobs)];turn+=1;p,c,mm=map(int,job.split('.'));pool=P[job];cand=[];fresh=time.time()-t0<a.seconds*len(jobs)*.25 or not pool
        while len(cand)<12:
            if fresh:
                o=['p']*p+['D']*mm+['d']*(16-2*p-2*mm);rng.shuffle(o);L=ops(o,c,rng,rng.randrange(3));od=[];pi=0
                for g in o: od.append((g,g=='p' and pi<c));pi+=g=='p'
                for _ in range(rng.choice((0,0,40))):
                    M=legal_move(L,rng);L=M if alloc(M) else L
            else:
                L,od=pool[min(len(pool)-1,int(rng.expovariate(.7)))][1:3]
                for _ in range(rng.choice((1,1,2,3,6))): L=legal_move(L,rng)
            b=alloc(L)
            if b: cand.append([None,L,od,b,[]])
        old=pool[:4];al=cand+old;fs=lab.load([x[3] for x in al]);N[job]+=len(cand);m=lab.time(fs,reps=6,trials=9)
        for x,q in zip(al,m): x[4]=(x[4]+[float(np.median(q))])[-40:];x[0]=float(np.median(x[4]))
        pool+=sorted(cand,key=lambda x:x[0])[:4];pool.sort(key=lambda x:x[0]);del pool[12:]
    for job in jobs:
        pool=[x for x in P[job] if len(x[4])>=3] or P[job];pool.sort(key=lambda x:x[0]);p,c,mm=map(int,job.split('.'));tried=N[job]
        s,L,od,b,_=pool[0];f=lab.load([b]);err=float(lab.check(f[0],od));top[job]=b;res.append(dict(mix=job,cycles=s,tried=tried,err=err,order=''.join(g for g,_ in od)));print(res[-1],flush=True)
        (pathlib.Path(a.out)/('leaf_%s.s'%job)).write_text('\n'.join(b))
    fs=lab.load(list(top.values()));q=lab.time(fs,reps=30,trials=101);m=np.percentile(q,(25,50,75),1).T
    for j,x in zip(top,m): print('final',j,'%.2f [%.2f %.2f]'%(x[1],x[0],x[2]))
    res.append(dict(final={j:[float(y) for y in x] for j,x in zip(top,m)}));(pathlib.Path(a.out)/'leaf.json').write_text(json.dumps(res))
main()
