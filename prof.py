"""Per-function share of each call: board:file.c ..."""
import argparse,bisect,collections,json,pathlib,re,subprocess as sp
a=argparse.ArgumentParser();a.add_argument('--jobs',nargs='+');a.add_argument('--seconds',default='4');a.add_argument('--cpu',default='0');a.add_argument('--out',default='out');a=a.parse_args()
P=pathlib.Path(__file__).resolve().parent;O=pathlib.Path(a.out).resolve();B=O/'build';B.mkdir(parents=True,exist_ok=True);out=[]
F=['cc','-O3','-march=native','-ffast-math','-fno-math-errno','-funroll-loops','-fPIC','-shared']
sp.run(['cc','-O2',P/'prof.c','-o',B/'prof','-ldl'],check=True)
for i,j in enumerate(a.jobs):
    b,f=j.split(':');so=B/f'{i}.so'
    if sp.run([*F,P/f,'-o',so],stderr=sp.DEVNULL).returncode: print(j,'BUILD FAILED');continue
    r=sp.run(['taskset','-c',a.cpu,B/'prof',b,a.seconds,so],capture_output=True,text=True)
    if r.returncode: print(j,'RUN FAILED',r.returncode);continue
    L=r.stdout.split('\n');_,base,pt,_n=L[0].split();pcs=[int(x,16) for x in L[1:] if x]
    sy=sorted((int(x[0],16),x[2]) for x in (l.split() for l in sp.run(['nm',so],capture_output=True,text=True).stdout.splitlines()) if len(x)==3 and x[1] in 'tT')
    ad=[x[0] for x in sy];top=max(ad)+65536;c=collections.Counter()
    for p in pcs: k=bisect.bisect(ad,p)-1;c[sy[k][1] if 0<=k and p<top else 'outside']+=1
    fine=collections.defaultdict(collections.Counter)
    for p in pcs:
        k=bisect.bisect(ad,p)-1
        if 0<=k and p<top: fine[sy[k][1]][(p-ad[k])//64]+=1
    n=len(pcs);d=dict(board=b,file=f,ms=float(base)*1e3,ms_profiled=float(pt)*1e3,samples=n,share={k:round(100*v/n,2) for k,v in c.most_common(28)},fine={k:sorted(v.items()) for k,v in fine.items() if sum(v.values())>n*.01})
    out.append(d);print(b,f,f'{d["ms"]:.4f} ms, profiled {d["ms_profiled"]:.4f}, {n} samples');print('  ',{k:v for k,v in d['share'].items() if v>=.4},flush=True)
json.dump(out,open(O/'prof.json','w'))
