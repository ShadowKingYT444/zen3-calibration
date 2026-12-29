"""Fresh-process holdouts: board:ref.c:cand.c[:cand.c...]. Each launch is a new process with a new seed."""
import argparse,json,os,pathlib,statistics as st,subprocess as sp
a=argparse.ArgumentParser();a.add_argument('--jobs',nargs='+');a.add_argument('--seed',type=int,default=1);a.add_argument('--launches',type=int,default=9);a.add_argument('--any',action='store_true')
a.add_argument('--cpu',default='0');a.add_argument('--out',default='out');a=a.parse_args()
P=pathlib.Path(__file__).resolve().parent;O=pathlib.Path(a.out).resolve();B=O/'build';B.mkdir(parents=True,exist_ok=True)
F=['cc','-O3','-march=native','-ffast-math','-fno-math-errno','-funroll-loops','-fPIC','-shared']
sp.run(['cc','-O2',P/'duelmany.c','-o',B/'duel','-ldl','-lm'],check=True);out=[]
for j in a.jobs:
    b,*fs=j.split(':');so=[]
    keep=[]
    for i,f in enumerate([*fs,fs[0]]):          # last one is the reference again, as the null
        q=B/f'{b}_{i}.so'
        if sp.run([*F,P/f,'-o',q],stderr=sp.DEVNULL).returncode==0: so.append(q);keep.append(f)
        else: print(json.dumps(dict(board=b,cand=f,build='FAILED')),flush=True);assert i,'reference did not build'
    fs=keep[:-1]
    n={'256':30,'512':24,'1024':10,'2048':2}.get(b,40);g=[[] for _ in so[1:]];same=[1]*len(g)
    for L in range(a.launches):
        t=sp.run(['taskset','-c',a.cpu,B/'duel',b,str(n),str(a.seed*1000+L),*so],capture_output=True,text=True,check=True,env={**os.environ,**({'ANY':'1'} if a.any else {})})
        for l in t.stdout.splitlines(): i,ok,x,*_=l.split();g[int(i)].append(float(x));same[int(i)]=0 if ok=='0' or not same[int(i)] else max(same[int(i)],int(ok))
    for f,x,s in zip([*fs[1:],'null'],g,same): out.append(dict(board=b,ref=fs[0],cand=f,identical=s,median=round(st.median(x),3),lo=min(x),hi=max(x),pos=sum(v>0 for v in x),n=len(x)));print(json.dumps(out[-1]),flush=True)
json.dump(out,open(O/'versus.json','w'),indent=1)
