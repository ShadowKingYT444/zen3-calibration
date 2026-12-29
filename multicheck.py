"""Second opinion: many kernels of one board in the shuffled multi.c timer. --jobs board:ref.c:cand.c... ; median speed against ref per launch"""
import argparse,collections,csv,json,os,pathlib,random,statistics as st,subprocess as sp
a=argparse.ArgumentParser();a.add_argument('--jobs',nargs='+');a.add_argument('--out',default='out');a.add_argument('--launches',type=int,default=9);a.add_argument('--seed',type=int,default=1);a=a.parse_args()
P=pathlib.Path(__file__).resolve().parent;O=pathlib.Path(a.out).resolve();B=O/'build';B.mkdir(parents=True,exist_ok=True);out=[]
sp.run(['cc','-O2','-march=native',P/'multi.c','-o',B/'multi','-ldl','-lm'],check=True)
for j in a.jobs:
    b,*f=j.split(':');f=f+[f[0]];so=[]
    for i,x in enumerate(f): so.append(B/f'k{i}_{len(out)}.so');sp.run(['cc','-O3','-march=native','-ffast-math','-fno-math-errno','-funroll-loops','-fPIC','-shared',P/x,'-o',so[-1]],check=True,stderr=sp.DEVNULL)
    G=collections.defaultdict(list)
    for L in range(a.launches):
        o=list(range(len(f)));random.Random(a.seed*100+L).shuffle(o)
        t=sp.run(['taskset','-c','0',B/'multi',b,'15',str(a.seed*7919+L*101),'4',*[so[i] for i in o]],text=True,capture_output=True);assert not t.returncode,t.stderr[-300:]
        T=collections.defaultdict(list)
        for r in csv.reader(t.stdout.splitlines()[1:]): T[o[int(r[0])]].append(float(r[6])/float(r[5]))
        for i in T: G[i].append(100*(st.median(T[0])/st.median(T[i])-1))
    for i in range(1,len(f)): x=G[i];out.append(dict(board=b,ref=f[0],cand=f[i] if i<len(f)-1 else 'null',median=round(st.median(x),2),lo=round(min(x),2),hi=round(max(x),2)));print(json.dumps(out[-1]),flush=True)
json.dump(out,open(O/'multicheck.json','w'),indent=1)
