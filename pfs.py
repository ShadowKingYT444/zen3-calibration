"""Screen text edits (pfgen.py) of one kernel. --jobs BOARD:SRC:MUT.json . Builds each variant, checks the output bit for bit, and times it
in pairs against the unchanged kernel, on two cores. Writes pfs.json {name:[median gain per launch]}. A name a+b applies both edits."""
import argparse,json,os,pathlib,random,subprocess as sp,time
from concurrent.futures import ThreadPoolExecutor
P=pathlib.Path(__file__).resolve().parent;T0=time.time();a=argparse.ArgumentParser()
a.add_argument('--jobs',nargs='+');a.add_argument('--seed',type=int,default=1);a.add_argument('--budget',type=float,default=840);a=a.parse_args()
O=P/'out';B=O/'build';B.mkdir(parents=True,exist_ok=True);F=['cc','-O3','-march=native','-ffast-math','-fno-math-errno','-funroll-loops','-fPIC','-shared']
sp.run(['cc','-O2','-march=native',P/'duelmany.c','-o',B/'duel','-ldl','-lm'],check=True);R={}
for J,j in enumerate(a.jobs):
    b,f,m=j.split(':');src=(P/f).read_text();M=json.load(open(P/m));random.Random(a.seed).shuffle(M);stop=T0+a.budget*(J+1)/len(a.jobs)
    ref=B/f'{b}_ref.so';sp.run([*F,P/f,'-o',ref],check=True,stderr=sp.DEVNULL);r=R[b]={}
    def build(x):
        i,v=x;s=src
        if time.time()>T0+a.budget*(J+.55)/len(a.jobs): return None
        for p,q,n in sorted(v['edits'],reverse=True): s=s[:p]+n+s[q:]
        c=B/f'{b}_{i}.c';c.write_text(s);so=B/f'{b}_{i}.so'
        return (v['name'],so) if sp.run([*F,c,'-o',so],stderr=sp.DEVNULL).returncode==0 else None
    with ThreadPoolExecutor(4) as x: V=[y for y in x.map(build,enumerate(M)) if y]
    print(b,len(M),'edits',len(V),'built',round(time.time()-T0),'s',flush=True);V.append(('null',ref))
    n={'256':24,'512':14,'1024':6,'2048':2}.get(b,40);G=[V[i:i+7] for i in range(0,len(V),7)]
    def lane(c):
        k=0
        while time.time()<stop:
            g=G[(k*2+(c>0)+(k*2//len(G))%2)%len(G)];g=g+[('null',ref)]
            t=sp.run(['taskset','-c',str(c),B/'duel',b,str(n),str(a.seed*100000+k*2+(c>0)),ref,*[y[1] for y in g]],capture_output=True,text=True)
            for l in t.stdout.splitlines():
                i,ok,z,*_=l.split();r.setdefault(g[int(i)][0],[]).append(round(float(z),3) if ok=='1' else None)
            k+=1
    with ThreadPoolExecutor(2) as x: list(x.map(lane,(0,2)))
    json.dump(R,open(O/'pfs.json','w'))
print('done',round(time.time()-T0),'s')
