"""Hill-climb instruction order and prefetch distance on this machine. Every step must be bit-identical to the base."""
import argparse,json,os,pathlib,random,re,subprocess as sp,time
from concurrent.futures import ThreadPoolExecutor
a=argparse.ArgumentParser();a.add_argument('--jobs',nargs='+');a.add_argument('--seconds',type=float,default=130);a.add_argument('--seed',type=int,default=1)
a.add_argument('--cpu',default='0');a.add_argument('--out',default='out');a=a.parse_args()
P=pathlib.Path(__file__).resolve().parent;O=pathlib.Path(a.out).resolve();B=O/'build';B.mkdir(parents=True,exist_ok=True)
F=['cc','-O3','-march=native','-ffast-math','-fno-math-errno','-funroll-loops','-fPIC','-shared']
sp.run(['cc','-O2',P/'duelmany.c','-o',B/'duel','-ldl','-lm'],check=True)
TOK=re.compile(r'(?:W3 )?[A-Za-z][A-Za-z0-9]{0,2}\((?:[^()"]|\([^()]*\))*\)')
PF=re.compile(r'(prefetch\w*\s+|F\(t[012],)(-?\d+)(?=\(|\+)')
def runs(s):
    out=[];cur=[]
    for m in TOK.finditer(s):
        if cur and re.fullmatch(r'\s*(\\\n)?\s*',s[cur[-1].end():m.start()]): cur.append(m)
        else:
            if len(cur)>=6: out.append(cur)
            cur=[m]
    if len(cur)>=6: out.append(cur)
    return [[(m.start(),m.end()) for m in c] for c in out if not re.search(r';|\breturn\b|=',s[c[0].start():c[-1].end()])]
def mutate(s,rng):
    r=runs(s);p=list(PF.finditer(s));n=rng.choice((1,1,1,2,3));log=[]
    for _ in range(n):
        if p and rng.random()<.25:
            m=rng.choice(list(PF.finditer(s)));v=int(m[2])+rng.choice((-512,-256,-128,-64,64,128,256,512));s=s[:m.start(2)]+str(v)+s[m.end(2):];log.append(f'pf {m[2]}->{v}')
        elif r:
            c=rng.choice(runs(s));i=rng.randrange(len(c)-1);j=min(len(c)-1,i+rng.choice((1,1,1,2,3)))
            if rng.random()<.5: i,j=j,i
            t=[s[x:y] for x,y in c];gap=[s[c[k][1]:c[k+1][0]] for k in range(len(c)-1)]+[''];q=t.pop(i);t.insert(j,q)
            s=s[:c[0][0]]+''.join(x+y for x,y in zip(t,gap))+s[c[-1][1]:];log.append(f'move {q} {j-i:+d}')
    return s,'; '.join(log)
def build(x):
    s,so=x;c=so.with_suffix('.c');c.write_text(s);return sp.run([*F,c,'-o',so],stderr=sp.DEVNULL).returncode==0
def duel(b,pairs,seed,ref,cs):
    t=sp.run(['taskset','-c',a.cpu,B/'duel',str(b),str(pairs),str(seed),ref,*cs],capture_output=True,text=True)
    if t.returncode: return [(0,0,0,1)]*len(cs)
    return [(int(z[1]),float(z[2]),int(z[3]),int(z[4])) for z in (l.split() for l in t.stdout.splitlines())]
res=[]
for job in a.jobs:
    b,f=job.split(':');b=int(b);base=(P/f).read_text();rng=random.Random(a.seed*1000+b);best=base;T=time.time();n=valid=0;steps=[]
    pre=B/f'{b}_base.so';assert build((base,pre));cur=pre;seen={base};k=12
    pairs={256:16,512:10,1024:6}.get(b,20);seed=a.seed*100000+b
    print(b,'runs',len(runs(base)),'tokens',sum(map(len,runs(base))),'prefetches',len(PF.findall(base)),flush=True)
    while time.time()-T<a.seconds:
        batch=[]
        while len(batch)<k:
            s,l=mutate(best,rng)
            if s not in seen: seen.add(s);batch.append((s,l,B/f'{b}_{n}.so'));n+=1
        with ThreadPoolExecutor(2) as x: good=[q for q,g in zip(batch,x.map(build,[(s,so) for s,_,so in batch])) if g]
        seed+=1;r=duel(b,pairs,seed,cur,[so for *_,so in good]) if good else [];valid+=sum(z[0] for z in r)
        top=[q for z,q in sorted(zip(r,good),key=lambda z:-z[0][1]) if z[0] and z[1]>.1][:3]
        if top:
            seed+=1;r=duel(b,pairs*3,seed,cur,[q[2] for q in top]);z,q=max(zip(r,top),key=lambda z:z[0][1])
            if z[0] and z[1]>.08 and z[2]>=.65*z[3]:
                seed+=1;y=duel(b,pairs*3,seed,cur,[q[2]])[0]
                if y[0] and y[1]>.05 and y[2]>=.6*y[3]:
                    best=q[0];cur=B/f'{b}_best{len(steps)}.so';build((best,cur));steps.append((round(time.time()-T),round(z[1],3),round(y[1],3),q[1]));print(b,steps[-1],flush=True)
        for *_,so in batch:
            for e in ('.so','.c'): so.with_suffix(e).unlink(missing_ok=True)
    hold=[duel(b,pairs*3,seed+100+i,pre,[cur])[0] for i in range(5)] if steps else []
    null=[duel(b,pairs*3,seed+200+i,pre,[pre])[0][1] for i in range(3)]
    (O/f'best_{b}.c').write_text(best);res.append(dict(board=b,base=f,tried=n,valid=valid,steps=steps,holdout=hold,null=null));print(json.dumps(res[-1]),flush=True)
    json.dump(res,open(O/'search.json','w'),indent=1)
