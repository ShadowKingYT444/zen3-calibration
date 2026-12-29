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
ESC={'n':'\n','t':'\t','"':'"','\\':'\\'}
ASM=re.compile(r'\b(?:__asm__|asm|__asm)\s*(?:__volatile__|volatile|__inline__|inline)?\s*\(');LIT=re.compile(r'\s*"((?:[^"\\]|\\.)*)"')
def texts(c):
    """Assembly template of every asm statement after preprocessing."""
    t=sp.run([*F[:-2],'-E','-P',c],capture_output=True,text=True).stdout;out=[]
    for m in ASM.finditer(t):
        i=m.end();q=[]
        while (l:=LIT.match(t,i)): q.append(l[1]);i=l.end()
        x=re.sub(r'\\(.)',lambda e:ESC.get(e[1],e[0]),''.join(q))
        out.append((x,not re.match(r'\s*\)',t[i:i+9])))
    return out
BASE={}
OPR=re.compile(r'%[%{}|]|%(\[\w+\]|[a-z]?\d+)')
def patch(asm,o,n):
    """Replace one asm template in compiled output, reusing the registers the compiler picked. None if not found."""
    (o,eo),(n,en)=o,n
    if not eo: return asm.replace(o,n) if o and o in asm else None
    names={};pat='';i=0
    for m in OPR.finditer(o):
        pat+=re.escape(o[i:m.start()]);i=m.end()
        if not m[1]: pat+=re.escape(m[0][1])
        elif m[1] in names: pat+=f'(?P=g{names[m[1]]})'
        else: names[m[1]]=len(names);pat+=f'(?P<g{names[m[1]]}>[^\\n]+?)'
    pat+=re.escape(o[i:])
    if any(m[1] and m[1] not in names for m in OPR.finditer(n)): return None
    r,k=re.subn(pat,lambda q:OPR.sub(lambda m:m[0][1] if not m[1] else q[f'g{names[m[1]]}'],n),asm)
    return r if k else None
def prepare(b,s):
    c=B/f'{b}_ref.c';c.write_text(s);sp.run([*F,'-S',c,'-o',c.with_suffix('.s')],check=True,stderr=sp.DEVNULL);BASE[b]=(texts(c),c.with_suffix('.s').read_text())
fast=[0,0]
def build(x,b=None):
    s,so=x;c=so.with_suffix('.c');c.write_text(s)
    if b in BASE:
        old,asm=BASE[b];new=texts(c)
        if new==old: return False                 # change never reaches the assembly
        if len(new)==len(old):
            for o,n in dict.fromkeys((o,n) for o,n in zip(old,new) if o!=n):
                asm=patch(asm,o,n)
                if asm is None: break
            else:
                z=so.with_suffix('.s');z.write_text(asm);ok=sp.run(['cc','-shared',z,'-o',so],stderr=sp.DEVNULL).returncode==0;z.unlink();fast[0]+=1;return ok
    fast[1]+=1
    return sp.run([*F,c,'-o',so],stderr=sp.DEVNULL).returncode==0
def duel(b,pairs,seed,ref,cs):
    t=sp.run(['taskset','-c',a.cpu,B/'duel',str(b),str(pairs),str(seed),ref,*cs],capture_output=True,text=True)
    if t.returncode: return [(0,0,0,1)]*len(cs)
    return [(int(z[1]),float(z[2]),int(z[3]),int(z[4])) for z in (l.split() for l in t.stdout.splitlines())]
res=[]
for job in a.jobs:
    b,f=job.split(':');b=int(b);base=(P/f).read_text();rng=random.Random(a.seed*1000+b);best=base;T=time.time();n=valid=0;steps=[]
    pre=B/f'{b}_base.so';assert build((base,pre));prepare(b,base);cur=pre;seen={base};k=24
    pairs={256:16,512:10,1024:6}.get(b,20);seed=a.seed*100000+b
    print(b,'runs',len(runs(base)),'tokens',sum(map(len,runs(base))),'prefetches',len(PF.findall(base)),flush=True)
    while time.time()-T<a.seconds:
        batch=[]
        while len(batch)<k:
            s,l=mutate(best,rng)
            if s not in seen: seen.add(s);batch.append((s,l,B/f'{b}_{n}.so'));n+=1
        with ThreadPoolExecutor(2) as x: good=[q for q,g in zip(batch,x.map(lambda q:build((q[0],q[2]),b),batch)) if g]
        seed+=1;r=duel(b,pairs,seed,cur,[so for *_,so in good]) if good else [];valid+=sum(z[0] for z in r)
        top=[q for z,q in sorted(zip(r,good),key=lambda z:-z[0][1]) if z[0] and z[1]>.12][:4]
        if top:
            seed+=1;r=duel(b,pairs*3,seed,cur,[q[2] for q in top]);z,q=max(zip(r,top),key=lambda z:z[0][1])
            if z[0] and z[1]>.1 and z[2]>=.7*z[3]:
                seed+=1;y=duel(b,pairs*3,seed,cur,[q[2]])[0]
                if y[0] and y[1]>.1 and y[2]>=.7*y[3]:
                    best=q[0];cur=B/f'{b}_best{len(steps)}.so';build((best,cur));prepare(b,best);steps.append((round(time.time()-T),round(z[1],3),round(y[1],3),q[1]));print(b,steps[-1],flush=True)
        for *_,so in batch:
            for e in ('.so','.c'): so.with_suffix(e).unlink(missing_ok=True)
    hold=[duel(b,pairs*3,seed+100+i,pre,[cur])[0] for i in range(5)] if steps else []
    null=[duel(b,pairs*3,seed+200+i,pre,[pre])[0][1] for i in range(3)]
    (O/f'best_{b}.c').write_text(best);res.append(dict(board=b,base=f,tried=n,valid=valid,fast=fast[:],steps=steps,holdout=hold,null=null));print(json.dumps(res[-1]),flush=True)
    json.dump(res,open(O/'search.json','w'),indent=1)
