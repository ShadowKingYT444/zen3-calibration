"""Dependency-safe instruction order and operand order search on compiled assembly.
Only moves that respect register, flag and memory dependencies are tried; every candidate must also be bit-identical to the base."""
import argparse,json,pathlib,random,re,subprocess as sp,time
from concurrent.futures import ThreadPoolExecutor
G={}
for q,n in (('ax','a'),('bx','b'),('cx','c'),('dx','d')): G.update({f'r{q}':q,f'e{q}':q,q:q,n+'l':q,n+'h':q})
for q in ('si','di','bp','sp'): G.update({f'r{q}':q,f'e{q}':q,q:q,q+'l':q})
for i in range(8,16): G.update({f'r{i}{s}':f'r{i}' for s in ('','d','w','b')})
RX=re.compile(r'%([a-z]+[0-9]*[a-z]*)')
def reg(x):
    m=re.fullmatch(r'%(?:[xy]mm)(\d+)',x)
    return 'v'+m[1] if m else G.get(x[1:]) if x.startswith('%') else None
def split(s):
    out=[];d=0;c=''
    for ch in s:
        if ch==','and not d: out.append(c.strip());c='';continue
        d+=(ch=='(')-(ch==')');c+=ch
    return out+[c.strip()] if c.strip() else out
NOREAD=re.compile(r'v?mov(?!s[sd]$)\w*|vbroadcast\w+|vextractf128|vperm\w+|vcvt\w+|lea[ql]?|mov[ql]?')
ARITH=re.compile(r'(add|sub|and|or|xor|neg|inc|dec|shl|shr|sar|sal|not|imul)[qlbw]?')
VEC=re.compile(r'v(add|sub|mul|fmadd\d+|fnmadd\d+|fmsub\d+|fnmsub\d+|xor|and|or|andn|min|max|hadd|shuf|unpck[lh]|permil|blend|blendv|div|sqrt|movh|movl|movsh|movsl)p?[sd]?s?|vmov\w+|vbroadcast\w+|vextractf128|vinsertf128|vperm2f128|vpermps|vpermd|vp(add|sub|and|or|xor|max|min|cmpeq|cmpgt|sll|srl|sra)\w*')
def info(line):
    """(reads, writes, mem, commutable) or None when the line must not move. mem=(kind,base text,lo,hi)."""
    s=line.split('#')[0].strip().rstrip(';').strip();s=re.sub(r'^(\{\w+\}\s*)+','',s)
    if not s or s.startswith('.') or s.endswith(':') or ';' in s: return None
    p=s.split(None,1);op=p[0];a=split(p[1]) if len(p)>1 else []
    if op.startswith('prefetch'): return {G[r] for r in RX.findall(a[0]) if r in G},set(),None,False
    vec=bool(VEC.fullmatch(op));lea=op in('lea','leaq','leal');mov=op in('mov','movq','movl');ar=ARITH.fullmatch(op);cmp=op in('cmp','cmpq','cmpl','test','testq','testl','testb','vptest','vucomiss','vcomiss','vtestps')
    if not(vec or lea or mov or ar or cmp) or not a: return None
    R=set();W=set();mem=None
    for k,x in enumerate(a):
        last=k==len(a)-1
        if '(' in x or not x.startswith(('%','$')):
            rs=RX.findall(x)
            if any(r not in G and r!='rip' for r in rs): return None
            R|={G[r] for r in rs if r in G}
            if lea: continue
            if '%'in x.split('(')[0]: return None        # segment override
            m=re.match(r'([^(]*)(\(.*\))?$',x)
            try: off=eval(m[1] or '0',{'__builtins__':{}}) ;base=re.sub(r'\s','',m[2] or '')
            except Exception: off=0;base='sym:'+x
            store=last and not cmp and (vec and op.startswith(('vmov','vextract')) or mov or ar)
            if last and vec and not store: return None
            mem=('s' if store else 'l',base,off,off+64)
            if not base.startswith('sym:'): mem=(mem[0],base,off,off+(32 if vec else 8))
        elif x.startswith('%'):
            r=reg(x)
            if r is None: return None
            if last and not cmp:
                W.add(r)
                if not NOREAD.fullmatch(op) or op in('vmovhps','vmovlps','vmovss','vmovsd') or op.startswith('vinsert'): R.add(r)
                if vec and len(a)>=3 and not op.startswith(('vfm','vfnm')): R.discard(r); R|={reg(y) for y in a[:-1] if y.startswith('%')}
            else: R.add(r)
    if ar or cmp: W.add('flags')
    if vec and op in('vaddps','vmulps') or op.startswith(('vfmadd231p','vfnmadd231p')): c=len(a)==3 and a[0].startswith('%') and a[1].startswith('%') and a[0]!=a[1]
    else: c=False
    return R,W,mem,c
def free(x,y):
    """True when instructions x and y may change places."""
    if x[1]&(y[0]|y[1]) or y[1]&x[0]: return False
    m,n=x[2],y[2]
    if m and n and 's' in(m[0],n[0]):
        if m[1].startswith('sym:') or n[1].startswith('sym:') or m[1]!=n[1]: return False
        return m[3]<=n[2] or n[3]<=m[2]
    return True
def load(text):
    """Lines and straight-line regions of (line index). Several instructions on one line are separated first."""
    mac={}
    for m in re.finditer(r'^\.macro (\w+) ([\w,]+)\n([^\n]*)\n\.endm$',text,re.M): mac[m[1]]=(m[2].split(','),m[3])
    def expand(l):
        """Open single-instruction assembler macros so that their operands are visible."""
        p=l.strip().split(None,1)
        if not p or p[0] not in mac: return l
        n,b=mac[p[0]];v=split(p[1]) if len(p)>1 else []
        if len(v)!=len(n): return l
        return '\t'+re.sub(r'\\(\w+)',lambda q:v[n.index(q[1])],b)
    if mac: text='\n'.join(';'.join(expand(t) for t in l.split(';')) if '"' not in l and '#' not in l else l for l in text.split('\n'))
    L=[]
    for l in text.split('\n'):
        t=l.split('#')[0]
        if ';' in t and '"' not in t: L+=['\t'+q.strip() for q in t.split(';') if q.strip()]
        else: L.append(l)
    I=[info(l) for l in L];out=[];cur=[]
    for k,l in enumerate(L):
        if I[k]: cur.append(k)
        elif l.strip() and not l.strip().startswith(('#','.loc','.cfi')) or not l.strip() and 0:
            if len(cur)>=5: out.append(cur)
            cur=[]
    if len(cur)>=5: out.append(cur)
    return L,I,out
def swap_ops(l):
    m=re.match(r'(\s*(?:\{\w+\}\s*)*v\w+\s+)(%\w+)(\s*,\s*)(%\w+)(.*)$',l);return m[1]+m[4]+m[3]+m[2]+m[5]
LAYOUT=False
def entries(L,reg_):
    """Function labels at or above executed code: moving them shifts code without changing any instruction."""
    f={m[1] for l in L for m in [re.match(r'\s*\.type\s+([\w.]+),\s*@function',l)] if m};out=set()
    for r in reg_:
        k=r[0]
        while k>=0 and not (re.fullmatch(r'(?:\s*\.skip \d+,0xcc\n)?([\w.]+):',L[k].rstrip()) and L[k].split('\n')[-1].rstrip()[:-1] in f): k-=1
        if k>=0: out.add(k)
    return sorted(out)
def layout(L,reg_,rng):
    L=L[:];log=[]
    for _ in range(rng.choice((1,1,2,3))):
        e=entries(L,reg_)
        if e and rng.random()<.35:
            k=rng.choice(e);n=rng.choice((0,8,16,24,32,40,48,56))+64*rng.choice((0,0,0,1,2,3,5,8,16,32));L[k]=(f'\t.skip {n},0xcc\n' if n else '')+L[k].split('\n')[-1];log.append(f"entry {L[k].split(chr(10))[-1][:20]} {n}")
        else:
            hot=rng.choices(reg_,[len(r) for r in reg_])[0];t=rng.choice(('{disp32} ','{vex3} '))
            c=[k for k in hot if L[k].strip().lstrip('{').startswith(('v','disp32','vex3')) and (t!='{disp32} ' or re.search(r'-?\d*\(%r',L[k]))]
            if c:
                k=rng.choice(c)
                L[k]=L[k].replace(t,'',1) if t in L[k] else re.sub(r'^(\s*)',r'\1'+t,L[k],count=1);log.append(('~'+t+L[k].strip())[:44])
    return L,'; '.join(log)
def mutate(L,I,reg_,rng):
    """One to four legal edits; returns new lines, new info and a log."""
    if LAYOUT and rng.random()<.8:
        M,l=layout(L,reg_,rng);return M,I[:],l
    L=L[:];I=I[:];log=[];hot=rng.choices(reg_,[len(r) for r in reg_])[0]
    for _ in range(rng.choice((1,1,1,2,2,3,4))):
        if rng.random()<.7:
            i=rng.randrange(len(hot));d=rng.choice((-1,1));w=rng.choice((1,1,1,2,2,3,4,6));j=i;n=0
            while n<w and 0<=j+d<len(hot) and free(I[hot[j]],I[hot[j+d]]):
                a,b=hot[j],hot[j+d];L[a],L[b]=L[b],L[a];I[a],I[b]=I[b],I[a];j+=d;n+=1
            if n: log.append(f'{L[hot[j]].strip()[:44]} {d*n:+d}')
        elif rng.random()<.8:
            c=[k for k in hot if I[k][3]]
            if c: k=rng.choice(c);L[k]=swap_ops(L[k]);log.append('commute '+L[k].strip()[:40])
        else:
            c=[k for k in hot if L[k].strip().startswith('v') and '{vex3}' not in L[k]]
            c3=[k for k in hot if '{vex3}' in L[k]]
            if c3 and rng.random()<.5: k=rng.choice(c3);L[k]=L[k].replace('{vex3} ','',1);log.append('-vex3 '+L[k].strip()[:36])
            elif c: k=rng.choice(c);L[k]=re.sub(r'^(\s*)',r'\1{vex3} ',L[k],count=1);log.append('+vex3 '+L[k].strip()[:36])
    return L,I,'; '.join(log)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--jobs',nargs='+');a.add_argument('--seconds',type=float,default=85);a.add_argument('--seed',type=int,default=1)
    a.add_argument('--cpu',default='0');a.add_argument('--out',default='out');a.add_argument('--layout',action='store_true');a.add_argument('--timer',default='duel');a.add_argument('--drift',action='store_true');a=a.parse_args();LAYOUT=a.layout
    P=pathlib.Path(__file__).resolve().parent;O=pathlib.Path(a.out).resolve();B=O/'build';B.mkdir(parents=True,exist_ok=True)
    F=['cc','-O3','-march=native','-ffast-math','-fno-math-errno','-funroll-loops','-fPIC']
    sp.run(['cc','-O2',P/'duelmany.c','-o',B/'duel','-ldl','-lm'],check=True)
    def build(x):
        L,so=x;z=so.with_suffix('.s');z.write_text('\n'.join(L));ok=sp.run(['cc','-shared',z,'-o',so],stderr=sp.DEVNULL).returncode==0;z.unlink();return ok
    def duel(b,pairs,seed,ref,cs):
        t=sp.run(['taskset','-c',a.cpu,B/'duel',str(b),str(pairs),str(seed),ref,*cs],capture_output=True,text=True)
        return [(0,0,0,1)]*len(cs) if t.returncode else [(int(z[1]),float(z[2]),int(z[3]),int(z[4])) for z in (l.split() for l in t.stdout.splitlines())]
    if a.timer=='multi':
        import csv,statistics as st
        sp.run(['cc','-O2','-march=native',P/'multi.c','-o',B/'multi','-ldl','-lm'],check=True);same=duel
        def duel(b,pairs,seed,ref,cs):
            """Speed in the timer that was calibrated on judge scores; bit identity still comes from duelmany."""
            ok=[z[0]==1 for z in same(b,1,seed,ref,cs)];n=max(1,pairs//12);G=[[] for _ in cs]
            for l in range(n):
                for x in range(0,len(cs),10):
                    o=[(-1,ref)]+[(i,cs[i]) for i in range(x,min(x+10,len(cs))) if ok[i]];random.Random(seed*31+l*7+x).shuffle(o)
                    if len(o)<2: continue
                    t=sp.run(['taskset','-c',a.cpu,B/'multi',str(b),'12',str(seed*13+l*101+x),'4',*[c for _,c in o]],capture_output=True,text=True)
                    if t.returncode: continue
                    T={}
                    for r in csv.reader(t.stdout.splitlines()[1:]): T.setdefault(o[int(r[0])][0],{})[r[4]]=float(r[6])/float(r[5])
                    for i in T:
                        if i>=0: G[i]+=[100*(T[-1][k]/v-1) for k,v in T[i].items() if k in T[-1]]
            return [(int(q),st.median(g),sum(v>0 for v in g),len(g)) if q and g else (0,0,0,1) for q,g in zip(ok,G)]
    def executed(L,regs,b,ref):
        """Keep the regions that run for an N x N x N call: a trap planted there must break the call."""
        c=[]
        for n,r in enumerate(regs): M=L[:];M[r[0]]='\tud2\n'+M[r[0]];c.append((M,B/f'trap{n}.so'))
        with ThreadPoolExecutor(2) as x: ok=list(x.map(build,c))
        assert all(ok),'trap build';r=(same if a.timer=='multi' else duel)(b,1,1,ref,[so for _,so in c]);[so.unlink() for _,so in c]
        return [q for q,z in zip(regs,r) if not z[0]]
    res=[]
    for job in a.jobs:
        b,f=job.split(':');b=int(b);rng=random.Random(a.seed*1000+b);T=time.time()
        pre=B/f'{b}_base.so';s=sp.run([*F,'-S',P/f,'-o','-'],check=True,capture_output=True,text=True).stdout
        L,I,regs=load(s);assert build((L,pre));al=len(regs);regs=executed(L,regs,b,pre);cur=pre;n=valid=0;steps=[];seed=a.seed*1000000+b*1000;pairs={256:12,512:8,1024:5}.get(b,16);k=40
        best=(L,I,cur);nd=na=back=0;print(b,f,'regions',al,'executed',len(regs),'instructions',sum(map(len,regs)),flush=True);seen=set()
        while time.time()-T<a.seconds:
            batch=[]
            while len(batch)<k:
                M,J,l=mutate(L,I,regs,rng);h=hash('\n'.join(M))
                if l and h not in seen: seen.add(h);batch.append((M,J,l,B/f'{b}_{n}.so'));n+=1
            with ThreadPoolExecutor(2) as x: good=[q for q,g in zip(batch,x.map(build,[(q[0],q[3]) for q in batch])) if g]
            seed+=1;r=duel(b,pairs,seed,cur,[q[3] for q in good]) if good else [];valid+=sum(z[0] for z in r)
            top=[q for z,q in sorted(zip(r,good),key=lambda z:-z[0][1]) if z[0] and z[1]>.1][:6]
            if top:
                seed+=1;r=duel(b,pairs*3,seed,cur,[q[3] for q in top]);top=[(z,q) for z,q in sorted(zip(r,top),key=lambda z:-z[0][1]) if z[0] and z[1]>.08 and z[2]>=.7*z[3]][:2]
                for z,q in top:                             # two more fresh processes, both must agree
                    y=[]
                    for _ in range(2): seed+=1;y.append(duel(b,pairs*3,seed,cur,[q[3]])[0])
                    if all(v[0] and v[1]>.06 and v[2]>=.65*v[3] for v in y):
                        L,I=q[0],q[1];new=B/f'{b}_best{len(steps)}.so';build((L,new));cur=new;steps.append((round(time.time()-T),round(z[1],3),[round(v[1],3) for v in y],q[2]));print(b,steps[-1],flush=True);break
            if a.drift and good:
                # Neutral walk: take a step that is not measurably slower, compare with the best version every eighth step.
                c=[q for z,q in zip(r,good) if z[0] and z[1]>-.03 and q[3].exists() and q[0] is not L]
                if c:
                    q=rng.choice(c);seed+=1;y=duel(b,pairs*2,seed,cur,[q[3]])[0]
                    if y[0] and y[1]>-.03: L,I=q[0],q[1];new=B/f'{b}_walk{nd%2}_{nd}.so';build((L,new));cur=new;nd+=1;na+=1
                if na>=8:
                    na=0;y=[]
                    for _ in range(4): seed+=1;y.append(duel(b,pairs*3,seed,best[2],[cur])[0])
                    m=sorted(v[1] for v in y);v=(m[1]+m[2])/2
                    if all(z[0] for z in y) and v>.1 and m[0]>.02: best=(L,I,cur);steps.append((round(time.time()-T),round(v,3),[round(z,3) for z in m],f'walk {nd}'));print(b,steps[-1],flush=True)
                    elif not all(z[0] for z in y) or v<-.08: L,I,cur=best;back+=1
            for q in batch: q[3].unlink(missing_ok=True)
        if a.drift: L,I,cur=best;print('walk steps',nd,'returns',back,flush=True)
        hold=[duel(b,pairs*3,seed+100+i,pre,[cur])[0] for i in range(7)] if steps else [];null=[duel(b,pairs*3,seed+200+i,pre,[pre])[0][1] for i in range(5)]
        (O/f'best_{b}.s').write_text('\n'.join(L));res.append(dict(board=b,base=f,tried=n,valid=valid,steps=steps,holdout=hold,null=null));print(json.dumps(res[-1])[:1500],flush=True)
        json.dump(res,open(O/'search.json','w'),indent=1)
