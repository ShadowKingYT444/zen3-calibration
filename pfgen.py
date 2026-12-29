"""pfgen.py SRC OUT.json : every single change to a prefetch in SRC (level, distance, removal) and to code padding, as text edits."""
import re,sys,json
s=open(sys.argv[1]).read();M=[];pos=0;cm=False
P=re.compile(r'prefetch(t0|t1|t2|nta|w)(?=[ "])');C=re.compile(r'\b(PF0|PF1)\(')
def add(n,e):
    if e: M.append(dict(name=n,edits=e))
L=[]
for i,l in enumerate(s.split('\n')):
    L.append((i+1,pos,l));pos+=len(l)+1
code=[];inc=False
for i,p,l in L:
    t=l
    if inc: 
        if '*/' in l: inc=False
        continue
    if l.lstrip().startswith('/*') and '*/' not in l: inc=True;continue
    if l.lstrip().startswith(('/*','//')) and l.rstrip().endswith('*/'): continue
    code.append((i,p,l))
def asm(i,p,l):
    h=list(P.finditer(l))
    if not h: return
    k=set(m.group(1) for m in h)
    for new in ('t0','t1','w') if 'w' in k else ('t0','t1','nta'):
        if k!={new}: add(f'{i}:{new}',[(p+m.start(1),p+m.end(1),new) for m in h if m.group(1)!=new])
    D=[(m,re.match(r'(?:t0|t1|t2|nta|w) (\d+)',l[m.start(1):])) for m in h];D=[(m,q) for m,q in D if q]
    for d in (-1024,-512,-256,256,512,1024,2048):
        if D and all(int(q.group(1))+d>=0 for _,q in D): add(f'{i}:{d:+d}',[(p+m.start(1)+q.start(1),p+m.start(1)+q.end(1),str(int(q.group(1))+d)) for m,q in D])
    e=[(p+m.start(),p+m.end(),'') for m in re.finditer(r'prefetch\w+ [^"\\#]*\\n(\\t)?',l)]
    if len(e)==len(h): add(f'{i}:drop',e)
    if len(e)==len(h) and len(e)>1: add(f'{i}:half',e[1::2])
for i,p,l in code:
    asm(i,p,l)
    h=[m for m in C.finditer(l) if not l.startswith('#define '+m.group(1))]
    if h:
        for a,b in (('PF0','PF1'),('PF1','PF0')):
            add(f'{i}:{b}',[(p+m.start(1),p+m.end(1),b) for m in h if m.group(1)==a])
        add(f'{i}:drop',[(p+m.start(1),p+m.end(1),'(void)') for m in h])
        if len(h)>1: add(f'{i}:half',[(p+m.start(1),p+m.end(1),'(void)') for m in h[1::2]])
        if 2<=len(h)<=16:
            for k,m in enumerate(h): add(f'{i}:no{k}',[(p+m.start(1),p+m.end(1),'(void)')])
        for m in re.finditer(r'\(u \+ (\d)\)',l):
            for k in (1,2,3,4,6,8):
                if k!=int(m.group(1)): add(f'{i}:u+{k}',[(p+m.start(1),p+m.end(1),str(k))])
        for m in re.finditer(r'\b([1-9])\s*\*\s*(s|ldc|sc|2048|1024|stride|LDC|LDN)\b',l):
            for k in (1,2,3,4,6,8):
                if k!=int(m.group(1)): add(f'{i}:{m.group(0)}->{k}',[(p+m.start(1),p+m.end(1),str(k))])
    m=re.match(r'#define PFS (\d)',l)
    if m:
        for k in (0,1,2,3,4,6):
            if k!=int(m.group(1)): add(f'{i}:PFS={k}',[(p+m.start(1),p+m.end(1),str(k))])
    for m in re.finditer(r'\.skip (\d+),0xcc',l):
        for d in (64,-64,1024,2048):
            if int(m.group(1))+d>=0: add(f'{i}:skip{d:+d}',[(p+m.start(1),p+m.end(1),str(int(m.group(1))+d))])
json.dump(M,open(sys.argv[2],'w'));print(sys.argv[2],len(M))
