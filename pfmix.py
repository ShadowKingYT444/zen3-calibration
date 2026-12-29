"""pfmix.py ALL.json OUT.json name+name ... : combined edits, plus @SRC=OUTFILE to write one combination as a source file."""
import sys,json
M={m['name']:m['edits'] for m in json.load(open(sys.argv[1]))};R=[]
for c in sys.argv[3:]:
    if c.startswith('@'): 
        f,o,n=c[1:].split('=');s=open(f).read()
        for p,q,t in sorted((e for k in n.split('&') for e in M[k]),reverse=True): s=s[:p]+t+s[q:]
        open(o,'w').write(s);print(o,len(s.encode()));continue
    e=[tuple(x) for k in c.split('&') for x in M[k]]
    sp=sorted(e);assert all(a[1]<=b[0] for a,b in zip(sp,sp[1:])),('overlap',c)
    R.append(dict(name=c,edits=e))
json.dump(R,open(sys.argv[2],'w'));print(sys.argv[2],len(R))
