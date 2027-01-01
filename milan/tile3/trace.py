"""Terry-Ding, MIT. Adapted from tile2/trace.py. Interpret two iterations of the object code symbolically. No kernel execution."""
from pathlib import Path
from collections import Counter
import re,sys
D=Path(__file__).resolve().parent
listing=Path(sys.argv[1] if len(sys.argv)>1 else D.parent/'tile2inspect.asm').read_text()
def decode(name):
 lines=listing.split('<'+name+'>:')[1].split('\n\n')[0].splitlines()
 result=[]
 for l in lines:
  if '\t' not in l:continue
  a,b,c=l.split('\t')[:3];address=int(a.strip()[:-1],16)
  op,*xs=c.split(None,1)
  args=re.split(r',(?![^()]*\))',xs[0]) if xs else []
  result.append((address,op,args))
 return result
def check(tag):
 real=tag=='real'
 inter=tag not in ('raw42','short42','real')
 width=32 if real else 24
 rows=2 if real else 3
 paired=set(range(0,64,2)) if real else {'pack42': [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48, 51, 54, 57, 60, 63, 66, 69, 72, 75, 78, 81, 84, 87, 90, 93, 96, 99, 102, 105, 108, 111, 114, 117, 120, 123], 'space36': [0, 3, 7, 10, 14, 17, 21, 24, 28, 31, 35, 38, 42, 45, 49, 52, 56, 59, 63, 66, 70, 73, 77, 80, 84, 87, 91, 94, 98, 101, 105, 108, 112, 115, 119, 122], 'space38': [0, 3, 6, 10, 13, 16, 20, 23, 26, 30, 33, 36, 40, 43, 46, 50, 53, 56, 60, 63, 66, 70, 73, 76, 80, 83, 86, 90, 93, 96, 100, 103, 106, 110, 113, 116, 120, 123], 'space39': [0, 3, 6, 9, 13, 16, 19, 22, 26, 29, 32, 35, 39, 42, 45, 48, 52, 55, 58, 61, 65, 68, 71, 74, 78, 81, 84, 87, 91, 94, 97, 100, 104, 107, 110, 113, 117, 120, 123], 'space40': [0, 3, 6, 9, 12, 16, 19, 22, 25, 28, 32, 35, 38, 41, 44, 48, 51, 54, 57, 60, 64, 67, 70, 73, 76, 80, 83, 86, 89, 92, 96, 99, 102, 105, 108, 112, 115, 118, 121, 124], 'space41': [0, 3, 6, 9, 12, 15, 18, 21, 24, 28, 31, 34, 37, 40, 43, 46, 49, 52, 56, 59, 62, 65, 68, 71, 74, 77, 80, 84, 87, 90, 93, 96, 99, 102, 105, 108, 112, 115, 118, 121, 124], 'cross39': [0, 3, 6, 9, 13, 16, 19, 22, 26, 29, 32, 35, 39, 42, 45, 48, 52, 55, 58, 61, 65, 68, 71, 74, 78, 81, 84, 87, 91, 94, 97, 100, 104, 107, 110, 113, 117, 120, 123], 'center40': [0, 3, 7, 10, 13, 16, 19, 23, 26, 29, 32, 35, 39, 42, 45, 48, 51, 55, 58, 61, 64, 67, 71, 74, 77, 80, 83, 87, 90, 93, 96, 99, 103, 106, 109, 112, 115, 118, 121, 124], 'stripe38': [0, 3, 6, 10, 13, 16, 20, 23, 26, 30, 33, 36, 40, 43, 46, 50, 53, 56, 60, 63, 66, 70, 73, 76, 80, 83, 86, 90, 93, 96, 100, 103, 106, 110, 113, 116, 120, 123], 'stripe42': [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48, 51, 54, 57, 60, 63, 66, 69, 72, 75, 78, 81, 84, 87, 90, 93, 96, 99, 102, 105, 108, 111, 114, 117, 120, 123], 'cross42': [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48, 51, 54, 57, 60, 63, 66, 69, 72, 75, 78, 81, 84, 87, 90, 93, 96, 99, 102, 105, 108, 111, 114, 117, 120, 123]}[tag]
 paired=set(paired)
 both=paired|{k+1 for k in paired}
 def ai(r,k):
  if real:return (r&~1)*128+8*(r&1)+4*(k&56)+(16 if k<64 else 0)+(k&7)
  return (r//3)*384+3*k+r%3 if inter else r*128+k
 def bi(c,k):
  if real:return (k&62)*64+(c+64*(k&1) if k>=64 else 32+4*(c&16)+2*(c&8)+8*(k&1)+(c&7))
  return k*24+c
 ap={ai(r,k):(r,k) for r in range(3*rows) for k in range(128)}
 bp={bi(c,k):(c,k) for c in range(0,width,8) for k in range(128)}
 assert len(ap)==3*rows*128 and len(bp)==width*16
 assert all(bi(c+lane,k)==bi(c,k)+lane for c,k in bp.values() for lane in range(8))
 def expected(r,j):
  a=lambda k:('A',r,k)
  b=lambda k:('B',j,k)
  return Counter([(a(k),b(k)) for k in range(128)]+[(a(k),a(k+1)) for k in paired]+[(b(k),b(k+1)) for k in paired])
 code=decode('tile_'+tag)
 if real:code=code[:4]+decode('p128_d150d_store')
 ip={a:i for i,(a,_,_) in enumerate(code)}
 A,B,C=0,1<<20,2<<20
 g={'%rdi':A,'%rsi':B,'%rdx':C};v={};seen=set();read_a=set();read_b=set()
 def val(x):
  if not x.startswith('$'):return g[x]
  i=int(x[1:],0)
  return i-(1<<64) if i>=1<<63 else i
 def addr(x):
  d,base=x[:-1].split('(');base,*idx=base.split(',')
  return int(d or '0',0)+g[base]+(g[idx[0]]*int(idx[1]) if idx else 0)
 def rhs(x):
  if '(' not in x:return v[x]
  n=addr(x);assert B<=n<C and n%32==0;n=(n-B)//4
  read_b.add(n)
  c,k=bp[n]
  return {('B',c,k):1}
 i=0;n=0
 while True:
  a,op,x=code[i];i+=1;n+=1
  assert n<8000
  if op=='ret':break
  if op in ('push','pop','nop','data16','nopl','nopw','cs','vzeroupper','xchg'):continue
  if op in ('je','jne','jmp'):
   if op=='jmp' or ((op=='je')==zero):i=ip[int(x[0].split()[0],16)]
   continue
  d=x[-1]
  if op=='mov':
   g[d]=val(x[0])
   if d in ('%r9d','%r15d'):
    assert g[d]==126//rows;g[d]=2
  elif op=='lea':g[d]=addr(x[0])
  elif op=='xor':assert d=='%eax';g['%rax']=0
  elif op in ('add','sub'):g[d]+=val(x[0])*(1 if op=='add' else -1)
  elif op=='dec':g[d]-=1;zero=g[d]==0
  elif op=='vxorps':v[d.replace('xmm','ymm')]=Counter()
  elif op=='vbroadcastss':
   z=addr(x[0]);assert 0<=z<B and not z%4
   read_a.add(z//4);r,k=ap[z//4]
   v[d]={('A',r,k):1}
   if not real and r%3 and k in both:v[d]['A',r-1,k]=-1
  elif op=='vmovaps':
   if '(' in d:
    y=addr(d);assert y>=C and y%32==0
    r,c=divmod((y-C)//4,32)
    assert (r,c) not in seen and v[x[0]]==expected(r,c),(r,c)
    seen.add((r,c))
   else:v[d]=rhs(x[0])
  elif op=='vaddps':
   w=Counter(rhs(x[0]));w.update(rhs(x[1]))
   v[d]={k:z for k,z in w.items() if z}
  elif op in ('vmulps','vfmadd231ps'):
   if op=='vmulps':v[d]=Counter()
   for t,u in rhs(x[0]).items():
    for p,q in rhs(x[1]).items():v[d][tuple(sorted((t,p)))]+=u*q
  else:raise ValueError((op,x))
 assert seen=={(r,c) for r in range(2*rows) for c in range(0,width,8)}
 assert read_b==bp.keys() and min(read_a)==0
 assert g['%rdx']==C+256*rows
 end=(126-2*rows)*128+max(read_a)
 assert end<126*128+126
 print(tag,n,'decoded instructions, through two tiles,',len(seen)*8,'output coefficients verified, max projected A offset',end,'within',126*128+126)
if __name__=='__main__':
 for tag in ['real', 'pack42', 'space36', 'space38', 'space39', 'space40', 'space41', 'cross39', 'center40', 'stripe38', 'stripe42', 'cross42']:check(tag)
