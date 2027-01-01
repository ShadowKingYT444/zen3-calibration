"""Extra offline numerical checks and paired timings. Run at bundle root."""
from pathlib import Path
import csv,sys,time,os,subprocess as sp,json,hashlib,argparse,math,statistics as st
root=Path(__file__).resolve().parents[1]/"AutoPrize_Round3_Lab"
sys.path.insert(0,str(root/"tools"))
from verify import build,parse
if not __debug__:raise SystemExit("Enable assertions")
n=int(sys.argv[1])
src=Path(sys.argv[2]).resolve()
os.chdir(root)
original=src.read_bytes()
assert len(original)<=65536
h=hashlib.sha256(original).hexdigest()
d=Path('build')/f'gate-{n}-{h[:10]}'
d.mkdir(exist_ok=True)
frozen=d/'candidate.c'
frozen.write_bytes(original)
def cmd(v,path):
 with path.open('w') as f:
  status=sp.run(list(map(str,v)),stdout=f)
 if status.returncode:raise RuntimeError(str(v)+' -> '+str(status.returncode)+' see '+str(path))
def check(n):
 meta=json.loads(Path("manifest.json").read_text())[str(n)]
 so=d/'avx2.so'; other=d/'native.so'
 build(frozen,so,'x86-64-v3');build(frozen,other,'native')
 limit=meta['limit'];peaks={}
 def table(name,args,f,e,header=1,expect=None):
  file=d/(name+'.csv');cmd(['build/'+name]+args,file)
  rows=list(csv.reader(file.open()))[header:]
  assert rows and (expect is None or len(rows)==expect)
  errs=[float(row[e]) for row in rows]
  assert all(math.isfinite(v) and v<=limit for v in errs),(name,max(errs))
  if f is not None:assert all(int(row[f])==0 for row in rows),(name,'bad cells')
  peaks[name]=max(errs)
 for k,lib in enumerate([so,other]):
  seed=58176227+n+7*k
  cmd(['build/guard',lib,n,seed],d/f'guard{k}.txt')
  path=d/f'standard{k}.csv'
  cmd(['build/bench',lib,n,'test',1,1,seed],path)
  peaks['standard'+str(k)]=max(row[6] for row in parse(path.read_text()))
 table('paired-check',[n,4 if n>=1024 else 18,202611317+13*n+14,other,so],None,7)
 table('sparse',[n,{256:32,512:6,1024:4,2048:2}.get(n,80),so],6,5,1,8 if n else 96)
 if n:table('bands',[n,12 if n==2048 else 48,so],4,3)
 if n<=512:table('ladder',[n,202611317+13*n+92,so],7,6)
 if n>=128:
  table('irregular',[n,54,so],5,4,1,54)
  table('stripes',[n,12,so],5,4,1,12)
 if n in [32,64,128]:table('cancelrank',[n,11520,so],4,5,0)
 if n==64:table('grain64',[so,other],1,2,0,2)
 if n==16:table('sparse16',[so,other],2,3,0,16)
 if n==128:table('oscillate',[so,n,48,129218],3,4,0)
 if n:table('opposed',[so,n,1 if n>=512 else 4,813291],3,4,0,16)
 if n<=256:
  shapes=[()] if n else [(m,m,m) for m in (7,13,15,23,31,45,50,63,100)]+[(48,48,100),(16,128,128),(128,16,128)]
  for name in ('signs','patchy','varied'):
   for j,shape in enumerate(shapes):
    table(name,[so,n,*shape],6,7,0)
    if not n:
     (d/(name+'.csv')).rename(d/(name+str(j)+'.csv'))
     peaks[name+str(j)]=peaks.pop(name)
 assert max(peaks.values())<=limit
 report=dict(file=src.name,sha256=h,targets=['x86-64-v3','native'],size=n,passed=True,peak=max(peaks.values()),checks=peaks)
 (d/'summary.json').write_text(json.dumps(report,indent=2))
 print(n,'PASS',report['peak'],flush=True)
if (d/'summary.json').exists():(d/'summary.json').unlink()
check(n)
print(d)
