"""Clean-build the exact entry, check guards, sanitizer, fresh scales and record SHA."""
import argparse,os,secrets,hashlib,json,subprocess as sp,time,pathlib,fcntl,math,sys,datetime,shutil
from pathlib import Path
from statistics import geometric_mean
SIZES=[8,16,32,64,128,256,512,1024,2048,0]
def run(cmd,**kw):
 return sp.check_output([str(x) for x in cmd],text=True,**kw)
def parse(stdout):
 rows=[[float(x) for x in line.split(',')] for line in stdout.splitlines()]
 assert len(rows) in [1,12]
 assert all(len(r)==10 and all(math.isfinite(v) for v in r) for r in rows)
 return rows
def build(src,so,arch='native',san=False):
 cmd=['/usr/bin/cc','-O3','-march='+arch,'-ffast-math','-fno-math-errno','-funroll-loops','-fPIC','-shared']
 if san:cmd+=['-O1','-g','-fsanitize=address,undefined','-fno-sanitize-recover=all','-fno-omit-frame-pointer']
 run(cmd+[src,'-o',so])
def verify(size,src,args):
 sha=hashlib.sha256(src.read_bytes()).hexdigest()
 tag=f'{size}-{sha[:12]}'
 base=Path('build')/('verify-'+tag)
 base.mkdir(parents=True,exist_ok=True)
 work=base/'exact.c';shutil.copyfile(src,work)
 print('checking',tag,'source bytes',src.stat().st_size,flush=True)
 detail={'limit':.002 if size>=1024 else .001 if size>=256 else .0001,'bytes':src.stat().st_size,'filename':f'entries/{size}.c','sha256':sha,'size':size,'tests':[]}
 for arch in args.arch:
  so=base/(arch+'.so')
  build(work,so,arch)
  seed=secrets.randbits(63) if not args.seed else args.seed
  run(['build/guard',so,size,seed])
  for i in range(args.seeds):
   s=seed+i*1731411
   rows=parse(run(['build/bench',so,size,'test',1,1,s]))
   info={'arch':arch,'seed':s,'maxerr':max(r[6] for r in rows),'guard':True}
   detail['tests'].append(info)
   print(tag,info,flush=True)
 if not args.skip_sanitizer:
  seed=secrets.randbits(63) if not args.seed else args.seed+2127
  so=base/'san.so';build(work,so,'native',True)
  rows=parse(run(['build/asan-bench',so,size,'test',1,1,seed],env=dict(os.environ,ASAN_OPTIONS='detect_leaks=0:abort_on_error=1',UBSAN_OPTIONS='halt_on_error=1')))
  detail['tests'].append({'arch':'asan+ubsan','seed':seed,'maxerr':max(r[6] for r in rows)})
 assert src.read_bytes()==work.read_bytes()
 detail.update(maxerr=max(x['maxerr'] for x in detail['tests']),tested='native' in args.arch and not args.skip_sanitizer,utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
 if args.bench:
  seed=secrets.randbits(63) if not args.seed else args.seed+130
  rows=parse(run(['flock','build/timing.lock','taskset','-c',args.cpu,'build/bench',base/'native.so',size,'quick',args.trials,args.ms,seed]))
  detail['bench']={'gflops':geometric_mean(r[3] for r in rows),'baseline':geometric_mean(r[4] for r in rows),'ratio':geometric_mean(r[5] for r in rows),'p10':geometric_mean(r[7] for r in rows),'p90':geometric_mean(r[8] for r in rows),'seed':seed,'trials':args.trials,'ms':args.ms,'rows':rows}
  print(tag,'GFLOPS',detail['bench']['gflops'],'ratio',detail['bench']['ratio'],flush=True)
 f=Path('results')/('test-'+tag+'.json');f.write_text(json.dumps(detail,indent=2))
 if args.promote:
  assert detail['tested']
  dst=Path('entries')/f'{size}.c'
  with open('build/manifest.lock','a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX)
   mp=Path('manifest.json');manifest=json.loads(mp.read_text()) if mp.exists() else {}
   manifest[str(size)]=detail
   if dst.resolve()!=src.resolve():shutil.copyfile(work,dst)
   temp=mp.with_suffix('.new');temp.write_text(json.dumps(manifest,indent=2)+'\n');temp.replace(mp)
 return detail
if __name__=='__main__':
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('sizes',nargs='*',type=int)
 ap.add_argument('--source',default='entries/{}.c',help='use {} for the board number')
 ap.add_argument('--promote',action='store_true',help='copy verified candidates to entries/ and update manifest')
 ap.add_argument('--arch',nargs='+',default=['native','znver3'])
 ap.add_argument('--skip-sanitizer',action='store_true')
 ap.add_argument('--seeds',type=int,default=1);ap.add_argument('--seed',type=int)
 ap.add_argument('--bench',action='store_true')
 ap.add_argument('--cpu',type=int,default=min(os.sched_getaffinity(0)))
 ap.add_argument('--trials',type=int,default=21);ap.add_argument('--ms',type=float,default=2.)
 args=ap.parse_args()
 assert args.seeds>0 and all(q in SIZES for q in args.sizes)
 run(['make','build/bench','build/guard','build/asan-bench'])
 for size in args.sizes or SIZES:verify(size,Path(args.source.format(size)),args)
