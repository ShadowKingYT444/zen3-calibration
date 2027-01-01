"""Run the unchanged project numerical gate, plus independent full-cell checks, on a selected set of frozen sources."""
from pathlib import Path
import argparse,os,shutil,subprocess as sp,time,json,sys,platform
from measure import ROOT,OUT,BUILD,STRICT,load,sha,run,directed_commands
G=ROOT/'milan'/'gate';H=G/'AutoPrize_Round3_Lab'
def main():
 p=argparse.ArgumentParser();p.add_argument('--plan',required=True);p.add_argument('--seed',type=int,required=True)
 args=p.parse_args();data=load(args.plan);BUILD.mkdir(parents=True,exist_ok=True);t=time.monotonic()
 checks={}
 meta=dict(commit=os.getenv('GITHUB_SHA','local'),seed=args.seed,plan=data,compiler=run(['/usr/bin/cc','--version']).stdout.splitlines()[0],machine=next(l.split(':')[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')),checks=checks,
         gate={str(k.relative_to(G)):sha(k) for k in sorted(G.rglob('*')) if k.is_file() and k.suffix not in ('.pyc','.so','.o')})
 def save():
    meta['elapsed']=round(time.monotonic()-t,2)
    (OUT/'meta.json').write_text(json.dumps(meta,indent=2)+'\n')
 save()
 env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
 tests={'replay':ROOT/'milan/check/replay.c','uniform':ROOT/'milan/check/uniform.c','probe':ROOT/'probe.c',
        'edges':G/'work/8/sprint29/edges.c','pair16':ROOT/'milan/check/pair16.c','r32':G/'work/32/final31/replay.c'}
 for test in ('route','sticky','paired64','lean16'):tests[test]=ROOT/f'milan/check/{test}.c'
 for name,src in tests.items():
    run([*STRICT,src,'-o',BUILD/name,'-ldl','-lm'])
 fail=[]
 for key,item in data['files'].items():
    if item['type']!='candidate':continue
    n=item['board'];src=ROOT/item['path'];dest=OUT/key;dest.mkdir(exist_ok=True)
    check=checks[key]={};print('Checking',key,item['sha256'],flush=True)
    def step(k,argv,timeout=900):
        logfile=dest/(k+'.log')
        with logfile.open('w') as f, (dest/(k+'.err')).open('w') as e:
            try:status=sp.run([str(x) for x in argv],cwd=G,env=env,stdout=f,stderr=e,timeout=timeout).returncode
            except sp.TimeoutExpired:status=124
        check[k]=status;save()
        if status:
            print(key,k,'FAILED',status,logfile.read_text()[-280:],(dest/(k+'.err')).read_text()[-360:],flush=True)
        return status
    gate=H/'build'/('gate-'+str(n)+'-'+item['sha256'][:10])
    result=step('gate',['bash','tools/check.sh',str(n),src])
    if gate.exists():
        for f in gate.iterdir():
            if f.suffix in ('.json','.csv','.txt'):shutil.copyfile(f,dest/f.name)
            if f.suffix=='.so':
                (dest/(f.stem+'.asm')).write_text(run(['objdump','-d','-M','intel',f]).stdout)
    if not result:
        summary=json.loads((dest/'summary.json').read_text())
        assert summary['passed'] and summary['sha256']==sha(src)==sha(gate/'candidate.c') and summary['size']==n
    for tag in ['native','avx2']:
        lib=gate/(tag+'.so')
        if not lib.exists():
            check[tag+'-missing']=1
            continue
        seed=(args.seed+n+(0 if tag=='native' else 495337))%(2**32-1) or 1
        step(tag+'-full',[BUILD/'replay',lib,n,seed,'full','both','both'])
        step(tag+'-wide',[BUILD/'replay',lib,n,seed,'wide','both','both'])
        step(tag+'-uniform',[BUILD/'uniform',lib,n,16 if n<=256 else 2,seed,'extended'])
        if n in (16,32,64):step(tag+'-sticky',[BUILD/'sticky',n,lib])
        if key in ('n16_f780ae05ff','n16_afd9082ee1','n16_6d5b4287be','n16_bee6d7e98d','n16_613fc5b444'):step(tag+'-route',[BUILD/'route',lib])
        if key in ('n64_fa76ce1871','n64_92fc252c9a'):step(tag+'-paired64',[BUILD/'paired64',lib])
        if key=='n16_8cf3bd8d7e':step(tag+'-lean16',[BUILD/'lean16',lib])
        for target,cmd in directed_commands(n,lib,item['variant']):step(tag+'-'+target,cmd)
        if n==8:step(tag+'-edges',[BUILD/'edges',lib])
        if key in ('n16_79dbcd8c88','n16_2c03204810'):step(tag+'-pair16',[BUILD/'pair16',lib])
        if key in ('n32_cf6047c2d0','n32_1b63d6e421','n32_08a05a724e'):step(tag+'-r32',[BUILD/'r32',lib])
    if any(check.values()):fail.append(key)
    print(key,check,flush=True);save()
 assert checks
 meta.update(complete=True,omitted=fail)
 save()
 if fail:raise SystemExit('Failed checks: '+','.join(fail))
if __name__=='__main__':main()
