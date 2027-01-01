"""Reproducible single-core CI measurements. Source manifests are committed with the job."""
import argparse
import collections
import csv
import hashlib
import io
import json
import math
import os
import pathlib
import platform
import random
import re
import shutil
import statistics
import subprocess as sp
import time
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / 'out'
BUILD = OUT / 'build'
BOARDS = (0,8,16,32,64,128,256,512,1024,2048)
SHAPES = [(x,x,x) for x in (7,13,15,23,31,45,50,63,100)] + [(48,48,100),(16,128,128),(128,16,128)]
KERNEL = ['/usr/bin/cc','-O3','-march=native','-ffast-math','-fno-math-errno','-funroll-loops','-fPIC','-shared']
STRICT = ['/usr/bin/cc','-O3','-march=native','-fno-fast-math','-ffp-contract=off']
H = ROOT/'lab'/'harness'

def run(args, **kwargs):
    return sp.run([str(x) for x in args], check=True, capture_output=True, text=True, timeout=kwargs.pop('timeout',150), **kwargs)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load(plan):
    if not re.fullmatch('[a-zA-Z0-9_-]{1,60}',plan):
        raise ValueError('bad plan name')
    p=ROOT/'milan'/(plan+'.json')
    data=json.loads(p.read_text())
    assert 1<=data['launches']<=15
    for key,names in data['boards'].items():
        assert int(key) in BOARDS and 1<=len(names)<=9
        assert isinstance(names,list) and len(set(names))==len(names)
        for n in names:
            assert re.fullmatch('[a-zA-Z0-9_-]{1,40}',n) and n!='null'
            entry=data['files'][n]
            path=(ROOT/entry['path']).resolve()
            assert ROOT in path.parents and path.suffix=='.c' and 0<path.stat().st_size<=65536
            assert int(key)==entry['board'] and sha(path)==entry['sha256'],entry
    assert len(set(n for ns in data['boards'].values() for n in ns))==len(data['files'])
    return data

def to_summary(rows, names, board, rounds, metric):
    """Reject a missing launch, invalid rate, duplicate or incomplete shape."""
    groups=collections.defaultdict(dict)
    for r in rows:
        m,n,k,t,i=(int(r[x]) for x in ('M','N','K','round','id'))
        value=float(r[metric])
        assert math.isfinite(value) and value>0 and 0<=i<len(names) and 0<=t<rounds
        v=groups[(m,n,k),t]
        assert names[i] not in v
        v[names[i]]=value
    wanted=[(board,)*3] if board else SHAPES
    assert len(groups)==len(wanted)*rounds
    return {sh:[groups[sh,t] for t in range(rounds)] for sh in wanted}

def record(rows, board, order, base, rounds, tag, seed):
    scores={}
    for metric in ('cpu_gflops','gflops'):
        chunks=to_summary(rows,order,board,rounds,metric)
        for x in order:
            s=scores.setdefault(x,{})
            v=[statistics.median(r[x]/r[base] for r in chunk) for chunk in chunks.values()]
            s[metric]=round(100*math.expm1(statistics.mean(math.log(y) for y in v)),5)
            s[metric+'_abs']=round(statistics.geometric_mean(statistics.median(r[x] for r in chunk) for chunk in chunks.values()),5)
            if not board:
                s[metric+'_each']=[round(100*(z-1),5) for z in v]
    entry=dict(tag=tag,seed=seed,board=board,order=order,base=base,rounds=rounds,scores=scores)
    with (OUT/'launches.jsonl').open('a') as f: print(json.dumps(entry),file=f)
    print(tag,board,'cpu %', {k:v['cpu_gflops'] for k,v in scores.items()},flush=True)

def compiler():
    for c in ['compare','guard']:
        run([*STRICT,'-DDEFAULT_BLAS=""',H/(c+'.c'),H/'ref64.c','-lm','-ldl','-o',BUILD/c])
    for c in ['replay','uniform']:
        run([*STRICT,ROOT/'milan'/'check'/(c+'.c'),'-lm','-ldl','-o',BUILD/c])
    run([*STRICT,ROOT/'probe.c','-lm','-ldl','-o',BUILD/'probe'])
    run(['/usr/bin/cc','-O2','-march=native',ROOT/'multi.c','-ldl','-lm','-o',BUILD/'multi'])

def compile_entry(name, src, kind):
    lib=BUILD/(name+'.so')
    run([*KERNEL,src,'-o',lib,'-lm'])
    asm=run(['objdump','-d','--no-show-raw-insn','-M','intel',lib]).stdout
    counts=collections.Counter(re.findall(r'^\s*[a-f0-9]+:\s+(\w+)',asm,re.M))
    assert re.search(r'\bymm\d+',asm),name+' no YMM code'
    info={'binary':sha(lib),'vfm':sum(c for k,c in counts.items() if 'fmadd' in k or 'fmsub' in k),
          'vmulps':counts['vmulps'],'ymm_lines':sum('ymm' in l for l in asm.splitlines()),'counts':dict(counts)}
    (OUT/(name+'.asm.json')).write_text(json.dumps(info,sort_keys=True))
    if kind=='candidate':
        (OUT/(name+'.s')).write_text(asm)
    return lib

def probe_avx(lib):
    if not shutil.which('gdb'):
        if not shutil.which('lldb'):return 'no installed debugger'
        # This fixed diagnostic is only for the first, published 8x8 reference.
        args=['lldb','-b','-O','settings set target.disable-aslr false','-o','breakpoint set --name challenge_gemm','-o','run']
        for i in range(12):
            args+=['-o','thread step-inst','-o','disassemble --pc --count 1']
        try:q=run([*args,'--',BUILD/'guard',lib,8,23569],timeout=25)
        except (sp.SubprocessError,OSError) as ex:return type(ex).__name__
        (OUT/'avx2.log').write_text(q.stdout+q.stderr)
        return next(('LIVE_YMM '+l.strip() for l in q.stdout.splitlines() if '->' in l and 'ymm' in l and ('mulps' in l or 'fmadd' in l)),'unconfirmed')
    # Observe an executed YMM multiply in an independent untimed 8x8 invocation.
    py='''import gdb
for i in range(900):
    s=gdb.execute('x/i $pc',to_string=True)
    if 'ymm' in s and ('mulps' in s or 'fmadd' in s or 'fmsub' in s):
        print('LIVE_YMM '+s.strip())
        break
    gdb.execute('stepi',to_string=True)
'''
    gdb_file=BUILD/'check.gdb'
    gdb_file.write_text('set pagination off\nset confirm off\nset breakpoint pending on\nset debuginfod enabled off\nbreak challenge_gemm\nrun\npython\n'+py+'end\nquit\n')
    try:
        q=run(['gdb','--batch','-nx','-x',gdb_file,'--args',BUILD/'guard',lib,8,23569],timeout=20)
    except (sp.SubprocessError,OSError) as ex:
        return type(ex).__name__
    (OUT/'avx2.log').write_text(q.stdout+q.stderr)
    return next((l for l in q.stdout.splitlines() if 'LIVE_YMM' in l),'unconfirmed')

def paired(board, names, libs, rnd, launch, rounds):
    seed=rnd.randrange(1,2**32)
    order=names[:] if launch%2==0 else names[::-1]
    if launch>=2:
        rnd.shuffle(order)
    q=run([BUILD/'compare',board,rounds,seed,*[libs[n] for n in order]])
    tag=f'pair-{board}-{launch}'
    (OUT/(tag+'.csv')).write_text(q.stdout)
    record(list(csv.DictReader(io.StringIO(q.stdout))),board,order,names[0],rounds,tag,seed)

def blocked(board,names,libs,rnd,launch,rounds):
    order=names[:]
    rnd.shuffle(order)
    seed=rnd.randrange(1,2**32)
    tag=f'block-{board}-{launch}'
    q=run([BUILD/'multi',board,rounds,seed,4,*[libs[n] for n in order]])
    (OUT/(tag+'.csv')).write_text(q.stdout)
    rows=[]
    for x in csv.DictReader(io.StringIO(q.stdout)):
        f=2*int(x['m'])*int(x['n'])*int(x['k'])  # multi.c reports nanoseconds per call
        rows.append(dict(M=x['m'],N=x['n'],K=x['k'],id=x['lib'],round=x['round'],
                         cpu_gflops=f/float(x['cpu_ns']),gflops=f/float(x['wall_ns'])))
    record(rows,board,order,names[0],rounds,tag,seed)

def directed_commands(board,lib,variant):
    tests={16:[('residual16',)],32:[('residue',)],64:[('sub64',)],
           128:[('paired_gap',)],
           256:[('skew',4),('late',4),('delay',4),('mirror',4),('wash2',4),('mask2',4),('alternating',4),('hybrid',4),('dir256',4),('seed',4),('c22',4),('t4',4),('bridge',),('bias256',)],
           512:[('ladder512',),('twins512',1),('classic7',1),('nested4',1),('upper4',1),('outer7',int(variant not in ('natural','reference'))),('quarters',int(variant not in ('natural','reference'))),('nullpulse',int(variant not in ('natural','reference'))),('pulse512',int(variant not in ('natural','reference'))),('pulse_fold',int(variant not in ('natural','reference')))],
           1024:[('corner',2,0),('plainpulse',2,0),('diagonal',2,0),('other1024',2,0),('side1024',2,0),('null1024',2,0),('dense',2,0),('coverage',2,0)],
           2048:[('attenuated',2,0),('spread2048',2,0),('side5',2,0),('side7',2,0),('pulse5',2,0),('pulse',2,0),('pulse2',1,0),('pulse3',1,0),('pulse4',1,0)]}
    for test,*args in tests.get(board,[]):
        if test=='paired_gap':
            exe=BUILD/(test+'_'+lib.stem)
            run([*STRICT,ROOT/'milan/check/paired_gap.c',lib,'-lm','-o',exe])
            yield test,[exe]
            continue
        if test=='ladder512':
            exe=BUILD/test
            if not exe.exists():
                src=ROOT/'milan/gate/AutoPrize_Round3_Lab/harness'
                run([*STRICT,src/'ladder.c',src/'ref64.c','-lm','-ldl','-o',exe])
            yield test,[exe,board,202618065,lib]
            continue
        if test=='residue':
            yield test,[sys.executable,'-B',ROOT/'milan/check/residue.py','--require-pass',lib]
            continue
        exe=BUILD/test
        if not exe.exists():
            run([*STRICT,'-std=c11',ROOT/'milan'/'check'/(test+'.c'),'-lm','-ldl','-o',exe])
        yield test,[exe,lib,*args]

def directed(name,board,lib,variant):
    """Run all individual checks and record every failing return code."""
    fail=[]
    for test,cmd in directed_commands(board,lib,variant):
        result=sp.run(list(map(str,cmd)),timeout=150,text=True,capture_output=True)
        (OUT/(name+'.'+test+'.log')).write_text(result.stdout+result.stderr)
        if result.returncode: fail.append([test,result.returncode])
    return fail

def verify(name,board,lib,seed,do_probe,do_replay):
    q=run([BUILD/'guard',lib,board,seed],timeout=25)
    assert 'OK' in q.stdout
    result=dict(guard='pass')
    if do_probe:
        q=run([BUILD/'probe',lib,board,seed])
        (OUT/(name+'.probe.csv')).write_text(q.stdout)
        rows=list(csv.reader(io.StringIO(q.stdout)))
        assert len(rows)==(18 if board else 216)
        bad=[r for r in rows if int(r[-1]) or int(r[11]) or not math.isfinite(float(r[10])) or float(r[10])>1]
        result.update(probes=len(rows),failed=len(bad),cases=sorted(set(r[4] for r in bad)))
    if do_replay:
        for label,argv in [('uniform',[lib,board,4 if board<=256 else 1,seed]),('replay',[lib,board,seed,'quick','aligned','ftz'])]:
            proc=sp.run(list(map(str,[BUILD/label,*argv])),timeout=180,text=True,capture_output=True)
            (OUT/(name+'.'+label+'.csv')).write_text(proc.stdout)
            (OUT/(name+'.'+label+'.log')).write_text(proc.stderr)
            result[label]=proc.returncode
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--plan',required=True)
    p.add_argument('--seed',required=True,type=int)
    p.add_argument('--slot',type=int,default=1)
    p.add_argument('--validate',action='store_true')
    a=p.parse_args()
    data=load(a.plan)
    if a.validate:
        print('manifest valid',len(data['files']));return
    start=time.monotonic()
    BUILD.mkdir(parents=True,exist_ok=True)
    cpu=min(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{cpu})
    flags=next(line.split(':')[1].split() for line in open('/proc/cpuinfo') if line.startswith('flags'))
    model=next(line.split(':')[1].strip() for line in open('/proc/cpuinfo') if line.startswith('model name'))
    assert 'avx2' in flags and 'fma' in flags and 'avx512f' not in flags
    if os.environ.get('GITHUB_ACTIONS'): assert re.search(r'EPYC 7\d\d3',model)
    seed=a.seed+104729*a.slot
    rng=random.Random(seed)
    meta=dict(machine=model,cpu=cpu,seed=seed,slot=a.slot,compiler=run(['/usr/bin/cc','--version']).stdout.splitlines()[0],
        kernel=KERNEL,thp=pathlib.Path('/sys/kernel/mm/transparent_hugepage/enabled').read_text().strip(),
        host=platform.release(),commit=os.getenv('GITHUB_SHA','local'),plan=data,
        harness={p.name:sha(p) for p in (H/'compare.c',H/'bench.c',H/'guard.c',ROOT/'multi.c',ROOT/'probe.c')})
    def save():
        meta['elapsed']=round(time.monotonic()-start,3)
        (OUT/'meta.json').write_text(json.dumps(meta,indent=2))
    save()
    if data.get('tiles',False):
        tile=ROOT/{1:'milan/tile',2:'milan/tile2',3:'milan/tile3'}[int(data['tiles'])]
        for i in range(3):
            tid=seed+79811*i
            tag='smoke' if not i else 'tiles'+str(i)
            with (OUT/(tag+'.csv')).open('w') as f,(OUT/(tag+'.log')).open('w') as e:
                job=sp.run(['bash',str(tile/'run.sh'),str(tid),str(32 if i else 2),str(96 if i else 3)],stdout=f,stderr=e,timeout=90)
            if job.returncode:
                print(tag,job.returncode,(OUT/(tag+'.log')).read_text()[-450:],flush=True)
                meta['tile_error']=job.returncode
                break
        if 'tile_error' not in meta:
            result=run([sys.executable,tile/'summarize.py',OUT/'tiles1.csv',OUT/'tiles2.csv'])
            (OUT/'tiles.txt').write_text(result.stdout)
        save()
    compiler()
    libs={}
    checks=meta['checks']={}
    for k,v in data['files'].items():
        try:
            lib=compile_entry(k,ROOT/v['path'],v['type'])
        except (sp.SubprocessError, AssertionError) as ex:
            checks[k]=dict(guard='build failed',reason=str(ex)[:250])
            print(k,'FAILED',getattr(ex,'stderr','')[-1300:],flush=True)
            save()
            continue
        libs[k]=lib
        if v['board']==8 and 'avx' not in meta: meta['avx']=probe_avx(lib)
        try:
            checks[k]=verify(k,v['board'],lib,rng.randrange(1,2**32),data.get('probe',False) or v['type']=='candidate',v['type']=='candidate' or v['board']<=128)
            if v['board'] in (16,32,64,128) or v['board']>=256:
                checks[k]['target']=directed(k,v['board'],lib,v.get('variant','reference'))
        except sp.SubprocessError as ex:
            detail=dict(reason=type(ex).__name__,code=getattr(ex,'returncode',None),step=str(ex.cmd[0]),detail=(getattr(ex,'stderr',None) or '')[-950:])
            if k in checks:checks[k]['target']=['incomplete',detail]
            else:checks[k]=dict(guard='error',**detail)
            print('NUMERICAL TEST ERROR',detail,flush=True)
        print(k,checks[k],flush=True)
        save()
    groups=[]
    failed=[]
    for b,ids in data['boards'].items():
        n=int(b)
        for k in ids:
            if checks[k]['guard']!='pass' or 'incomplete' in checks[k].get('target',[]) or (any(checks[k].get(t,0) for t in ('failed','uniform','replay','target')) and data['files'][k]['type']=='candidate'):
                failed.append(k)
        names=[x for x in ids if x not in failed]
        if ids[0] not in names:continue
        twin=BUILD/(str(n)+'-twin.so')
        shutil.copyfile(libs[ids[0]],twin)
        assert sha(twin)==sha(libs[ids[0]])
        groups.append((n,names+['null'],{**libs,'null':twin}))
    print('build, audit, probes seconds',meta['elapsed'],'omitted',failed,flush=True)
    for i in range(data['launches']):
        rng.shuffle(groups)
        for n,names,objects in groups:
            rounds=data.get('rounds',{}).get(str(n),{2048:3,1024:8,512:16,256:32}.get(n,64))
            paired(n,names,objects,rng,i,rounds)
            if i<data.get('blocks',0):
                blocked(n,names,objects,rng,i,{2048:3,1024:7}.get(n,15))
        save()
    meta.update(complete=True,omitted=failed)
    save()
    if failed or 'tile_error' in meta:raise SystemExit('Numerical or guard failures: '+','.join(failed))

if __name__=='__main__':
    try:main()
    except sp.CalledProcessError as e:
        print('FAILED',e.returncode,e.cmd,(e.stderr or '')[-1300:],flush=True)
        raise
