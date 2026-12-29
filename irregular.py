"""Accuracy on irregular inputs (54 trials against FP64), board:file.c ... Runs on any AVX2 processor."""
import argparse,csv,json,pathlib,subprocess as sp
from concurrent.futures import ThreadPoolExecutor
a=argparse.ArgumentParser();a.add_argument('--jobs',nargs='+');a.add_argument('--out',default='out');a=a.parse_args()
P=pathlib.Path(__file__).resolve().parent;O=pathlib.Path(a.out).resolve();B=O/'build';B.mkdir(parents=True,exist_ok=True)
sp.run(['cc','-O3','-march=native','-fno-fast-math','-c','harness/ref64.c','-o',B/'ref64.o'],check=True,cwd=P/'lab')
sp.run(['cc','-O3','-march=native','-fno-fast-math','extension/irregular.c',B/'ref64.o','-ldl','-lm','-o',B/'irregular'],check=True,cwd=P/'lab',stderr=sp.DEVNULL)
def one(j):
    b,f=j.split(':');so=B/(b+'_'+pathlib.Path(f).stem+'.so')
    if sp.run(['cc','-O3','-march=native','-ffast-math','-fno-math-errno','-funroll-loops','-fPIC','-shared',P/f,'-o',so],stderr=sp.DEVNULL).returncode: return dict(board=b,file=f,error='build')
    try: r=sp.run([B/'irregular',b,'54',so],capture_output=True,text=True,timeout=400)
    except sp.TimeoutExpired: return dict(board=b,file=f,error='timeout')
    q=[l.split(',') for l in r.stdout.splitlines()[1:]];d=dict(board=b,file=f,exit=r.returncode,trials=len(q),failed=sum(int(x[5])>0 for x in q),worst=max((float(x[4]) for x in q),default=None));return d
with ThreadPoolExecutor(2) as x:
    out=[]
    for d in x.map(one,a.jobs): out.append(d);print(json.dumps(d),flush=True)
json.dump(out,open(O/'irregular.json','w'),indent=1)
