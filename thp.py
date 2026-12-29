"""Which transparent-huge-page setting reproduces the judge's gaps? Changes the setting on the throwaway runner only."""
import argparse,json,pathlib,subprocess as sp,sys
a=argparse.ArgumentParser();a.add_argument('--jobs',nargs='+');a.add_argument('--seed',default='1');a.add_argument('--launches',default='4');a.add_argument('--modes',default='madvise,never,always');a=a.parse_args()
K='/sys/kernel/mm/transparent_hugepage/';print({f:open(K+f).read().strip() for f in('enabled','defrag')},sp.run(['uname','-r'],capture_output=True,text=True).stdout.strip(),flush=True);out={}
for m in a.modes.split(','):
    sp.run(['sudo','sh','-c',f'echo {m} > {K}enabled'],check=True);print('==',m,open(K+'enabled').read().strip(),flush=True)
    sp.run([sys.executable,'versus.py','--any','--launches',a.launches,'--seed',a.seed,'--out',f'out/{m}','--jobs',*a.jobs],check=True)
    out[m]=json.load(open(f'out/{m}/versus.json'))
json.dump(out,open('out/thp.json','w'),indent=1)
