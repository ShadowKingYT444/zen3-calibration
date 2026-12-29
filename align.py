"""Same paired timing with A, B and C at different offsets from a page start: does one of them reproduce the judge's gaps?"""
import argparse,json,os,subprocess as sp,sys
a=argparse.ArgumentParser();a.add_argument('--jobs',nargs='+');a.add_argument('--seed',default='1');a.add_argument('--launches',default='4');a.add_argument('--cpu',default='0');a.add_argument('--modes',default='0,16,32');a.add_argument('--out',default='out');a=a.parse_args();out={}
for m in a.modes.split(','):
    print('== offset',m,flush=True)
    sp.run([sys.executable,'versus.py','--any','--cpu',a.cpu,'--launches',a.launches,'--seed',a.seed,'--out',f'{a.out}/{m}','--jobs',*a.jobs],check=True,env={**os.environ,'OFF':m});out[m]=json.load(open(f'{a.out}/{m}/versus.json'))
json.dump(out,open(f'{a.out}/thp.json','w'),indent=1)
