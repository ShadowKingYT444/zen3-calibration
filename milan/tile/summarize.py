"""Summarize raw paired tile CSV files. No timings are taken by this helper."""
from collections import defaultdict
from statistics import median
import csv,sys
def read(path):
 with open(path,newline='') as f:
  rows=list(csv.DictReader(f))
 bypair=defaultdict(list)
 for r in rows:bypair[r['seed'],r['round'],r['pair']].append(r)
 assert bypair
 data=defaultdict(list)
 for pair,both in bypair.items():
  assert len(both)==2 and {r['role'] for r in both}=={'candidate','control'}
  x,y=sorted(both,key=lambda x:x['role'])
  assert x['variant']==y['variant']==x['kernel'] and y['kernel']=='t400'
  for col in ('wall','cpu'):
   relative=100*(float(y[col+'_ns_eq128'])/float(x[col+'_ns_eq128'])-1)
   assert abs(relative-float(x[col+'_gain_pct']))<.002
  x['migration']=any(r['core_before']!=r['core_after'] for r in both)
  x['gap']=max(abs(float(r['cpu_ns'])/float(r['wall_ns'])-1) for r in both)
  data[x['variant']].append(x)
 return data
def report(name,rows):
 def mid(key,part=rows):return median(float(r[key]) for r in part) if part else float('nan')
 orders=[mid('cpu_gain_pct',[r for r in rows if int(r['position'])==p]) for p in (0,1)]
 print(name,len(rows),*[f'{x:.3f}' for x in (mid('cpu_gain_pct'),mid('wall_gain_pct'),*orders,mid('cpu_ns_eq128'),mid('cycles_eq128_est'),mid('cycles_per_tile_est'),mid('ghz_est'))],
       sum(r['migration'] for r in rows),sum(r['gap']>.02 for r in rows),f"{max(float(r['verified_peak']) for r in rows):.8g}")
if __name__=='__main__':
 if not sys.argv[1:]:sys.exit('usage: python3 summarize.py tiles.csv [tiles2.csv ...]')
 for path in sys.argv[1:]:
  print(path)
  print('candidate pairs cpu% wall% CPU-first% CPU-second% CPU-ns/128³ cycles/128³ cycles/tile GHz migrated gaps>2% peak')
  for name,rows in sorted(read(path).items()):report(name,rows)
