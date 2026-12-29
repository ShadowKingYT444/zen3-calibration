"""Time the ten listed kernels against the public top ten per board, then run the uneven-scale accuracy probe."""
import argparse,collections,csv,hashlib,json,os,pathlib,random,shutil,subprocess as sp,sys,time
from concurrent.futures import ThreadPoolExecutor
P=pathlib.Path(__file__).resolve().parent;T0=time.time()
a=argparse.ArgumentParser();a.add_argument('--cpu',type=int,default=0);a.add_argument('--launches',type=int,default=5)
a.add_argument('--out',default='out');a.add_argument('--mine',action='store_true');a.add_argument('--budget',type=float,default=330);a.add_argument('--csv',default='field.csv');a.add_argument('--boards',default='');a.add_argument('--noprobe',action='store_true');a=a.parse_args()
O=pathlib.Path(a.out).resolve();B=O/'build';B.mkdir(parents=True,exist_ok=True)
F=['cc','-O3','-march=native','-ffast-math','-fno-math-errno','-funroll-loops','-fPIC','-shared']
sp.run(['cc','-O2','-march=native',P/'multi.c','-o',B/'multi','-ldl','-lm'],check=True)
sp.run(['cc','-O3','-march=native','-fno-fast-math','-ffp-contract=off',P/'probe.c','-o',B/'probe','-ldl','-lm'],check=True)
rows=[r for r in csv.DictReader(open(P/a.csv)) if (not a.mine or r['mine']=='1') and (not a.boards or r['board'] in a.boards.split(','))];boards=collections.OrderedDict()
def build(r):
    c=P/f"field/{r['board']}/{r['id']}.c";assert hashlib.sha256(c.read_bytes()).hexdigest()==r['sha256']
    sp.run([*F,c,'-o',B/f"{r['id']}.so"],check=True,stderr=sp.DEVNULL)
with ThreadPoolExecutor(2) as x: list(x.map(build,rows))
for r in rows: boards.setdefault(int(r['board']),[]).append(r['id'])
for b,i in boards.items(): shutil.copyfile(B/f'{i[0]}.so',B/f'{i[0]}_twin.so');i.append(i[0]+'_twin')
cpu=next(l.split(':')[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name'))
json.dump(dict(cpu=cpu,cc=sp.check_output(['cc','--version'],text=True).splitlines()[0],flags=F,thp=open('/sys/kernel/mm/transparent_hugepage/enabled').read().strip(),args=vars(a)),open(O/'meta.json','w'),indent=1)
print('built',round(time.time()-T0),'s',flush=True)
raw=open(O/'raw.csv','w');w=csv.writer(raw);w.writerow('board id launch m n k round calls cpu_ns wall_ns ghz'.split())
acf=open(O/'acc.csv','w');acc=csv.writer(acf);acc.writerow('board id launch m n k maxerr'.split())
for L in range(a.launches):                       # whole passes, so a stop still leaves balanced data
    for b,ids in boards.items():
        if time.time()-T0>a.budget: print('budget reached in pass',L,'board',b);break
        x=ids[:];random.Random(1000*L+b+int(os.environ.get("SLOT","0"))*7).shuffle(x);rounds={2048:3,1024:8}.get(b,15)
        env=dict(os.environ);env.pop('ACC',None)
        if L==0: env['ACC']='1'
        t=sp.run(['taskset','-c',str(a.cpu),B/'multi',str(b),str(rounds),str(7919*(L+11)+b+int(os.environ.get("SLOT","0"))*100003),'4',*[B/f'{i}.so' for i in x]],text=True,capture_output=True,env=env)
        if t.returncode: print('FAILED',b,L,t.returncode,t.stderr[-300:],flush=True);continue
        for e in t.stderr.splitlines():
            if e.startswith('ACC,'): e=e.split(',');acc.writerow([b,x[int(e[1])],L,*e[2:]])
        for r in csv.reader(t.stdout.splitlines()[1:]): w.writerow([b,x[int(r[0])],L,*r[1:]])
    raw.flush();acf.flush();print('pass',L,round(time.time()-T0),'s',flush=True)
def probe(r):
    if time.time()-T0>a.budget+60: return [r['board'],r['id'],'skipped','','']
    try: t=sp.run([B/'probe',B/f"{r['id']}.so",r['board'],str(0x61229)],text=True,capture_output=True,timeout=40)
    except sp.TimeoutExpired: return [r['board'],r['id'],'timeout','','']
    q=list(csv.reader(t.stdout.splitlines()));f=[z for z in q if int(z[11]) or int(z[-1])]
    return [r['board'],r['id'],t.returncode,len(q),len(f),' '.join(sorted({z[4] for z in f}))]
if not a.noprobe:
  with ThreadPoolExecutor(2) as x,open(O/'scale.csv','w') as f:
    v=csv.writer(f);v.writerow('board id status calls failed cases'.split());v.writerows(x.map(probe,sorted(rows,key=lambda r:int(r['board']))))
print('finished',round(time.time()-T0),'s')
