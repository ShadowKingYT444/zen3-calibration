"""Build every kernel with the judge's flags and time each board. Writes out/raw.csv and out/meta.json."""
import argparse,csv,json,os,pathlib,random,shutil,subprocess as sp,sys
P=pathlib.Path(__file__).resolve().parent
a=argparse.ArgumentParser();a.add_argument('--cpu',type=int,default=0);a.add_argument('--launches',type=int,default=4)
a.add_argument('--rounds',type=int,default=15);a.add_argument('--ms',type=float,default=4);a.add_argument('--out',default='out')
a.add_argument('--boards',type=int,nargs='*');a=a.parse_args()
O=pathlib.Path(a.out).resolve();B=O/'build';B.mkdir(parents=True,exist_ok=True)
F=['cc','-O3','-march=native','-ffast-math','-fno-math-errno','-funroll-loops','-fPIC','-shared']
sp.run(['cc','-O2','-march=native',P/'multi.c','-o',B/'multi','-ldl','-lm'],check=True)
boards={}
for r in csv.DictReader(open(P/'judge.csv')): boards.setdefault(int(r['board']),[]).append(r['id'])
cpu=next(l.split(':')[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name'))
json.dump(dict(cpu=cpu,cc=sp.check_output(['cc','--version'],text=True).splitlines()[0],flags=F,args=vars(a)),open(O/'meta.json','w'),indent=1)
acc=csv.writer(open(O/'acc.csv','w'));acc.writerow('board id launch m n k maxerr'.split())
w=csv.writer(open(O/'raw.csv','w'));w.writerow('board id launch m n k round calls cpu_ns wall_ns ghz'.split())
for b,ids in boards.items():
    if a.boards and b not in a.boards: continue
    libs=[]
    for i in ids:
        so=B/f'{i}.so';sp.run([*F,P/f'kernels/{b}/{i}.c','-o',so],check=True,stderr=sp.DEVNULL);libs.append((i,so))
    twin=B/f'{ids[0]}_twin.so';shutil.copyfile(B/f'{ids[0]}.so',twin);libs.append((ids[0]+'_twin',twin)) # null control
    for L in range(a.launches):
        x=libs[:];random.Random(1000*L+b).shuffle(x)
        t=sp.run(['taskset','-c',str(a.cpu),B/'multi',str(b),str(a.rounds),str(7919*(L+1)+b),str(a.ms),*[s for _,s in x]],text=True,capture_output=True)
        if t.returncode: print('FAILED',b,L,t.returncode,t.stderr[-300:],file=sys.stderr);continue
        for e in t.stderr.splitlines():
            if e.startswith('ACC,'): e=e.split(',');acc.writerow([b,x[int(e[1])][0],L,*e[2:]])
        for r in csv.reader(t.stdout.splitlines()[1:]): w.writerow([b,x[int(r[0])][0],L,*r[1:]])
    print('board',b,'done',len(libs),flush=True)
