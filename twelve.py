"""All twelve General shapes, several kernels against the first one, fresh processes, interleaved calls. No numpy.
Usage: twelve.py --seed N --jobs ref.c cand.c ..."""
import argparse,json,math,pathlib,random,statistics as st,subprocess as sp
S=[(7,7,7),(13,13,13),(15,15,15),(23,23,23),(31,31,31),(45,45,45),(50,50,50),(63,63,63),(100,100,100),(48,48,100),(16,128,128),(128,16,128)]
SRC=r'''
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
typedef void(*G)(const float*,const float*,float*,int,int,int);
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC_RAW,&t);return t.tv_sec*1e9+t.tv_nsec;}
static int cmp(const void*a,const void*b){double x=*(double*)a,y=*(double*)b;return (x>y)-(x<y);}
int main(int c,char**v){int M=atoi(v[1]),N=atoi(v[2]),K=atoi(v[3]);srand(atoi(v[4]));int n=c-5;G f[16];for(int i=0;i<n;i++)f[i]=(G)dlsym(dlopen(v[5+i],RTLD_NOW),"challenge_gemm");
 char*p=aligned_alloc(4096,1<<22);float*q[3];for(int i=0;i<3;i++)q[i]=(float*)(p+i*(1<<20)+(rand()%64)*64);
 double fl=2.*M*N*K;int reps=20000./(fl/112.)+1,T=31;double*t=malloc(n*T*8);
 for(int i=0;i<M*K;i++)q[0][i]=rand()*2./RAND_MAX-1;for(int i=0;i<N*K;i++)q[1][i]=rand()*2./RAND_MAX-1;
 for(int r=0;r<T;r++)for(int j=0;j<n;j++){int i=(j+r)%n;f[i](q[0],q[1],q[2],M,N,K);double s=now();for(int k=0;k<reps;k++)f[i](q[0],q[1],q[2],M,N,K);t[i*T+r]=(now()-s)/reps;}
 for(int i=0;i<n;i++){qsort(t+i*T,T,8,cmp);printf("%.3f ",fl/t[i*T+T/4]);}puts("");}'''
a=argparse.ArgumentParser();a.add_argument('--jobs',nargs='+');a.add_argument('--seed',type=int,default=1);a.add_argument('--out',default='out');a.add_argument('--launches',type=int,default=24);a=a.parse_args()
B=pathlib.Path(a.out)/'build';B.mkdir(parents=True,exist_ok=True);(B/'t.c').write_text(SRC);sp.run(['gcc','-O2',B/'t.c','-o',B/'t','-ldl'],check=True)
so=[]
for i,j in enumerate(a.jobs+[a.jobs[0]]):
    sp.run(['gcc','-O3','-march=native','-ffast-math','-fno-math-errno','-funroll-loops','-fPIC','-shared','-w',j,'-o',B/f'{i}.so','-lm'],check=True);so.append(str(B/f'{i}.so'))
rng=random.Random(a.seed);R={s:[] for s in S}
for l in range(a.launches):
    for s in S:
        o=list(range(len(so)));rng.shuffle(o)
        g=list(map(float,sp.run([str(B/'t'),*map(str,s),str(rng.randrange(1<<30)),*[so[i] for i in o]],capture_output=True,text=True,check=True).stdout.split()));R[s].append([g[o.index(i)] for i in range(len(so))])
names=[pathlib.Path(j).name for j in a.jobs[1:]]+['null'];res={}
for k,n in enumerate(names,1):
    r=[100*(st.median(x[k]/x[0] for x in R[s])-1) for s in S];tot=100*(math.exp(st.mean(math.log(1+x/100) for x in r))-1);res[n]=dict(total=tot,shapes=r);print(n,'total %+.2f |'%tot,' '.join('%+.1f'%x for x in r))
print('ref geomean %.1f GFLOP/s'%math.exp(st.mean(math.log(st.median(x[0] for x in R[s])) for s in S)))
(pathlib.Path(a.out)/'twelve.json').write_text(json.dumps(res))
