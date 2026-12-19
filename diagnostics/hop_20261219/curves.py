"""Aligned logging windows. Intervals refer to this trace only, not seeds."""
from pathlib import Path
import os,csv
import numpy as np
from scipy.stats import spearmanr
D=Path(os.getenv('D',Path(__file__).parent))
def data(filename):
    return np.genfromtxt(D/filename,delimiter=',',names=True,dtype=None,encoding='utf8')
def intervals(x,block=1,seed=20261219):
    x=np.asarray(x)
    assert len(x)%block==0
    rng=np.random.default_rng(seed)
    chunks=x.reshape(-1,block).mean(1)
    return np.percentile(chunks[rng.integers(len(chunks),size=(20000,len(chunks)))].mean(1),[2.5,97.5])
def part(z,a,b):
    return z[(z['step']>a)&(z['step']<=b)]
def series():
    z=data('training.csv')
    return {k:z[z['run']==k] for k in dict.fromkeys(z['run'])}

if __name__=='__main__':
    Z=series()
    for a,b in [(1000,2000),(2000,4000),(4000,6000),(6000,8000),(8000,8864),(4768,8864),(6816,8864),(7840,8864),(14848,16896)]:
        print(a,b,[(k,round(part(r,a,b)['distance'].mean(),2)) for k,r in Z.items() if len(part(r,a,b))])
    x=Z['Full']
    for n in [32,64,128]:
        f=x[-n:]
        print('Window',n,'Full',int(f['step'][0]),int(f['step'][-1]))
        for k in ['Origin','Repro','Off']:
            ref=Z[k][:len(x)][-n:]
            assert np.max(abs(f['step']-ref['step']))<=2
            diff=f['distance']-ref['distance']
            print(k,'mean, %, median, nwin, r, CIs b4,8,16',round(diff.mean(),2),
                  round(100*diff.mean()/ref['distance'].mean(),2),round(np.median(diff),2),sum(diff<0),
                  round(np.corrcoef(f['distance'],ref['distance'])[0,1],2),
                  *[intervals(diff,b).round(2) for b in (4,8,16)])
        comp=np.stack([Z[k][:len(x)][-n:]['distance'] for k in ('Origin','Repro','Off')]).mean(0)
        print('Full vs mean of 3', (f['distance']-comp).mean(),intervals(f['distance']-comp,8))
    for a in [1000,2000,4000,6816]:
        f=x[x['step']>a]
        print('from',a,'through 8848',len(f))
        for h in ['h7','h8']:
            print(h,'Spearman w/ distance',spearmanr(f[h],f['distance']).statistic if hasattr(spearmanr(f[h],f['distance']),'statistic') else spearmanr(f[h],f['distance'])[0],
                  'diff r',np.corrcoef(np.diff(f[h]),np.diff(f['distance']))[0,1])
    print('slope on final windows, distance/1000')
    for n in (32,64,128,192):
        print(n,[round(np.polyfit(r['step'][:len(x)][-n:],r['distance'][:len(x)][-n:],1)[0]*1000,2) for r in list(Z.values())[:4]])
    print('late change on common training phases by groups of 64 logs')
    for k in list(Z)[1:]:
        a=Z[k][:len(x)][-64:]['distance']
        b=part(Z[k],14848,16896)['distance']
        print(k,round(b.mean()-a.mean(),2),round((b.mean()/a.mean()-1)*100,2))
    print('avg last 64 windows')
    for k in list(Z)[:4]:
        r=Z[k][:len(x)][-64:]
        print(k,' '.join(f'{name}={r[name].mean():.6g}' for name in r.dtype.names[2:]))
    w=np.cumsum(1./np.arange(32,0,-1))[::-1]/32
    print('window weights',w[0],w[-1],w[:8].sum(),1/(w@w))
