"""Report map-level sensitivity to failed trajectories and long loops."""
from summarize import *
m=read('maps.csv')
z=read('states.csv')
assert len(m)==1000 and m[m['mode']=='full']['steps'].sum()==len(z)
bad=set(bymap(m[m['done']==0]))
print('timeouts',bad)
for name in ['complex','test','all']:
    x=group(z,name)
    y=group(m,name)
    full=y[y['mode']=='full']
    good=np.array([key(r) not in bad for r in x])
    print(name,'clean')
    if name=='all' or name=='test':probe(x[good])
    if name=='all':
        signal=read('signal.csv')
        structure(signal[np.array([key(r) not in bad for r in signal])])
        sense=read('sensitivity.csv')
        sensitivity(sense[np.array([key(r) not in bad for r in sense])])
    print('metric n mean lo hi median meanabs min max W T L')
    for mode in ['full','disable_h7','disable_h8','disable_both','repro']:
        comp=y[y['mode']==mode]
        both=(full['done']==1)&(comp['done']==1)
        for metric in ['distance','d95']:
            d=full[metric]-comp[metric]
            print(mode,metric,'all finite means (two separate denominators)',np.nanmean(full[metric]),np.nanmean(comp[metric]),
                  'paired complete means',np.mean(full[metric][both]),np.mean(comp[metric][both]))
            if mode!='full':
                print('paired complete',*delta(d[both]))
                print('all finite pairs',*delta(d))
        if mode!='full':
            dd=full['distance']-comp['distance']
            d95=full['d95']-comp['d95']
            print('paired complete, tail',np.mean((dd-d95)[both]))
            print('paired complete, step diff, revisit diff, zero utility step diff',
                  *[np.mean(full[col][both]-comp[col][both]) for col in ['steps','revisit','zero_utility']])
    for h in ['h7_active','h8_active','change_disable_both']:
        rates=[];dist=[];dif=[]
        for row,ref in zip(full,y[y['mode']=='disable_both']):
            if key(row) in bad:continue
            b=x[(x['dataset']==row['dataset'])&(x['index']==row['index'])]
            rates.append(b[h].sum()/(len(b) if h.startswith('change') else b['valid'].sum()))
            dist.append(row['distance'])
            dif.append(row['distance']-ref['distance'])
        print('complete: per-map',h,'mean rate',np.mean(rates),'Spearman w/ distance and Full-off',corr(rates,dist),corr(rates,dif))
for dataset,i in sorted(bad):
    b=z[(z['index']==i)&(z['dataset']==dataset)]
    print(dataset,i,'N',len(b),'changes',[b['change_'+k].sum() for k in ['disable_h7','disable_h8','disable_both']])
