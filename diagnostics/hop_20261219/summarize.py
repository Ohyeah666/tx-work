"""Summarize full probe cohort; inference units for path comparisons are maps."""
import csv, os,sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from curves import D,intervals,data
def read(file):
    # Explicit blanks -> NaN, even for otherwise integer-valued fields.
    with (D/file).open() as f:
        keys=next(csv.reader(f))
    dt=[(k,'U30' if k in ('dataset','mode','map','group','param','net') else float) for k in keys]
    return np.genfromtxt(D/file,delimiter=',',names=True,dtype=dt,encoding='utf-8')
def group(z,name):
    return z[z['dataset']==name] if name!='all' else z
def bymap(z):return {(r['dataset'],int(r['index'])):r for r in z}
def key(r):return r['dataset'],int(r['index'])
def delta(x):
    d=x[np.isfinite(x)]
    return [len(d),*np.round([d.mean(),*intervals(d),np.median(d),np.abs(d).mean(),d.min(),d.max()],3),sum(d<-1e-6),sum(abs(d)<=1e-6),sum(d>1e-6)]
def corr(x,y):return round(float(spearmanr(x,y)[0]),3)
def fmt(values):return ' '.join(f'{k}={v:.5g}' for k,v in values.items())
def averages(z,keys):return fmt({k:np.nanmean(z[k]) for k in keys.split()})
def probe(z):
    print('decisions',len(z),'valid',z['valid'].sum(),averages(z,'pmax entropy zero_neighbor no_local'),'baseline_error',np.nanmax(z['baseline_max_error']))
    for h in ('h7_','h8_'):
        a=z[h+'active']
        on=a>0
        print(h,'N',int(a.sum()),'states',on.sum(),fmt({'act':a.sum()/z['valid'].sum(),'state':on.mean(),'all|on':z[h+'all'][on].mean(),
            'same|on':z[h+'same'][on].mean(),'chosen':z[h+'chosen'].mean(),'set_size':z[h+'targets'].sum()/a.sum(),
            'mass':z[h+'mass_sum'].sum()/a.sum(),'uniform':z[h+'uniform_sum'].sum()/a.sum(),
            'high':z[h+'mass_high'].sum()/a.sum(),'change|on':z['change_disable_'+h[:2]][on].mean()}))
    active=(z['h7_active']+z['h8_active'])>0
    changed=z['change_disable_both']>0
    print('any_active',active.sum(),'both-off changes|active',changed[active].mean(),'changed maps',len(bymap(z[changed])))
    for tag in ['disable_h7','disable_h8','disable_both','shuffle','self','early','repro']:
        x=z['change_'+tag]
        tv=z['tv_'+tag]
        print(tag,int(x.sum()),fmt({'changed':x.mean(),'tv':tv.mean(),'tv_active':tv[active].mean(),'p90':np.percentile(tv,90)}))
    print('shuffle differs',int(z['permuted'].sum()),'changes when differs',z['change_shuffle'][z['permuted']==1].mean())
    for lab,ix in [('no_local',z['no_local']==1),('has_local',z['no_local']==0),('post95',z['coverage']>=.95),
                   ('pre95',z['coverage']<.95),('margin<.2',z['margin']<.2),('margin>=.2',z['margin']>=.2),
                   ('changed',changed),('unchanged',~changed)]:
        print(lab,ix.sum(),int(changed[ix].sum()),averages(z[ix],'change_disable_both tv_disable_both pmax margin'))
    q=z[z['q_subsample']==1]
    print('q systematic',len(q),averages(q,'q_change q_critics_disagree q_actor_disagree q_delta_span'),'median span',np.median(q['q_delta_span']))
    e=z[changed]
    print('changed q both prefer full, split, both prefer off',sum((e['q1_pref_full']>0)&(e['q2_pref_full']>0)),sum((e['q1_pref_full']*e['q2_pref_full'])<0),sum((e['q1_pref_full']<0)&(e['q2_pref_full']<0)))

def structure(x):
    s={n:x[n].sum() for n in x.dtype.names[3:]}
    print('gradient subset',len(x),'valid',s['valid'])
    for h in ['h7_','h8_']:
        a=s[h+'on']
        b=s[h+'grad_on']
        c=s[h+'grad_off']
        print(h,int(a),int(s[h+'pairs']),fmt({'active':a/s['valid'],'L1active':b,'L1inactive':c,'L1share':b/(b+c),
            'grad_on_per_row':b/a,'grad_off_per_row':c/(s['valid']-a),'L1targets':s[h+'grad_logit_target'],
            'direction':s[h+'closer']/s[h+'pairs'],'weighted_direction':s[h+'closer_w']/s[h+'mass']}))
    print('H7 six, fraction, cut count, fraction',int(s['h7_six']),s['h7_six']/s['h7_pairs'],int(s['h7_cut']),s['h7_cut']/s['h7_pairs'])
    print('H8 Jaccard',s['h8_jac_sum']/s['h8_pair_count'],s['h8_pair_count'])
def sensitivity(x):
    groups={}
    for g in ['h7_6','other6','h8','shared8']:
        y=x[x['group']==g]
        print(g,len(y),fmt({k:np.median(y[k]) for k in x.dtype.names[6:]}))
        groups[g]={(r['dataset'],r['index'],r['step'],r['rank']):r for r in y}
    a,b=groups['h7_6'],groups['other6']
    both=sorted(a.keys()&b.keys())
    for k in ['local_own','repro_own','full_own']:
        p,q=[np.array([g[t][k] for t in both]) for g in (a,b)]
        print('paired, H7 six vs other6',k,len(p),np.median(p),np.median(q),float((p<q).mean()))
def policy_maps(m,z,subset):
    full=m[m['mode']=='full']
    print('metric n mean lo hi median meanabs min max W T L')
    for mode in ['full','disable_h7','disable_h8','disable_both','repro']:
        r=m[m['mode']==mode]
        assert np.all(r['map']==full['map'])
        print(mode,len(r),'done',int(r['done'].sum()),'reached95',sum(np.isfinite(r['d95'])),averages(r,'distance d95 steps coverage revisit zero_utility ret'))
        if mode=='full':continue
        for col in ['distance','d95']:
            d=full[col]-r[col]
            print(col,*delta(d))
        print('tail, return diff',np.nanmean((full['distance']-full['d95'])-(r['distance']-r['d95'])),np.mean(full['ret']-r['ret']))
        if mode!='repro':
            changed=bymap(z[z['change_'+mode]==1])
            has=np.array([key(row) in changed for row in full])
            assert np.allclose(full[~has]['distance'],r[~has]['distance'])
            print('diverged',has.sum(),'conditional',*delta(full[has]['distance']-r[has]['distance']))
    diff=full['distance']-m[m['mode']=='disable_both']['distance']
    ch=z[z['change_disable_both']==1]
    for h in ['h7_active','h8_active','change_disable_both']:
        rates=[]
        for row in full:
            y=z[(z['dataset']==row['dataset'])&(z['index']==row['index'])]
            assert len(y)==row['steps']
            rates.append(y[h].sum()/(len(y) if h.startswith('change') else y['valid'].sum()))
        print('Spearman',h,'dist / delta',corr(rates,full['distance']),corr(rates,diff))
    for idx in (diff.argmin(),diff.argmax()):
        print(full[idx]['map'],'extreme',diff[idx])
def first_analysis(m,z,f):
    full=bymap(m[m['mode']=='full'])
    changed={}
    for r in z[z['change_disable_both']==1]:changed.setdefault(key(r),r)
    assert set(changed)==set(bymap(f)) and len(changed)==len(f)
    for r in f:
        x=changed[key(r)]
        assert all(x[k]==r[k] for k in ['step','action','alternative'])
    print('forced N',len(f),'done',f['done'].sum(),'D95',np.isfinite(f['d95']).sum())
    for k in ['distance','d95','ret']:
        d=np.array([full[key(r)][k]-r[k] for r in f])
        print('forced',k,*delta(d))
    for k in ['q_pref_full','q1_pref_full','q2_pref_full']:
        q=np.array([changed[key(r)][k] for r in f])
        ix=(abs(d)>1e-5)&(q!=0)
        print('critic',k,'prefer Full',sum(q>0),'n',ix.sum(),'match return',sum(d[ix]*q[ix]>0),'rho',corr(q,d))
    agree=np.array([changed[key(r)]['q1_pref_full']*changed[key(r)]['q2_pref_full']>0 for r in f])
    print('both critics same',agree.sum())
if __name__=='__main__':
    m=read('maps.csv')
    z=read('states.csv')
    s=read('signal.csv')
    f=read('first_choice.csv')
    if '--partial' not in sys.argv:
        assert len(m)==1000 and len(z)==m[m['mode']=='full']['steps'].sum()
        assert len(s)==sum(len(range(int(r['index'])%8,int(r['steps']),8)) for r in m[m['mode']=='full'])
        assert np.isfinite(z['baseline_max_error']).sum()==200
    for name in ['all','complex','test']:
        print('\n',name)
        a,b,c,g=[group(x,name) for x in (m,z,s,f)]
        probe(b)
        structure(c)
        if '--partial' not in sys.argv:
            if name!='all':policy_maps(a,b,name)
            first_analysis(a,b,g)
            ok=set(bymap(a[(a['mode']=='full')&(a['done']==1)])) & set(bymap(g[g['done']==1]))
            print('First-choice paired successes only')
            first_analysis(a,b[np.array([key(r) in ok for r in b])],g[np.array([key(r) in ok for r in g])])
    sensitivity(read('sensitivity.csv'))
