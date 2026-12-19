"""Exploratory strata of one-step interventions. No within-map pooling."""
from summarize import *
f=read('first_choice.csv')
m=read('maps.csv')
s=read('states.csv')
full=bymap(m[m['mode']=='full'])
state={}
for x in s[s['change_disable_both']==1]:state.setdefault(key(x),x)
pairs=[]
for row in f:
    a=full[key(row)]
    b=state[key(row)]
    if not a['done'] or not row['done']:continue
    pairs.append((a['distance']-row['distance'],a['ret']-row['ret'],b))
x=np.array([r[0] for r in pairs])
y=np.array([r[1] for r in pairs])
z=np.array([r[2] for r in pairs])
print('n, mean, lo, hi, median, abs, min, max, W/T/L and mean return difference')
for k,ix in [('H7 only',(z['change_disable_h7']==1)&(z['change_disable_h8']==0)),
             ('H8 only',(z['change_disable_h7']==0)&(z['change_disable_h8']==1)),
             ('both singly',(z['change_disable_h7']==1)&(z['change_disable_h8']==1)),
             ('neither singly',(z['change_disable_h7']==0)&(z['change_disable_h8']==0)),
             ('no local',z['no_local']==1),('local',z['no_local']==0),
             ('Q agrees',z['q1_pref_full']*z['q2_pref_full']>0),('Q disagrees',z['q1_pref_full']*z['q2_pref_full']<0),
             ('min Q prefers Full',z['q_pref_full']>0),('min Q prefers other',z['q_pref_full']<0)]:
    if ix.sum():print(k,*delta(x[ix]),'ret',y[ix].mean().round(3))
print('corr dD vs dR',corr(x,y),'matched sign distance and return',sum(x*y<0),sum((abs(x)>1e-6)&(abs(y)>1e-6)))
