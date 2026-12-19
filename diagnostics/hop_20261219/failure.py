"""Read the timed-out trajectory. Test one forced hop-decreasing move at the loop."""
import csv,copy,torch,numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.sparse import csr_matrix
from rollout import D,T,load,Env,graph_observation
from probe import model_from
from model import _action_mask

@torch.inference_mode()
def examine(data,i):
    cache=torch.load(T/f'{data}_{i}.pt',map_location='cpu',weights_only=False)
    tail=len(cache)-2
    while tail>0 and all(a is b or torch.equal(a,b) for a,b in zip(cache[tail-1][0],cache[tail+1][0])):
        tail-=1
    print(data,i,'two-cycle from decision (0-based)',tail,'first plateau',next(j for j,c in enumerate(cache) if c[2]==cache[-1][2]))
    if tail>=len(cache)-2:return
    alternative=None
    for j in (tail,tail+1):
        obs,a,c,d=cache[j]
        n,e,cur,_,pad,m,top=obs
        ids=e[0,0].numpy()
        valid=~_action_mask(e,cur,pad)[0,0].numpy()
        pos=n[0,:,2].numpy()>0
        hops=dijkstra(csr_matrix(~m[0].numpy()),indices=np.r_[int(cur),ids],directed=True,unweighted=True)[:,pos].min(1)
        better=valid&(hops[1:]<hops[0])
        print(j,'current, next',int(cur),ids[a],'coverage',c,'distance',d,'min hop',hops[0],'candidates',valid.sum(),
              'positive',pos.sum(),'H8 sets',np.unique((top[0].numpy()==2)[valid],axis=0).shape[0],
              'H8 target counts',np.unique((top[0].numpy()==2)[valid].sum(1)),'closer',ids[better])
        for tag,net,flags in [('Full',pi,(True,True)),('local',pi,(False,False)),('repro',repro,(False,False))]:
            p=net(*obs,attention_heads=flags)[0].exp().numpy()
            print(tag,'argmax',ids[p.argmax()],'p(loop)',p[a],'p(progress)',p[better].sum())
            if j==tail and tag=='Full' and better.any():
                alternative=int(np.where(better,p,-1.).argmax())
    if alternative is None:return
    e=Env(i,k_size=20,plot=False,test=True,test_set_name=data)
    d=0.
    pt=e.start_position
    for j in range(128):
        o=graph_observation(e,pt,20,'cpu')
        if j==tail:
            assert all(a is b or torch.equal(a,b) for a,b in zip(o,cache[j][0]))
            a=alternative
            print('forced next node',int(o[1][0,0,a]))
        else:a=int(pi(*o).argmax())
        _,done,pt,d=e.step(pt,e.node_coords[int(o[1][0,0,a])],d)
        if done:break
    print('after single intervention, coverage, distance, steps, done',e.explored_rate,d,j+1,done)
if __name__=='__main__':
    pi=model_from(load('current'))
    repro=model_from(load('repro'))
    examine('test',66)
    examine('test',79)
