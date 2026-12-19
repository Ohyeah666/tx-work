"""First divergence on each map. Take the local-mask action once, then follow Full."""
import csv, time
import numpy as np
import torch
from rollout import D,T,load,graph_observation,Env,PolicyNet
from probe import model_from
@torch.inference_mode()
def forced(data,i):
    cache=torch.load(T/f'{data}_{i}.pt',map_location='cpu',weights_only=False)
    for j,(obs,a,cov,dist) in enumerate(cache):
        if not obs[-1].any():continue
        other=int(pi(*obs,attention_heads=(False,False)).argmax())
        if other!=a:break
    else:return
    e=Env(i,k_size=20,plot=False,test=True,test_set_name=data)
    pos=e.start_position
    d=ret=0.
    d95=0. if e.evaluate_exploration_rate()>=.95 else None
    for t in range(128):
        if t<=j:
            o,orig,_,start=cache[t]
            assert abs(d-start)<1e-7
            act=other if t==j else orig
            if t==j:
                now=graph_observation(e,pos,20,'cpu')
                assert all(x is y or torch.equal(x,y) for x,y in zip(o,now))
                assert int(pi(*now).argmax())==a
        else:
            o=graph_observation(e,pos,20,'cpu')
            act=int(pi(*o).argmax())
        r,done,pos,d=e.step(pos,e.node_coords[int(o[1][0,0,act])],d)
        ret+=r
        if d95 is None and e.explored_rate>=.95:d95=d
        if done:break
    return dict(dataset=data,index=i,step=j,action=a,alternative=other,distance=d,d95=d95,
                steps=t+1,done=int(done),coverage=e.explored_rate,ret=ret)
if __name__=='__main__':
    pi=model_from(load('current'))
    with (D/'states.csv').open() as src:
        keys={(r['dataset'],int(r['index'])) for r in csv.DictReader(src) if r['change_disable_both']=='1'}
    result_file=D/'first_choice.csv'
    rows=[]
    if result_file.exists():
        with result_file.open() as prev:rows=list(csv.DictReader(prev))
    covered={(r['dataset'],int(r['index'])) for r in rows}
    assert covered<=keys and len(covered)==len(rows)
    with result_file.open('a') as out:
        w=None
        for data,i in sorted(keys-covered,key=lambda t:(t[1],t[0])):
            result=forced(data,i)
            assert result is not None
            if w is None:
                w=csv.DictWriter(out,fieldnames=result)
                if not rows:w.writeheader()
            w.writerow(result)
            out.flush()
            print(data,i,result['done'],flush=True)
