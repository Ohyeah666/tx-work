"""Read-only CPU evaluation. Run from repository root with PYTHONPATH=. and T set."""
from pathlib import Path
import os, copy, csv, time, multiprocessing as mp
from collections import defaultdict
import numpy as np
import torch
from model import PolicyNet
from observation import graph_observation
from env import Env
from evaluation import ABLATIONS

T = Path(os.environ['T'])
D = Path(os.environ.get('D',Path(__file__).parent))
modes = {'full':(True,True), **ABLATIONS, 'repro':(False,False)}

def load(name):
    return torch.load(T/f'{name}.pth', map_location='cpu',weights_only=True)

def init():
    global nets
    torch.set_num_threads(1)
    nets = {}
    for name in ('current','repro'):
        ck = load(name)
        assert ck['episode']=={'current':8864,'repro':19008}[name]
        net = PolicyNet(4,128)
        net.load_state_dict(ck['policy_model'],strict=True)
        nets[name]=net.eval()

@torch.inference_mode()
def evaluate(job):
    data,idx = job
    env = Env(idx,k_size=20,plot=False,test=True,test_set_name=data)
    rows,cache = [],[]
    name=env.map_list[env.map_index]
    # Share identical prefixes until the first disagreement. After that each
    # branch has a deep copy of the full simulator, including all graph caches.
    pending=[(env,env.start_position,0.,0. if env.evaluate_exploration_rate()>=.95 else None,
              0,list(modes),0.,0,0)]
    while pending:
        e,pos,dist,d95,i,which,r_sum,rev,stale = pending.pop()
        while True:
            obs=graph_observation(e,pos,20,'cpu',attention_heads=(True,True))
            edge=obs[1][0,0]
            assert edge[0]==obs[2].item() and len(set(e.graph[str(obs[2].item())]))==len(e.graph[str(obs[2].item())])
            by_action=defaultdict(list)
            for key in which:
                net=nets['repro' if key=='repro' else 'current']
                logp=net(*obs,attention_heads=modes[key])[0]
                a=int(logp.argmax())
                assert logp[a]>-1e7
                by_action[a].append(key)
                if key=='full':
                    cache.append((obs,a,e.evaluate_exploration_rate(),dist))
            for n,(a,keys) in enumerate(by_action.items()):
                child=copy.deepcopy(e) if n<len(by_action)-1 else e
                node=edge[a].item()
                visit=rev+int(child.guidepost[node,0]!=0)
                zeros=stale+int(child.node_utility[node]==0)
                r,done,newpos,d=child.step(pos,child.node_coords[node],dist)
                threshold=d if d95 is None and child.explored_rate>=.95 else d95
                if done or i+1==128:
                    for key in keys:
                        rows.append(dict(dataset=data,index=idx,map=name,mode=key,distance=d,d95=threshold,
                            coverage=child.explored_rate,done=int(done),steps=i+1,revisit=visit,
                            zero_utility=zeros,ret=r_sum+r))
                else:
                    pending.append((child,newpos,d,threshold,i+1,keys,r_sum+r,visit,zeros))
            break
    assert len(rows)==len(modes)
    torch.save(cache,T/f'{data}_{idx}.pt')
    return rows

if __name__=='__main__':
    jobs=[(data,i) for i in range(100) for data in ('complex','test')]
    t=time.time()
    with mp.get_context('fork').Pool(int(os.getenv('WORKERS','4')),initializer=init) as pool, (D/'maps.csv').open('x') as f:
        for n,rows in enumerate(pool.imap(evaluate,jobs),1):
            if n==1:
                w=csv.DictWriter(f,fieldnames=rows[0].keys())
                w.writeheader()
            w.writerows(rows)
            f.flush()
            if n%10==0 or n<=2:print(n,round(time.time()-t,1),flush=True)
