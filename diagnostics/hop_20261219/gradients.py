"""Isolate active-row gradients and structural semantics, with no optimizer updates."""
from collections import deque
import csv,time
import numpy as np
import torch
from model import _action_mask
from rollout import D,T,load
from probe import model_from

def bfs(adj,u,removed=-1):
    parent={u:None}
    q=deque([u])
    while q:
        a=q.popleft()
        for b in adj[a]:
            if b not in parent and b!=removed:
                parent[b]=a
                q.append(b)
    return parent

def graph_cut(adj,source,targets):
    # A dominator must lie on any one shortest path. Check that path's
    # intermediate vertices by deleting them with *no* hop cap.
    parent=bfs(adj,source)
    deleted={}
    cuts=0
    for t in targets:
        node=parent[t]
        while node!=source:
            if node not in deleted:deleted[node]=bfs(adj,source,node)
            if t not in deleted[node]:
                cuts+=1
                break
            node=parent[node]
    return cuts

def measure(obs):
    nodes,edge,cur,pad,ep,blocked,top=obs
    with torch.no_grad():
        q=torch.minimum(*[net(*obs)[0][0,:,0] for net in critics])
    logp=pi(*obs)[0]
    loss=(logp.exp()*(alpha*logp-q)).sum()
    weights=store[0]
    grad,=torch.autograd.grad(loss,weights)
    A=weights.detach()[:,0]
    # Chain rule for the softmax, yielding dL/d(pre-softmax score).
    g=A*(grad[:,0]-(grad[:,0]*A).sum(-1,keepdim=True))
    mask=~_action_mask(edge,cur,ep)[0,0]
    ids=edge[0,0,mask]
    labels=top[0,mask]
    graph=~blocked[0].numpy()
    adj=[np.flatnonzero(row).tolist() for row in graph]
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    hops=dijkstra(csr_matrix(graph),indices=[int(cur),*ids.tolist()],directed=True,unweighted=True)
    result={'valid':len(ids)}
    for head,code in [(7,1),(8,2)]:
        tag=f'h{head}_'
        tar=(labels==code).numpy()
        on=tar.any(1)
        W=A[head-1,ids].numpy()*tar
        G=g[head-1,ids].abs().sum(1).numpy()
        closer=hops[1:]<hops[:1]
        result.update({tag+'on':int(on.sum()),tag+'grad_on':G[on].sum(),tag+'grad_off':G[~on].sum(),
                       tag+'pairs':int(tar.sum()),tag+'closer':int((closer&tar).sum()),
                       tag+'closer_w':W[closer].sum(),tag+'mass':W.sum(),
                       tag+'grad_logit_target':float((g[head-1,ids].abs()*torch.from_numpy(tar)).sum())})
        if code==1:
            result['h7_six']=int((tar&(hops[1:]==6)).sum())
            result['h7_cut']=sum(graph_cut(adj,int(ids[k]),np.flatnonzero(tar[k]).tolist()) for k in np.flatnonzero(on))
        if code==2:
            # All unordered pairs of currently active candidates, pooled by pair.
            counts=tar[on].astype(int)
            intersection=counts@counts.T
            length=counts.sum(1)
            union=length[:,None]+length[None,:]-intersection
            jac=(intersection/union)[np.triu_indices(len(length),1)]
            result['h8_jac_sum']=jac.sum()
            result['h8_pair_count']=len(jac)
    return result
if __name__=='__main__':
    cp=load('current')
    pi=model_from(cp)
    alpha=float(cp['log_alpha'].exp())
    critics=[model_from(cp,k) for k in ('q_net1','q_net2')]
    store=[]
    def retain(layer,args,out):store[:]=[out[1]]
    pi.encoder.layers[-1].multiHeadAttention.register_forward_hook(retain)
    started=time.time()
    with (D/'signal.csv').open('x') as f:
        w=None
        for i in range(100):
            for data in ['complex','test']:
                path=T/f'{data}_{i}.pt'
                while not path.exists() or time.time()-path.stat().st_mtime<1:
                    if time.time()-started>1600:raise TimeoutError(path)
                    time.sleep(2)
                cache=torch.load(path,map_location='cpu',weights_only=False)
                for j in range(i%8,len(cache),8):
                    row=dict(dataset=data,index=i,step=j,**measure(cache[j][0]))
                    if w is None:
                        w=csv.DictWriter(f,fieldnames=row)
                        w.writeheader()
                    w.writerow(row)
                f.flush()
