"""Utility sensitivities at fixed graph. Differentiate logits, never take an optimizer step."""
import time,csv
import numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.sparse import csr_matrix
import torch
from rollout import D,T,load
from probe import model_from

def gradients(net,flags,obs,top2=None):
    x=obs[0].detach().clone().requires_grad_(True)
    logp=net(x,*obs[1:],attention_heads=flags)[0]
    if top2 is None:top2=logp.topk(2).indices
    a,b=top2
    q,k,_=context
    layer=net.pointer
    query=(q.detach()@layer.w_query)[0,0]
    keys=(k@layer.w_key)[0]
    s=layer.tanh_clipping*torch.tanh((query*keys).sum(-1)*layer.norm_factor)
    assert abs(float(s[a]-s[b]-logp[a]+logp[b]))<1e-4
    def g(term,keep=True):
        return torch.autograd.grad(term,x,retain_graph=keep)[0][0,:,2].numpy()
    own=g(s[a])
    rival=g(s[b])
    total=g(logp[a]-logp[b],False)
    return top2,own,rival,total

if __name__=='__main__':
    pi=model_from(load('current'))
    repro=model_from(load('repro'))
    context=[]
    def remember(module,args):context[:]=args
    for net in [pi,repro]:net.pointer.register_forward_pre_hook(remember)
    start=time.time()
    with (D/'sensitivity.csv').open('x') as f:
        writer=None
        for i in range(100):
            for data in ['complex','test']:
                path=T/f'{data}_{i}.pt'
                while not path.exists() or time.time()-path.stat().st_mtime<1:
                    if time.time()-start>1600:raise TimeoutError(path)
                    time.sleep(2)
                cache=torch.load(path,map_location='cpu',weights_only=False)
                for j in range(i%8,len(cache),8):
                    obs,a,_,_=cache[j]
                    if not obs[-1].any() or int((obs[1]>0).sum())<2:continue
                    grads={'full':gradients(pi,(True,True),obs)}
                    ab=grads['full'][0]
                    if not obs[6][0,ab].any():continue
                    if int((obs[1][0,0,ab]==0).any()):continue
                    ids=obs[1][0,0,ab].numpy()
                    hops=dijkstra(csr_matrix(~obs[5][0].numpy()),indices=ids,directed=True,unweighted=True)
                    grads['local']=gradients(pi,(False,False),obs,ab)
                    grads['repro']=gradients(repro,(False,False),obs,ab)
                    codes=obs[6][0,ab].numpy()
                    eligible=obs[0][0,:,2].numpy()>0
                    eligible[int(obs[2])]=False
                    for k in (0,1):
                        groups={'h7_6':(codes[k]==1)&(hops[k]==6),
                                'other6':(codes[k]==0)&(hops[k]==6)&eligible,
                                'h8':codes[k]==2}
                        if k==0:groups['shared8']=(codes==2).all(0)
                        for group,select in groups.items():
                            if not select.any():continue
                            rec=dict(dataset=data,index=i,step=j,rank=k+1,group=group,count=select.sum())
                            for tag,(_,u,v,w) in grads.items():
                                own=(u,v)[k]
                                for name,arr in [('own',own),('direct',u-v),('total',w)]:
                                    rec[tag+'_'+name]=np.abs(arr[select]).mean()
                            if writer is None:
                                writer=csv.DictWriter(f,fieldnames=rec)
                                writer.writeheader()
                            writer.writerow(rec)
                    context.clear()
                f.flush()
