"""Counterfactual policy and critic probes on identical greedy Full observations."""
import os,time,sys,csv,io,subprocess
from pathlib import Path
import numpy as np
import torch
from rollout import T,D,load,modes
from model import PolicyNet,QNet,_head_mask,_action_mask
from topology import build_topology
from evaluation import ABLATIONS
import types

def model_from(cp,k='policy'):
    net=(PolicyNet if k=='policy' else QNet)(4,128)
    net.load_state_dict(cp[k+'_model'])
    return net.eval()

def diagnostics(cp):
    with (D/'moments.csv').open('x') as f:
        w=csv.writer(f)
        w.writerow(['net','param','step','head','grad_rms'])
        for k in ('policy','q_net1','q_net2'):
            net=model_from(cp,k)
            opt=cp[k+'_optimizer']
            for (key,tensor),i in zip(net.named_parameters(),opt['param_groups'][0]['params']):
                st=opt['state'][i]
                v=st['exp_avg_sq']
                assert tensor.shape==v.shape
                if 'encoder.layers.5.multiHeadAttention.' in key:
                    for h,x in enumerate(v.mean((1,2)).sqrt().tolist()):
                        w.writerow([k,key.rsplit('.',1)[1],int(st['step']),h+1,x])

def blank_targets(codes,edges):
    # Self-only control on active rows, preserves local fallback otherwise.
    # Separate per-head boolean tables since both heads may select the same row.
    out=[]
    for code in [1,2]:
        active=(codes==code).any(-1,keepdim=True)
        out.append(torch.zeros_like(codes,dtype=torch.bool).scatter_(2,edges.transpose(1,2),active))
    return out

def randomize(obs,rng):
    nodes,edges,cur,_,pad,_,codes=obs
    # Uniform permutation within each candidate's eligible positive-utility nodes.
    # Preserve number of targets, active rows and disjointness of H7 and H8.
    altered=codes.clone()
    pool=np.flatnonzero(nodes[0,:,2].numpy()>0)
    for a in torch.where(codes.any(-1)[0])[0].tolist():
        ok=pool[(pool!=int(cur))&(pool!=int(edges[0,0,a]))]
        altered[0,a,ok]=codes[0,a,rng.permutation(ok)]
    assert all(torch.equal((altered==b).sum(-1),(codes==b).sum(-1)) for b in [1,2])
    return altered

def prepared(net,obs):
    # Rerun only layer six and decoder for each intervention.
    nodes,edges,cur,pad,ep,local,codes=obs
    h=net.initial_embedding(nodes)
    for layer in net.encoder.layers[:-1]:h=layer(h,pad,local)
    def run(flags=(True,True),tables=None):
        tables=[codes==1,codes==2] if tables is None else tables
        masks=tuple(_head_mask(local,tbl,edges,cur) if on else local for on,tbl in zip(flags,tables))
        feat=net.encoder.layers[-1](h,pad,local,masks)
        if isinstance(net,PolicyNet):return net.output_policy(feat,edges,cur,ep,pad)[0].exp()
        return net.output_q_values(feat,edges,cur,ep,pad)[0][0,:,0]
    return run

def summarize_change(row,label,x,y):
    row['change_'+label]=int(x.argmax()!=y.argmax())
    row['tv_'+label]=float((x-y).abs().sum()/2)

def state(row,obs,a,check,measure_q,rng):
    nodes,edges,cur,pad,ep,local,codes=obs
    valid=torch.where(~_action_mask(edges,cur,ep)[0,0])[0]
    ids=edges[0,0,valid]
    row.update(valid=len(valid),n=nodes.size(1),current0=int(cur==0),
               zero_neighbor=int(cur!=0 and not local[0,cur.item(),0]),targets=int((nodes[0,:,2]>0).sum()),
               no_local=int((nodes[0,ids,2]==0).all()))
    pol=prepared(pi,obs)
    p=pol()
    assert a==p.argmax()
    att=last[0]
    row['pmax']=float(p.max())
    row['margin']=float(-torch.diff(p.topk(2).values)[0])
    row['entropy']=float(-torch.special.xlogy(p,p).sum())
    if check:
        assert torch.equal(build_topology(*obs[:6]),codes)
        for flags in modes.values():assert torch.equal(pol(flags),pi(*obs,attention_heads=flags)[0].exp())
        args=[x.clone() if x is not None else None for x in obs[:6]]
        args[4]=args[4].long()
        args[5]=args[5].float()
        row['baseline_max_error']=float((old(*args)[0].exp()-pol((False,False))).abs().max())
    for h,b in [(7,1),(8,2)]:
        tag=f'h{h}_'
        membership=codes[0,valid]==b
        cnt=membership.sum(-1)
        on=cnt>0
        active=ids[on]
        weights=att[h-1,0,active]
        mass=(weights*membership[on]).sum(-1)
        row.update({tag+'active':len(active),tag+'targets':int(cnt.sum()),tag+'mass_sum':float(mass.sum()),
                    tag+'mass_high':int((mass>.5).sum()),tag+'uniform_sum':float((cnt[on]/(cnt[on]+1)).sum()),
                    tag+'chosen':int((codes[0,a]==b).any()),tag+'same':int(on.any() and (membership==membership[0]).all()),
                    tag+'all':int(on.all()),tag+'on_mass':float(p[valid][on].sum())})
        if len(active):
            assert torch.allclose(weights.sum(-1),torch.ones(len(active)),atol=2e-6)
            assert (weights.masked_fill(membership[on],0).sum(-1)-weights[torch.arange(len(active)),active]).abs().max()<1e-6
    active=bool(codes.any())
    preds={}
    for key,flags in ABLATIONS.items():
        alt=pol(flags) if active else p
        preds[key]=int(alt.argmax())
        summarize_change(row,key,p,alt)
    row['alternative']=preds['disable_both']
    if active:
        rnd=randomize(obs,rng)
        rerolled=pol(tables=[rnd==1,rnd==2])
        self_p=pol(tables=blank_targets(codes,edges))
        row['permuted']=int(not torch.equal(rnd,codes))
        for ctrl,net in [('early',early),('repro',repro)]:
            f=prepared(net,obs)
            summarize_change(row,ctrl,f(),f((False,False)))
    else:
        rerolled=self_p=p
        row['permuted']=0
        for label in ['early','repro']:summarize_change(row,label,p,p)
    summarize_change(row,'shuffle',p,rerolled)
    summarize_change(row,'self',p,self_p)
    if measure_q or row['change_disable_both']:
        row['q_subsample']=int(measure_q)
        qs=[prepared(net,obs) for net in critics]
        q1,q2=[q() for q in qs]
        v=torch.minimum(q1,q2)
        local_v=torch.minimum(*[q((False,False)) for q in qs])
        delta=(v-local_v)[valid]
        row['q_delta_span']=float(delta.max()-delta.min())
        row['q_change']=int(v[valid].argmax()!=local_v[valid].argmax())
        row['q_critics_disagree']=int(q1[valid].argmax()!=q2[valid].argmax())
        row['q_actor_disagree']=int(valid[v[valid].argmax()]!=a)
        row['q_pref_full']=float(v[a]-v[row['alternative']])
        row['q1_pref_full']=float(q1[a]-q1[row['alternative']])
        row['q2_pref_full']=float(q2[a]-q2[row['alternative']])
        if check:
            for q,net in zip([q1,q2],critics):
                assert torch.equal(q,net(*obs)[0][0,:,0])
    return row

if __name__=='__main__':
    torch.set_num_threads(1)
    cp=load('current')
    diagnostics(cp)
    pi=model_from(cp)
    critics=[model_from(cp,k) for k in ('q_net1','q_net2')]
    last=[]
    def store(layer,args,out):last[:]=[out[1]]
    pi.encoder.layers[-1].multiHeadAttention.register_forward_hook(store)
    early=model_from(torch.load(next(Path('model/hopformer_full').glob('*124745*/checkpoint.pth')),map_location='cpu',weights_only=True))
    repro=model_from(load('repro'))
    original=types.ModuleType('baseline')
    exec(subprocess.check_output(['git','show','efee5f4:model.py']),original.__dict__)
    old=original.PolicyNet(4,128).eval()
    old.load_state_dict(cp['policy_model'])
    start=time.time()
    rng=np.random.default_rng(20261219)
    with torch.inference_mode(),(D/'states.csv').open('x') as fout:
        w=None
        for i in range(100):
            for data in ('complex','test'):
                path=T/f'{data}_{i}.pt'
                while not path.exists() or time.time()-path.stat().st_mtime<1:
                    if time.time()-start>1600:raise TimeoutError(path)
                    time.sleep(2)
                # These are our own local cache files from rollout.py.
                cache=torch.load(path,map_location='cpu',weights_only=False)
                for j,(obs,a,cov,dist) in enumerate(cache):
                    row=state(dict(dataset=data,index=i,step=j,action=a,coverage=cov,distance=dist),
                              obs,a,j==len(cache)//2,j%4==0,rng)
                    if w is None:
                        keys=[*row,'baseline_max_error'] if 'baseline_max_error' not in row else list(row)
                        w=csv.DictWriter(fout,fieldnames=keys)
                        w.writeheader()
                    w.writerow(row)
                fout.flush()
            if i%10==0:print(i,round(time.time()-start,1),flush=True)
