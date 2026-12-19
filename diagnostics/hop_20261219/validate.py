"""Check the prefix-sharing evaluator directly against the repository TestWorker."""
import numpy as np
import torch
from summarize import read
from rollout import load,modes
from probe import model_from
import test_worker
def compare(data,i,mode):
    z=states[(states['dataset']==data)&(states['index']==i)]
    truth=maps[(maps['dataset']==data)&(maps['index']==i)&(maps['mode']==mode)][0]
    net=model_from(load('current' if mode!='repro' else 'repro'))
    net.bottleneck,net.long_range=modes[mode]
    # Isolated test-only module setting; never imports the driver or Ray.
    test_worker.ACTION_CHANGE_DIAGNOSTICS=(mode=='full')
    w=test_worker.TestWorker(0,net,i,device='cpu',greedy=True,save_image=False,test_set_name=data)
    w.work(i)
    r=w.perf_metrics
    assert truth['map']==r['map_name']
    assert r['travel_dist']==truth['distance']
    assert r['decisions']==truth['steps']
    assert (r['distance_at_95'] is None and np.isnan(truth['d95'])) or r['distance_at_95']==truth['d95']
    if mode=='full':
        assert r['topology']['candidates']==z['valid'].sum()
        assert r['topology']['bottleneck_candidates']==z['h7_active'].sum()
        assert r['topology']['long_range_candidates']==z['h8_active'].sum()
        for k,v in r['action_changes'].items():assert v==z['change_'+k].sum()
    print(data,i,mode,r['travel_dist'],r['distance_at_95'],r['action_changes'],'OK')
if __name__=='__main__':
    states=read('states.csv')
    maps=read('maps.csv')
    for sample in [('complex',2,'full'),('test',79,'full'),('complex',7,'disable_both'),('test',45,'disable_h7'),('test',66,'repro')]:
        compare(*sample)
