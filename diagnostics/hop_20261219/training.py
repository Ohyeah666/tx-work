"""Run from repository root. Read each TensorBoard file separately. Offline W&B cross-check."""
from pathlib import Path
import os,struct,csv,io,json
import numpy as np
from tensorboard.compat.proto.event_pb2 import Event
from wandb.sdk.internal.datastore import DataStore
from wandb.proto.wandb_internal_pb2 import Record
D=Path(os.getenv('D',Path(__file__).parent))
spec={'Full':('hopformer_full',1797598564,'9ijxq8ii'),'Origin':('origin_main',1780380585,'0huefstd'),
      'Repro':('ae_clean',1776761145,None),'Off':('origin-cnn-edge-off',1788504914,'dzor5cde'),
      'CNN':('cnn_stride4_dilation_edge_dist',None,'mqfuj0ge'),
      'Edge':('only_edge_dist',None,'jvveoo89'),'CNNonly':('only_cnn_stride4_dilation',None,'iy1vgxcn')}
tags=['Perf/Travel Distance','Perf/Success Rate','Perf/Explored Rate','Perf/Reward','Losses/Q Value Loss','Losses/Entropy',
      'Losses/Log Alpha','Losses/Policy Grad Norm','Losses/Q Value Grad Norm','Attention/h7_activation_ratio','Attention/h8_activation_ratio']
names='distance success coverage reward qloss negH logalpha gradpi gradq h7 h8'.split()

def tensorboard(p):
    raw=io.BytesIO(p.read_bytes())
    out={}
    while len(header:=raw.read(12))==12:
        length=struct.unpack('<Q',header[:8])[0]
        payload=raw.read(length)
        if len(raw.read(4))<4:break
        ev=Event.FromString(payload)
        for v in ev.summary.value:
            if v.tag in tags:
                out.setdefault(ev.step,{})[v.tag]=v.simple_value
    return {s:row for s,row in out.items() if tags[0] in row}

def wb(p):
    # Use an in-memory snapshot so even open_for_scan's r+b never touches live files.
    d=DataStore()
    raw=p.read_bytes()
    d._fp=io.BytesIO(raw)
    d._size_bytes=len(raw)
    d._opened_for_scan=True
    d._read_header()
    out={}
    while True:
        try: b=d.scan_data()
        except (AssertionError,struct.error) as err:
            if d._fp.tell()<len(raw)-8:raise
            print('incomplete W&B tail',err)
            break
        if not b: break
        r=Record.FromString(b)
        if r.HasField('history'):
            row={v.key or '/'.join(v.nested_key):json.loads(v.value_json) for v in r.history.item}
            if tags[0] in row:out[int(row['_step'])]=row
    return out
if __name__=='__main__':
    with (D/'training.csv').open('x') as f:
        w=csv.writer(f)
        w.writerow(['run','step',*names])
        for name,(folder,tm,runid) in spec.items():
            path=Path('train')/folder
            if tm is None:tm=max(path.glob('events.out.tfevents.*'),key=lambda p:p.stat().st_size).name.split('.')[3]
            p=next(path.glob('events.out.tfevents.'+str(tm)+'.*'))
            tb=tensorboard(p)
            if name=='Full':tb={s:r for s,r in tb.items() if s<=8864}
            print(name,p,len(tb),min(tb),max(tb),list(tb[min(tb)]))
            if runid:
                source=wb(next(path.glob(f'wandb/run-*-{runid}/*.wandb')))
                steps=tb.keys()&source.keys()
                diff=[(r[tag],source[s][tag]) for s,r in tb.items() if s in steps for tag in r if tag in source[s]]
                print('W&B',runid,len(source),min(source),max(source),'aligned',len(steps),len(diff),'max relative scaled err',max(abs(u-v)/max(1,abs(u)) for u,v in diff))
            for s,row in tb.items():
                w.writerow([name,s,*[row.get(tag,'nan') for tag in tags]])
