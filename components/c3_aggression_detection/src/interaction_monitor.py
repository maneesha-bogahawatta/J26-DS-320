"""Bounded two-frame verification of incoming visibility-rise proposals on CPU.

The upstream detector, sampler and proposal sources run separately. This monitor
does not make standalone predictions. Fold selection belongs to the study runner.
"""
from collections import deque
import time
import cv2
import numpy as np
from src import interaction_adapt as adapt
from src.foundation_io import sha256,write_csv,write_json

rp=adapt.rp
read=rp.read


class Monitor:
    def __init__(self,encoder,heads,model):
        self.encoder=encoder
        self.heads=heads
        self.model=model
        self.frames=deque(maxlen=2)
        self.last_alarm=-np.inf

    def reset(self):
        self.frames.clear()
        self.last_alarm=-np.inf

    def update(self,t,segment,frame,detections,proposal):
        if not np.isfinite(t) or (self.frames and t<=self.frames[-1][0]):
            raise ValueError('Invalid clock')
        if self.frames and (self.frames[-1][1]!=segment or t-self.frames[-1][0]>.65):
            self.frames.clear()
        self.frames.append((t,segment,frame.copy(),detections.copy()))
        result=dict(time=t,proposal=bool(proposal),warning=False,observation=None,margin=None)
        if not proposal:
            return result
        times=np.array([r[0] for r in self.frames])
        seg=[r[1] for r in self.frames]
        boxes=[r[3] for r in self.frames]
        choice=rp.pick(t,times,seg,np.cumsum([0]+list(map(len,boxes))),np.concatenate(boxes))
        if choice is None:
            return result
        i,b=choice
        pair=self.encoder(self.frames[i][2],b)
        feats=adapt.transform(pair[None].astype(float),self.heads,self.model)
        margin=float((feats@self.model['beta'])[0]-self.model['guard'])
        if not np.isfinite(margin):
            raise ValueError('Bad score')
        if margin>0 and t-self.last_alarm>=5.-1e-9:
            self.last_alarm=t
            result['warning']=True
        return dict(result,margin=margin,observation=float(times[i]))


def run():
    cv2.setNumThreads(1)
    heads=rp.frozen()
    models={}
    for name,h in read(adapt.ROOT/'frozen.json').items():
        if sha256(adapt.ROOT/name)!=h:
            raise ValueError('Checkpoint drift')
        models[int(name[4])]=read(adapt.ROOT/name)
    records=read(adapt.ROOT/'results.json')['records']['combined_guard']
    expected={r['source']:r for r in records}
    data,extra=rp.streams()
    det=rp.view.det
    sources={r['key']:r for r in read(det.OUT/'sources.json')['sources']}
    sources.update({r['key']:r for r in read(rp.trial.extra.extra.OUT/'protocol.json')['inputs']})
    encoder=rp.view.Embed()
    receipt={d:read(d/'hashes.json') for d in [det.OUT,rp.trial.extra.ROOT]}
    measurements=[]
    for k,v in data.items():
        ref=expected[k]
        fold=models[v['row']['fold']]
        if k in fold['fit']:
            raise ValueError('Training overlap')
        monitor=Monitor(encoder,heads,fold['models']['combined'])
        times_out=[]
        if v['rise']:
            folder=rp.trial.extra.ROOT if k in extra else det.OUT
            p=folder/(k+'.npz')
            if sha256(p)!=receipt[folder][k] or sha256(sources[k]['video'])!=sources[k]['digest']:
                raise ValueError('Input drift')
            with np.load(p,allow_pickle=False) as z:
                times,idx,seg,off,boxes=[z[n] for n in ('times','idx','segment','offsets','observed')]
            # Sparse replay is exact for this buffer. Re-decode both observations of
            # every proposal and carry the last alarm across all gaps in a recording.
            target={j for i,t in enumerate(times) if t in v['rise'] for j in (i-1,i) if j>=0}
            lookup={int(idx[j]):j for j in target}
            for n,frame in rp.view.frames(sources[k]['video'],lookup):
                j=lookup[n]
                t=float(times[j])
                start=time.perf_counter()
                result=monitor.update(t,int(seg[j]),frame,boxes[off[j]:off[j+1]],t in v['rise'])
                seconds=time.perf_counter()-start
                if result['proposal']:
                    measurements.append(dict(source=k,seconds=seconds,**result))
                if result['warning']:
                    times_out.append(t)
        if times_out!=ref['warnings']:
            raise ValueError('Streaming drift '+k)
    if len(measurements)!=sum(len(v['rise']) for v in data.values()):
        raise ValueError('Missing proposals')
    ms=[r['seconds']*1000 for r in measurements if r['margin'] is not None]
    leads={}
    for r in measurements:
        record=expected[r['source']]
        t=record['contact_s']
        if t and r['warning'] and r['time']==record['warnings'][0]:
            leads[r['source']]=dict(raw=t-r['time'],after=t-r['time']-r['seconds'])
    stats=dict(sources=len(records),proposals=len(measurements),scored=len(ms),median_ms=float(np.median(ms)),
        p95_ms=float(np.percentile(ms,95)),first_leads=leads,timely_with_filter_only=sum(
            1<=v['after']<=3 for v in leads.values()),full_pipeline_timing=False)
    # Runtime measurements vary. Preserve previous runs.
    out=adapt.ROOT/('clock_'+str(time.time_ns()))
    write_csv(out/'measurements.csv',measurements)
    write_json(out/'stats.json',dict(stats,script=sha256(__file__)))
    print(out,stats)


if __name__=='__main__':
    run()
