"""One fixed V1 head, one fixed entry gate, no labels used in prediction."""
import argparse
from collections import deque
from pathlib import Path
import cv2
import torch
import numpy as np
from src import entry_controls as ctl, interval_recount as ir, approach_inputs as det
from src import approach_support as support, dyad_confirm as gate, interaction_views as view
from src.vjepa_temporal_probe import causal_pairs
from src.predict_advanced import CausalDecision
from src.foundation_io import sha256,write_json,write_csv

OUT=ctl.ROOT/'challenge'
read=ctl.read


def head(fold):
    base=ir.b.DEFAULT/str(fold)
    if sha256(base/'v1/experimental_head.pt')!=read(base/'receipt.json')['sha']:
        raise ValueError('Wrong V1 checkpoint')
    return ir.study.previous.load_model(base/'v1')


class Entry:
    """Entry = any detected person in the last two samples, absent on most preceding samples."""
    def __init__(self):
        self.confirm=gate.Confirmation()

    def step(self,t,segment,visible,candidate):
        accepted,flags=self.confirm.step(t,segment,visible,0.,candidate,False)
        if not candidate:
            reason='no V1 alarm'
        elif flags is None:
            reason='insufficient history'
        elif 'entry' in accepted:
            reason='visible after absence'
        elif flags['entry']:
            reason='cooldown'
        else:
            reason='no visibility transition'
        return 'entry' in accepted,reason


class Predictor:
    """Causal V1 readout. Eight-frame encodings are supplied by the original model."""
    def __init__(self,model,state):
        self.model=model
        self.policy=CausalDecision((state['threshold'],1.000001))
        self.history=deque(maxlen=8)

    @torch.inference_mode()
    def update(self,t,vector,segment=0):
        prob=None
        if vector is not None:
            v=np.asarray(vector,dtype=np.float32)
            if v.ndim!=1 or not np.isfinite(v).all():
                raise ValueError('Invalid embedding')
            self.history.append((dict(t_s=t,segment_id=segment),v.copy()))
            records=[r[0] for r in self.history]
            idx,ref,gap=causal_pairs(records,np.arange(len(records)))
            available=len(idx)>0 and idx[-1]==len(records)-1
            delta=(v-self.history[ref[-1]][1])/gap[-1] if available else np.zeros_like(v)
            x=np.concatenate((v,delta,[float(available)])).astype(np.float32)
            prob=self.model(torch.from_numpy(x)[None]).sigmoid().item()
        status,smooth,alarm=self.policy.update(t,(prob,0.) if prob is not None else None,prob is not None,segment,None)
        return dict(t=t,score=prob,smoothed=None if smooth is None else float(smooth[0]),
                    candidate=bool(alarm),status=status)


def score_context(c,directory,receipt,model,state):
    from src.vjepa_contact_probe import load_features
    idx,vec=load_features(c,directory,receipt)
    lookup=dict(zip(idx,vec,strict=True))
    runtime=Predictor(model,state)
    results=[runtime.update(r['t_s'],lookup.get(i),r['segment_id']) for i,r in enumerate(c['records'])]
    return results


def gate_video(c,times,proposals,yolo):
    """Sparse exact entry replay. Decode only the past five seconds for each V1 proposal."""
    from src.auto_annotate_precursors_v4 import SceneChangeGuard
    if not proposals:
        return [],[]
    indices=[i for i,t in enumerate(times) if any(0<=alarm-t<=5 for alarm in proposals)]
    numbers=[c['records'][i]['source_frame_number'] for i in indices]
    if len(set(numbers))!=len(numbers):
        raise ValueError('Repeated frame')
    guard=SceneChangeGuard()
    monitor=Entry()
    warnings,details=[],[]
    for i,(number,frame) in zip(indices,view.frames(c['video'],numbers),strict=True):
        guard.update(frame)
        obs=det.observe(yolo,frame)
        t=times[i]
        emitted,reason=monitor.step(t,guard.cuts,support.salience(obs,frame.shape[0]),t in proposals)
        if emitted:
            warnings.append(t)
        details.append(dict(source=c['video_id'],t=t,frame=number,detections=len(obs),cut=guard.cuts,
                            proposal=t in proposals,entry=emitted,reason=reason))
    return warnings,details


def run(stage):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    model,state=head(0)
    cfg=read(ctl.ROOT/'plan.json')
    if (cfg['gate']!=sha256(gate.__file__) or cfg['code']!=sha256(ctl.__file__) or cfg['detector']!=det.SHA
        or cfg['locked']!=sha256(ctl.cpu.p.LOCKED) or cfg['v1']!=sha256(ir.b.DEFAULT/'0/v1/experimental_head.pt')):
        raise ValueError('Experiment inputs changed')
    expected={r['video_id']:r for r in cfg['stages'][stage]}
    cs,d,receipt=ir.study.bundle(ctl.ROOT/str(stage))
    if len(cs)!=len(expected) or {c['video_id'] for c in cs}!=set(expected):
        raise ValueError('Missing control')
    bank={}
    for c in cs:
        k=c['video_id']
        if (k in state['fit_ids']+state['dev_ids'] or sha256(c['video'])!=expected[k]['content_sha256']
            or c['group']!=expected[k]['group'] or c['start']!=0 or abs(c['end']-expected[k]['duration'])>.01
            or c.get('onset') is not None or c['role']!='evaluation'):
            raise ValueError('Source drift '+k)
        idx,x=ir.b.P.features_for(c,d,receipt,pose=False)
        bank[k]=(c,idx,torch.from_numpy(x).double(),dict(kind='weak_normal',contact_s=None,frame_interval_s=0.))
    # Independent batch replay must agree with the incremental head.
    refs=ir.v1(bank,list(bank),0)
    yolo=None
    rows,decisions,checks=[],[],[]
    for r in refs:
        k=r['source']
        c=bank[k][0]
        timeline=score_context(c,d,receipt,model,state)
        proposals=[s['t'] for s in timeline if s['candidate']]
        if proposals!=r['warnings']:
            raise ValueError('Batch and stream disagree')
        if proposals and yolo is None:
            yolo=det.detector()
        alarms,details=gate_video(c,[s['t'] for s in timeline],proposals,yolo)
        rows.append(dict(source=k,seconds=c['end'],V1=proposals,entry=alarms,decisions=len(timeline),
                         scored=sum(s['score'] is not None for s in timeline)))
        checks.extend(details)
        decisions.extend(dict(source=k,**s) for s in timeline)
    folder=OUT/str(stage)
    write_csv(folder/'decisions.csv',decisions)
    if checks:
        write_csv(folder/'checks.csv',checks)
    write_json(folder/'results.json',dict(records=rows,stage=stage,code=sha256(__file__),plan=sha256(ctl.ROOT/'plan.json'),
                       encoding=sha256(d/'encoding.json')))
    print(stage,len(rows),sum(r['seconds'] for r in rows),sum(len(r['V1']) for r in rows),sum(len(r['entry']) for r in rows))


def summary():
    rows=[]
    for stage in range(3):
        result=read(OUT/str(stage)/'results.json')
        if result['code']!=sha256(__file__) or result['plan']!=sha256(ctl.ROOT/'plan.json'):
            raise ValueError('Changed evaluation')
        rows.extend(result['records'])
    seconds=sum(r['seconds'] for r in rows)
    if len({r['source'] for r in rows})!=12 or abs(seconds-1056)>.01:
        raise ValueError('Incomplete evaluation')
    stats={}
    for key in ('V1','entry'):
        count=sum(len(r[key]) for r in rows)
        stats[key]=dict(n=count,per_hour=count*3600/seconds)
    write_json(OUT/'results.json',dict(records=rows,seconds=seconds,stats=stats,weak_only=True))
    print(seconds,stats)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',type=int,choices=(0,1,2,3))
    s=p.parse_args().stage
    summary() if s==3 else run(s)
