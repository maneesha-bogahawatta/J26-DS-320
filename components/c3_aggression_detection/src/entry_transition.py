"""Causal transition ablation on the archived comparison and frozen control extension."""
from collections import deque
import cv2
import numpy as np
from src import entry_independent as ind, dyad_replay as dr, dyad_diagnosis as diagnosis
from src.foundation_io import sha256,write_csv,write_json

OUT=ind.ROOT/'comparison'
MODES=('V1','v1_entry','actor','entry','transition','rise')
read=ind.read


class Transition:
    def __init__(self):
        self.past=deque()
        self.last=dict.fromkeys(MODES,-np.inf)

    def step(self,t,segment,boxes,height,v1,actor):
        if self.past:
            delta=t-self.past[-1][0]
            if delta<=0:
                raise ValueError('Bad clock')
            if segment!=self.past[-1][1] or delta>.65:
                self.past.clear()
        while self.past and t-self.past[0][0]>5.:
            self.past.popleft()
        strength=ind.ec.support.salience(boxes,height)
        count=min(2,int(((boxes[:,3]>boxes[:,1])&(boxes[:,4]>0)).sum()))
        self.past.append((t,segment,count,strength))
        if not (v1 or actor):
            return []
        entry=transition=rise=False
        if len(self.past)>=4:
            arr=np.asarray(self.past)
            old,recent=arr[:-2],arr[-2:]
            now=recent[:,2].max()
            entry=now>0 and np.median(old[:,2])==0
            transition=entry or (now==2 and np.median(old[:,2])==1)
            rise=recent[:,3].max()>np.median(old[:,3])
        allow=dict(V1=v1,v1_entry=v1 and entry,actor=actor,entry=entry,transition=transition,rise=rise)
        accepted=[]
        for mode in MODES:
            if allow[mode] and t-self.last[mode]>=5.-1e-9:
                self.last[mode]=t
                accepted.append(mode)
        return accepted


def cached(k,extra):
    folder=dr.OLD.extra.ROOT if k in extra else dr.inp.det.OUT
    p=folder/(k+'.npz')
    if sha256(p)!=read(folder/'hashes.json')[k]:
        raise ValueError('Changed cache')
    with np.load(p,allow_pickle=False) as z:
        off,obs=z['offsets'],z['observed']
        h=int(z['wh'][1])
        for t,c,a,b in zip(z['times'],z['segment'],off,off[1:]):
            yield float(t),int(c),obs[a:b],h


def fresh(c,proposals,model):
    from src.auto_annotate_precursors_v4 import SceneChangeGuard
    if sha256(c['video'])!=c['content_sha256']:
        raise ValueError('Changed recording')
    rec={r['source_frame_number']:r['t_s'] for r in c['records'] if any(0<=u-r['t_s']<=5 for u in proposals)}
    guard=SceneChangeGuard()
    for n,im in ind.ec.view.frames(c['video'],rec):
        guard.update(im)
        yield rec[n],guard.cuts,ind.ec.det.observe(model,im),im.shape[0]


def replay(k,observations,obj):
    result={m:[] for m in MODES}
    rt=Transition()
    seen=set()
    for t,c,b,h in observations:
        seen.add(t)
        for mode in rt.step(t,c,b,h,t in obj['V1'],t in obj['actor']):
            result[mode].append(t)
    if not set(obj['V1']+obj['actor'])<=seen or result['V1']!=obj['V1']:
        raise ValueError('Unpaired proposals '+k)
    return result


def run():
    cv2.setNumThreads(1)
    data,extra=dr.rp.streams()
    ref={r['source']:r['warnings'] for r in read(diagnosis.OUT/'diagnoses.json')['alarms']['records']['v1_entry']}
    actor={r['key']:r['actor'] for r in read(ind.ROOT/'actor.json')}
    v1={r['source']:r for r in read(ind.ec.OUT/'results.json')['records']}
    if set(actor)!=set(v1) or set(v1)&set(data):
        raise ValueError('Unexpected roster')
    write_json(OUT/'plan.json',dict(code=sha256(__file__),actor=sha256(ind.ROOT/'actor_protocol.json'),
                  primary='transition',unseen_control_ids=sorted(v1),fold=0))
    records=[]
    for k,obj in data.items():
        rr=replay(k,cached(k,extra),obj)
        if rr['v1_entry']!=ref[k]:
            raise ValueError('V1 gate drift')
        row=obj['row']
        records.append(dict(key=k,cohort='fight' if row['contact_s'] else 'extra' if k in extra else 'main',
                            seconds=row['end_s']-row['start_s'],contact=row['contact_s'],**rr))
    detector=None
    for i in range(3):
        for c in read(ind.ec.ctl.ROOT/str(i)/'inputs/benchmark.json')['contexts']:
            k=c['video_id']
            obj=dict(V1=v1[k]['V1'],actor=actor[k])
            times=obj['V1']+obj['actor']
            if times and detector is None:
                detector=ind.ec.det.detector()
            rr=replay(k,fresh(c,times,detector) if times else [],obj)
            if rr['v1_entry']!=v1[k]['entry']:
                raise ValueError('Entry drift')
            records.append(dict(key=k,cohort='fresh',seconds=c['end'],contact=None,**rr))
    pos=[r for r in records if r['contact'] is not None]
    neg=[r for r in records if r['contact'] is None]
    sec=sum(r['seconds'] for r in neg)
    if len(pos)!=26 or len(neg)!=68 or abs(sec-4817.05333333)>.001:
        raise ValueError('Coverage')
    table=[]
    for m in MODES:
        leads=[r['contact']-r[m][0] for r in pos if r[m]]
        counts={cohort:sum(len(r[m]) for r in neg if r['cohort']==cohort) for cohort in ('main','extra','fresh')}
        subset=[r for r in neg if r['key']!='n_158_0_0_1_0']
        timely=sum(1<=v<=3 for v in leads)
        table.append(dict(method=m,timely=timely,recall=timely/26,early=sum(v>3 for v in leads),late=sum(v<1 for v in leads),
            silent=26-len(leads),early_total=sum(u<r['contact']-3 for r in pos for u in r[m]),
            delay_200ms=sum(1<=v-.2<=3 for v in leads),**counts,per_hour=sum(counts.values())*3600/sec,
            excluding_warning_file=sum(len(r[m]) for r in subset)*3600/sum(r['seconds'] for r in subset)))
    write_csv(OUT/'summary.csv',table)
    write_json(OUT/'results.json',dict(records=records,summary=table,seconds=sec))


if __name__=='__main__':
    run()
