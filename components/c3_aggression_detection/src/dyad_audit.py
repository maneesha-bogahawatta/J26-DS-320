"""Retrospective diagnostics only. No training or runtime imports of this audit."""
from zipfile import ZipFile
from collections import Counter
import numpy as np
from src import dyad_replay as dr, approach_visibility as oracle
from src.foundation_io import read_csv,write_csv,write_json,sha256

OUT=dr.inp.ROOT/'audit'


def ci(values):
    x=np.asarray(values,float)
    means=np.random.default_rng(313).choice(x,(50000,len(x))).mean(1)
    return dict(n=len(values),mean=float(x.mean()),interval=np.percentile(means,[2.5,97.5]).tolist(),
                higher=int(sum(x>0)),same=int(sum(x==0)),lower=int(sum(x<0)))


def correct(frame,pair,labels):
    if not pair or len(labels)!=2:
        return False
    a,b=labels.values()
    return any(min(oracle.overlap(a,frame['boxes'][i]),oracle.overlap(b,frame['boxes'][j]))>=.5
               for i,j in (pair,pair[::-1]))


def localizations(pred,head):
    clock=dr.read(oracle.pub.TIMEBASES)['timebases']
    result=[]
    with ZipFile(oracle.pub.ROOT/'actions_bboxes.zip') as acts,ZipFile(oracle.pub.ROOT/'person_bboxes.zip') as persons:
        for r in dr.read(oracle.sf.ROOT/'frames.json'):
            if r['label']['contact_s'] is None:
                continue
            k=r['key']
            indices,target,labels=oracle.publisher(acts,persons,r,clock)
            with np.load(dr.inp.det.OUT/(k+'.npz'),allow_pickle=False) as z:
                if not np.array_equal(indices,z['idx']):
                    raise ValueError('Index mismatch')
                frames=dr.dm.df.sequence(z)
            trace=dr.dm.trace(frames,head)
            for j in target:
                f=frames[j]
                t=f['t']
                score,pair=trace[j][1]['two_stage']
                if abs(score-float(pred[k][t]['two_stage']))>1e-8:
                    raise ValueError('Score drift')
                linked=[p for p,(_,n) in f['pairs'].items() if n>0]
                strongest=max(linked,key=lambda p:dr.study.strength(f,p),default=None)
                result.append(dict(source=k,t=t,lead=r['end']-t,annotated=len(labels[j])==2,any_link=bool(linked),
                     choices=len(linked),possible=any(correct(f,p,labels[j]) for p in linked),
                     selected=correct(f,pair,labels[j]),largest=correct(f,strongest,labels[j]),score=score))
    return result


def run():
    summary=dr.read(dr.study.OUT/'summary.json')['localization']
    values=summary['two_stage']['per_source']
    gains={name:ci([v-summary[name]['per_source'][k] for k,v in values.items()])
           for name in ('largest','nearest','static','direct')}
    pred={}
    for r in read_csv(dr.ROOT/'clocks.csv'):
        pred.setdefault(r['source'],{})[float(r['t'])]=r
    records=dr.read(dr.ROOT/'results.json')['records']['two_stage']
    pairs=localizations(pred,dr.model())
    if len(pairs)!=127 or len({r['source'] for r in pairs})!=26:
        raise ValueError('Wrong coverage')
    counts={n:[sum(r[n] for r in pairs),len({r['source'] for r in pairs if r[n]})]
            for n in ('annotated','any_link','possible','selected','largest')}
    # Exhaust scores only to quantify the limit of this already frozen scalar.
    # No cut is exported, no prediction is changed.
    pos={r['source']:r['contact_s'] for r in records if r['contact_s'] is not None}
    controls={k:np.array([float(v['two_stage']) for v in s.values()]) for k,s in pred.items() if k not in pos}
    ranked=sorted([float(x.max()) for x in controls.values()],reverse=True)
    peaks={k:max(v['score'] for v in pairs if v['source']==k) for k in pos}
    # Each different control exceeding a strict cutoff forces at least one alarm.
    # At most two total alarms can meet the requested observed rate on current footage.
    max_hits=sum(v>ranked[2] for v in peaks.values())
    out=dict(script=sha256(__file__),paired_localization=gains,target_frames_and_sources=counts,
             competing=sum(r['choices']>1 for r in pairs),top_target=max(peaks.values()),control_peak=ranked[0],
             total_control_sources=len(controls),max_possible_hits_at_two_alarms=max_hits,
             diagnostic_only=True)
    print(counts,out['competing'],out['top_target'],out['control_peak'],max_hits,gains['largest'],gains['static'])
    write_csv(OUT/'targets.csv',pairs)
    write_json(OUT/'results.json',out)


if __name__=='__main__':
    run()
