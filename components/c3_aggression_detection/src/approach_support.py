"""Exploratory, scene-relative veto on frozen warning streams. No static gate."""
from pathlib import Path
import numpy as np
from src import approach_inputs as a, approach_forecast as f, teacher_replay as tr
from src.foundation_io import write_json,sha256

OUT = a.OUT/'support'
CUTS = {'any':0.,'small':.05,'primary':.10,'large':.20}


def salience(detections,height):
    # Top two visible person-box heights, in frame-height units, weighted by confidence.
    heights = np.clip((detections[:,3]-detections[:,1])/height,0.,1.)
    return float(np.sort(heights*detections[:,4])[-2:].sum())


def rise(values,times,segments):
    # Current or previous detection against a preceding 5 second median.
    # Demand a baseline and never carry observations over a scene change.
    if len(values)!=len(times) or len(times)!=len(segments) or np.any(np.diff(times)<=0):
        raise ValueError('Invalid sequence')
    out = []
    start = 0
    for i,t in enumerate(times):
        if i and (t-times[i-1]>.65 or segments[i]!=segments[i-1]):
            start=i
        while start<i and t-times[start]>5.:
            start+=1
        out.append(0. if i-start<3 else max(0.,max(values[i-1:i+1])-np.median(values[start:i-1])))
    return np.array(out)


def series(k,hashes):
    p = a.OUT/(k+'.npz')
    if sha256(p)!=hashes[k]:
        raise ValueError('Cache drift')
    with np.load(p,allow_pickle=False) as z:
        t = z['times']
        offsets,obs,height = z['offsets'],z['observed'],z['wh'][1]
        h = [salience(obs[lo:hi],height) for lo,hi in zip(offsets[:-1],offsets[1:])]
        return t,rise(h,t,z['segment'])


def apply(row,times,values,cut):
    def accepts(t):
        j = np.searchsorted(times,t,side='right')-1
        if j<0 or abs(times[j]-t)>1e-8:
            raise ValueError('Unsupported warning time')
        return bool(values[j]>cut)
    return tr.replay_row(row,[row['warnings']],accepts)


def freeze():
    plan = f.raw.read(f.sp.OUT/'plan.json')
    keys = sorted(set(k for i in range(5) for k in f.dt.partitions(plan,i)[0]+f.dt.partitions(plan,i)[1]))
    hashes = {k:sha256(a.OUT/(k+'.npz')) for k in keys}
    info = {r['key']:r for r in f.raw.read(a.OUT/'sources.json')['sources']}
    thresholds=[]
    for i in range(5):
        fit,dev,test = f.dt.partitions(plan,i)
        neg = [k for k in fit+dev if info[k]['label']['contact_s'] is None]
        if set(neg)&set(test) or len(neg)!=32:
            raise ValueError('Unexpected negative sample')
        peaks = [series(k,hashes)[1].max() for k in neg]
        thresholds.append(float(np.quantile(peaks,.9,method='higher')))
    write_json(OUT/'plan.json',dict(roles=plan,script=sha256(Path(__file__)),absolute=CUTS,
                peak90=thresholds,training=hashes,post_hoc=True,primary='fusion_primary'))
    print('Training and development peaks',thresholds)


def run():
    cfg=f.raw.read(OUT/'plan.json')
    hashes=f.raw.read(a.OUT/'hashes.json')
    if cfg['script']!=sha256(__file__) or any(hashes[k]!=v for k,v in cfg['training'].items()):
        raise ValueError('Frozen plan drift')
    plan=cfg['roles']
    roster,splits=f.it.b.split_plan()
    if plan['folds']!=splits:
        raise ValueError('Roster drift')
    controls=f.raw.read(f.sp.ROOT/'checks/results.json')['records']
    streams=dict(fusion=controls['union_change_all'], actor=controls['change_motion'],
                 V1=controls['V1_all'], joint=f.raw.read(f.OUT/'results.json')['records']['joint'])
    observations={row['source']:series(row['source'],hashes) for row in streams['V1']}
    results={}
    for name,rr in streams.items():
        for variant in [*CUTS,'peak90']:
            rows=[]
            for r in rr:
                cut=cfg['peak90'][r['fold']] if variant=='peak90' else CUTS[variant]
                rows.append(apply(r,*observations[r['source']],cut))
            results[name+'_'+variant]=rows
    summary={k:f.dt.audit(v,plan,roster) for k,v in results.items()}
    write_json(OUT/'results.json',dict(summary=summary,records=results,exploratory=True))
    for k,s in summary.items():
        print(k,s['timely'],s['premature'],s['late'],s['silent'],s['false_alarms'],s['pre_window_alarms'])


if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--freeze']:
        freeze()
    elif not sys.argv[1:]:
        run()
    else:
        raise ValueError('Use --freeze before evaluation')
