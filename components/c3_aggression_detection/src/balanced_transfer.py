"""Frozen pair density transfer on the same 94 sources as archived V1."""
import numpy as np
from src import balanced_pair as bp, dyad_replay as d, restart_pose as rp, motion_recurrence as mr
from src.foundation_io import sha256,write_json
from pathlib import Path

OUT=bp.OUT/'transfer'
REF=Path('outputs/peer_warning_v1/events.json')
CONTROL=mr.m.prior.pc.OUT/'plan.json'
read=d.read


def inputs(events):
    _,rows,more=d.plan_sources()
    roots={k:d.OLD.extra.ROOT if k in more else d.inp.det.OUT for k in rows}
    for r in read(rp.ROOT/'plan.json')['rows']:
        k=r['key']
        if k not in rows:
            rows[k]=r
            roots[k]=rp.ROOT
    hashes={p:read(p/'hashes.json') for p in set(roots.values())}
    controls={r['key']:r for r in read(CONTROL)['rows']}
    keys={r['key'] for r in events}
    used=set(read(d.inp.iv.ROOT/'ut/plan.json')['source'].values())
    ids={rows[k]['digest'] for k in keys}
    if len(ids)!=94 or ids&used:
        raise ValueError('Source overlap')
    for key in sorted(keys):
        r=rows[key]
        folder=roots[key]
        path=folder/(key+'.npz')
        if sha256(path)!=hashes[folder][key]:
            raise ValueError('Pose drift')
        contact=next(e['contact'] for e in events if e['key']==key)
        if contact is None:
            c=controls[key]
            if c['digest']!=r['digest'] or abs(c['start']-r['times'][0])>.1 or abs(c['start']+c['seconds']-r['times'][-1])>.55:
                raise ValueError('Wrong control exposure')
        elif contact!=r['label']['contact_s'] or max(r['times'])>=contact:
            raise ValueError('Boundary drift '+key)
        with np.load(path,allow_pickle=False) as z:
            if str(z['digest'])!=r['digest'] or str(z['weights'])!=d.inp.det.SHA or not np.array_equal(z['times'],r['times']):
                raise ValueError('Invalid pose clock')
            yield key,contact,bp.fm.df.sequence(z)


def run():
    fit=read(bp.OUT/'fit.json')
    plan=read(bp.OUT/'plan.json')
    if (fit['plan']!=sha256(bp.OUT/'plan.json') or plan['code']!=sha256(bp.__file__)
        or plan['features']!=sha256(bp.fm.df.__file__) or plan['policy']!=sha256(d.dm.__file__)
        or plan['labels']!=sha256(bp.fm.sup.inp.iv.DATA/'labels.xls')
        or plan['sources']!=sha256(bp.fm.sup.inp.UT/'hashes.json')
        or plan['memory']!=sha256(bp.fm.__file__) or plan['supervision']!=sha256(bp.fm.sup.__file__)):
        raise ValueError('Fit drift')
    write_json(OUT/'plan.json',dict(script=sha256(__file__),fit=sha256(bp.OUT/'fit.json'),
                                   reference=sha256(REF),controls=sha256(CONTROL)))
    model=bp.Density(bp.fm.sup.prepare())
    events=read(REF)
    bank={}
    stats={}
    for key,contact,frames in inputs(events):
        trace=bp.stream(frames,model)
        bank[key]={mode:d.dm.emit(trace,mode,fit['levels'][mode]) for mode in bp.MODES}
        if contact is not None:
            window=[v for t,v in trace if 1<=round(contact-t,6)<=3]
            stats[key]={mode:max((v[mode][0] for v in window),default=0.) for mode in bp.MODES}
    for e in events:
        e.update(bank[e['key']])
    scores=mr.evaluate(events,['V1','motion_only_guard',*bp.MODES])
    write_json(OUT/'results.json',dict(scores=scores,peaks=stats,warnings=bank))
    for s in scores:
        print(s)
    print('Available',sum(v['balanced']>0 for v in stats.values()),'of',len(stats))


if __name__=='__main__':
    run()
