"""Causal motion corroboration, without boxes or skeletons in the motion sensor."""
import cv2
import numpy as np
from src import entry_memory as em, local_flow as flow
from src.auto_annotate_precursors_v4 import SceneChangeGuard
from src.foundation_io import write_json, write_csv, sha256

read = em.tr.read
ROOT = em.tr.ind.ROOT / 'burst_full'
METHODS = ('either_burst', 'transition_burst', 'transition_rise', 'transition_double')


def motion(old, now):
    # Estimate the dominant affine motion directly from all tracked points.
    pts = flow.points(now, old)
    if pts is None:
        return None
    p, q = pts
    residual = flow.subtract_camera(p, q, np.ones(len(q), dtype=bool))
    if residual is None:
        return None
    magnitude = np.linalg.norm(residual, axis=1)
    # Fraction of the image grid containing coherent local motion.
    cell = (p[:,0]//22 + 16*(p[:,1]//22)).astype(int)
    return int((np.bincount(cell[magnitude>1.5])>=2).sum())


def evidence(series):
    if len(series)<16:
        return {}
    earlier = [v for v in series[:-8] if v is not None]
    recent = [v for v in series[-8:] if v is not None]
    if len(earlier)<8 or len(recent)<4:
        return {}
    center = float(np.median(earlier))
    scatter = float(np.median(np.abs(np.array(earlier)-center)))
    peak = float(np.median(sorted(recent)[-3:]))
    return dict(peak=peak,center=center,mad=scatter,burst=peak>center+3*max(1.,1.4826*scatter),
                rise=peak>center, double=peak>2*max(1.,center))


def decision(series, is_transition):
    s = evidence(series)
    if not s:
        return []
    flags = ['either_burst'] if s['burst'] else []
    if is_transition:
        flags.extend('transition_'+k for k in ('burst','rise','double') if s[k])
    return flags


def extract(video,digest,start,times):
    if not times:
        return {}
    if sha256(video)!=digest:
        raise ValueError('Source changed')
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if not np.isfinite(fps) or fps<8:
        raise ValueError('Invalid fps')
    ids = {t:em.tr.ind.extra.sf.frame_numbers([t-j/8 for j in range(40,-1,-1)
                                               if t-j/8>=start],fps) for t in times}
    images = {i:flow.gray(x) for i,x in em.tr.ind.ec.view.frames(video,np.unique(np.concatenate(list(ids.values()))))}
    result = {}
    for t,idx in ids.items():
        guard = SceneChangeGuard()
        history = []
        last = None
        for i in idx:
            now = images[i]
            guard.update(cv2.cvtColor(now,cv2.COLOR_GRAY2BGR))
            if last is not None:
                if segment != guard.cuts:
                    history = []
                else:
                    history.append(motion(last,now))
            last,segment = now,guard.cuts
        result[t] = history
    return result


def evaluate(r, meta):
    times = sorted(set(r['V1']+r['actor']))
    transitions = {e['t'] for e in r['events']}
    traces = extract(meta['video'],meta['digest'],meta['start'],times)
    alerts = {m:[] for m in METHODS}
    info = []
    for t in times:
        for m in decision(traces[t], t in transitions):
            if not alerts[m] or t-alerts[m][-1]>=5.-1e-9:
                alerts[m].append(t)
        info.append(dict(t=t,transition=t in transitions,series=traces[t],stats=evidence(traces[t])))
    return dict(**alerts,info=info)


def run():
    cv2.setNumThreads(1)
    src = em.OUT/'events.json'
    extra = em.OUT/'controls.json'
    write_json(ROOT/'plan.json',dict(code=sha256(__file__), inputs=[sha256(src),sha256(extra)],
        primary='transition_burst', alternatives=METHODS, no_fit=True, explored_sources=True))
    records = read(src)
    sources = {r['key']:r for r in read(em.tr.ind.extra.sf.ROOT/'frames.json')}
    sources.update({r['key']:r for r in read(em.tr.ind.extra.OUT/'protocol.json')['inputs']})
    groups = read(em.tr.ind.ec.ctl.ROOT/'plan.json')['stages']+[read(em.OUT/'control_plan.json')['rows']]
    for group in groups:
        for r in group:
            sources[r['video_id']] = dict(start=0.,video=r['video'],digest=r['content_sha256'])
    for r in read(extra)['records']:
        records.append(dict(**r,cohort='actor_only',V1=[],contact=None))
    assert all(r['key'] in sources for r in records)
    for r in records:
        path = ROOT/'motion'/(r['key']+'.json')
        if not path.exists():
            write_json(path,evaluate(r,sources[r['key']]))
        r.update(read(path))
    if len({r['key'] for r in records})!=113:
        raise ValueError('Roster')
    pos = [r for r in records if r['cohort']=='fight']
    neg = [r for r in records if r['cohort'] in ('main','extra','fresh')]
    if len(pos)!=26 or len(neg)!=68:
        raise ValueError('Unpaired')
    report = []
    for m in ('V1','reference','turnover')+METHODS:
        leads = [r['contact']-r[m][0] for r in pos if r[m]]
        hits = sum(1<=v<=3 for v in leads)
        n = sum(len(r[m]) for r in neg)
        report.append(dict(mode=m,hits=hits,recall=hits/26,early=sum(v>3 for v in leads),
            silent=26-len(leads),delay200=sum(1.2<=v<=3.2 for v in leads),false=n,
            rate=n*3600/sum(r['seconds'] for r in neg),
            additional_actor_only=sum(len(r[m]) for r in records if r['cohort']=='actor_only') if m in METHODS else None))
    write_json(ROOT/'records.json',records)
    write_csv(ROOT/'summary.csv',report)
    print((ROOT/'summary.csv').read_text())


if __name__=='__main__':
    run()
