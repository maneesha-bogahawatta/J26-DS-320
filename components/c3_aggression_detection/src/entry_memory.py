"""Replay spatial recurrence and persistence gates without access to contact times."""
from collections import deque
import numpy as np
from src import entry_transition as tr
from src.foundation_io import write_csv, write_json, sha256

OUT = tr.ind.ROOT / 'turnover'
MODES = ('reference', 'unseen', 'persistent', 'memory', 'turnover')


def matches(box, pool):
    if not len(pool):
        return False
    a = np.maximum(pool[:, :2], box[:2])
    b = np.minimum(pool[:, 2:4], box[2:4])
    inter = np.prod(np.maximum(0, b-a), axis=1)
    union = np.prod(pool[:, 2:4]-pool[:, :2], axis=1) + np.prod(box[2:4]-box[:2]) - inter
    return bool(np.any((union > 0) & (inter >= .3 * union)))


def common_boxes(previous, current):
    """Maximum one-to-one spatial matches by augmenting paths."""
    edges = [np.flatnonzero([matches(a,b[None,:]) for b in previous]) for a in current]
    owner = {}

    def assign(i, visited):
        for j in edges[i]:
            if j in visited:
                continue
            visited.add(j)
            if j not in owner or assign(owner[j], visited):
                owner[j] = i
                return True
        return False

    return sum(assign(i, set()) for i in range(len(current)))


class Memory:
    def __init__(self):
        self.frames = deque()
        self.last = dict.fromkeys(MODES, -np.inf)

    def step(self, t, scene, boxes, v1, actor):
        if self.frames:
            prev, segment, _ = self.frames[-1]
            if t <= prev:
                raise ValueError('Clock regression')
            if t-prev > .65 or segment != scene:
                self.frames.clear()
        while self.frames and t-self.frames[0][0] > 5:
            self.frames.popleft()
        self.frames.append((t, scene, boxes[:, :5].copy()))
        if not (v1 or actor) or len(self.frames) < 4:
            return {}
        frames = [f[2] for f in self.frames]
        base = np.median([min(2, len(f)) for f in frames[:-2]])
        previous, current = frames[-2:]
        if base not in (0, 1) or max(len(previous), len(current)) <= base:
            return {}
        history = np.concatenate(frames[:-2])
        novel = [b for b in np.concatenate(frames[-2:]) if not matches(b, history)]
        repeat = [b for b in current if matches(b, previous)]
        sustained = any(not matches(b, history) for b in repeat)
        common = common_boxes(previous, current)
        turnover = bool(novel) and 2*common < max(len(previous),len(current))
        checks = dict(reference=True, turnover=turnover, unseen=bool(novel), persistent=bool(repeat) and
                      min(len(previous), len(current)) > base, memory=sustained)
        fired = []
        for m, ok in checks.items():
            if ok and t-self.last[m] >= 5-1e-9:
                self.last[m] = t
                fired.append(m)
        return dict(t=t, fired=fired, before=int(base), recent=[len(previous), len(current)],
                    novel=len(novel), repeated=len(repeat), common=common, sustained=sustained, v1=v1, actor=actor)


def run():
    tr.cv2.setNumThreads(1)
    src = tr.OUT / 'results.json'
    records = tr.read(src)['records']
    write_json(OUT/'turnover.json', dict(source=sha256(src), code=sha256(__file__),
                                    primary='memory', posthoc='turnover', iou=.3, seconds=5, exploratory=True))
    _, extra = tr.dr.rp.streams()
    contexts = {c['video_id']:c for i in range(3) for c in
                tr.read(tr.ind.ec.ctl.ROOT/str(i)/'inputs/benchmark.json')['contexts']}
    model = None
    for r in records:
        k = r['key']
        times = r['V1']+r['actor']
        obs = []
        if times and k in contexts:
            if model is None:
                model = tr.ind.ec.det.detector()
            obs = tr.fresh(contexts[k], times, model)
        elif times:
            obs = tr.cached(k, extra)
        gate = Memory()
        events = []
        seen = set()
        for t, scene, boxes, _ in obs:
            seen.add(t)
            event = gate.step(t, scene, boxes, t in r['V1'], t in r['actor'])
            if event:
                events.append(event)
        r['events'] = events
        for m in MODES:
            r[m] = [e['t'] for e in events if m in e['fired']]
        if not set(times)<=seen or r['reference'] != r['transition']:
            raise ValueError('Replay mismatch '+k)
    pos = [r for r in records if r['cohort']=='fight']
    neg = [r for r in records if r['cohort']!='fight']
    if len(pos)!=26 or len(neg)!=68 or len(set(r['key'] for r in records))!=94:
        raise ValueError('Roster changed')
    summary = []
    for m in ('V1',)+MODES:
        leads = [r['contact']-r[m][0] for r in pos if r[m]]
        hit = sum(1<=v<=3 for v in leads)
        n = sum(len(r[m]) for r in neg)
        summary.append(dict(method=m, hits=hit, recall=hit/len(pos), alarms=n,
                            per_hour=n*3600/sum(r['seconds'] for r in neg),
                            fresh=sum(len(r[m]) for r in neg if r['cohort']=='fresh'),
                            premature=sum(v>3 for v in leads), silent=len(pos)-len(leads)))
    write_json(OUT/'events.json', records)
    write_csv(OUT/'summary.csv', summary)
    print((OUT/'summary.csv').read_text())


if __name__ == '__main__':
    run()
