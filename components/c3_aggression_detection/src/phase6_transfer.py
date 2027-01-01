"""Unpaced CPU service time and frozen UCF proxy replay. No operational alerts."""
import time
from collections import deque
import numpy as np
import cv2
import torch
from src import phase6_replay as replay, actor_teacher, ucf_prefix_compare as ucf
from src.foundation_io import sha256, write_json

fc, read = replay.trial.fc, replay.read
sf = fc.d.extra.sf


def stream(path, times, encoder, axes, heads):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(5)
    cap.release()
    ids = sf.frame_numbers(times, fps)
    lag = max(1, round(.125*fps))
    wanted = set(ids)
    past = {i-lag for i in ids[1:] if i-lag>=ids[0]}
    guard = fc.SceneChangeGuard()
    history = deque(maxlen=14)
    rows = []
    start = time.perf_counter()
    for index, frame in fc.view.frames(path, wanted|past):
        guard.update(cv2.resize(frame,(256,144),interpolation=cv2.INTER_AREA))
        if index not in wanted:
            continue
        t = times[len(rows)]
        if index/fps > t+1e-7:
            raise ValueError('Lookahead')
        x = actor_teacher.encode(frame,*encoder)
        history.append((torch.from_numpy(x),t,guard.cuts))
        xs, ts, scenes = zip(*history)
        item = (*replay.rank.features(torch.stack(xs),ts,scenes,axes),np.array(ts))
        values = {}
        for mode,head in heads.items():
            z = replay.margins(item,mode,head)[-1]
            values[mode] = float(z) if item[2][-1] else None
        end = time.perf_counter()
        rows.append(dict(t=t,ms=(end-start)*1000,**values))
        start = time.perf_counter()
    if len(rows)!=len(times):
        raise ValueError('Incomplete replay')
    return rows


def run(output=None):
    if output is None:
        output = replay.OUT/'transfer.json'
    if output.exists():
        raise FileExistsError('Use --output with a fresh filename to preserve earlier timings')
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    replay.validate()
    heads = {m:replay.model(0,m) for m in replay.MODES}
    axes = torch.load(fc.d.dt.OUT/'axes.pt',map_location='cpu',weights_only=True)
    cfg = read(sf.WEIGHTS/'preprocessor_config.json')
    encoder = (sf.session('vision'),*[np.array(cfg['image_'+k],dtype=np.float32) for k in ('mean','std')])
    sources = {r['digest'] for r in fc.sources().values()}
    reports = {name:{r['key']:r for r in read(ucf.OUT/name/'report.json')} for name in ('guard','v1')}
    out = []
    for k,path,digest,c,t in ucf.inventory():
        if digest in sources or max(t)>=c:
            raise ValueError('Invalid source')
        sources.add(digest)
        trace = stream(path,t,encoder,axes,heads)
        first = {m:next((r['t'] for r in trace if r[m] is not None and r[m]>0),None) for m in heads}
        for name, report in reports.items():
            if report[k]['digest']!=digest or report[k]['proxy']!=c:
                raise ValueError('Baseline drift')
            first[name]=report[k]['first']
        out.append(dict(key=k,digest=digest,proxy=c,first=first,trace=trace))
        print(k, len(trace),first,flush=True)
    if len(out)!=14:
        raise ValueError('Incomplete transfer')
    delay = [r['ms'] for s in out for r in s['trace']]
    stats = dict(ticks=len(delay), median=float(np.median(delay)), p95=float(np.percentile(delay,95)),
                 over400=sum(t>400 for t in delay),max_ms=max(delay))
    write_json(output,dict(rows=out,stats=stats,code=sha256(__file__),
               fold=0,model_hashes=[sha256(p/'fold0.json') for p in (replay.rel.BASE,replay.rel.OUT)]))
    print(stats)


if __name__=='__main__':
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path)
    run(parser.parse_args().output)
