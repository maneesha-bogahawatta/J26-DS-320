"""Frozen CLIP-only stress test on additional short UBI validation controls."""
import numpy as np
import torch
from src.entry_memory import Memory, OUT, tr, sha256, write_json, MODES

def run():
    ind = tr.ind
    ctl = ind.ec.ctl
    sf = ind.extra.sf
    torch.set_num_threads(1)
    tr.cv2.setNumThreads(1)
    ck = ind.extra.mc.DEST/'fold0.pt'
    state = torch.load(ck, map_location='cpu', weights_only=True)
    old = [v for g in tr.read(ctl.ROOT/'plan.json')['stages'] for v in g]
    rows = [r for r in ctl.available() if r['duration'] in (32.,48.)]
    for field in ('group','content_sha256','video_id'):
        if len(set(r[field] for r in old+rows)) != 31:
            raise ValueError('Source overlap')
    if set(r['video_id'] for r in rows)&set(state['refs']['train']+state['dev']):
        raise ValueError('Model overlap')
    write_json(OUT/'control_plan.json',dict(rows=rows, head=sha256(ck), code=sha256(__file__),
              gate=sha256(tr.ind.ROOT.parents[1]/'src/entry_memory.py'), branch='actor only'))
    cfg = tr.read(sf.WEIGHTS/'preprocessor_config.json')
    mean,std = [np.array(cfg['image_'+k],dtype=np.float32) for k in ('mean','std')]
    vision = sf.session('vision')
    detector = None
    results = []
    for r in rows:
        k = r['video_id']
        times = np.arange(0,r['duration'],.4).tolist()
        path = OUT/(k+'.npz')
        if sha256(r['video'])!=r['content_sha256']:
            raise ValueError(k)
        if not path.exists():
            x,idx,fps = sf.extract(dict(key=k,video=r['video'],digest=r['content_sha256'],times=times),
                                   vision,mean,std)
            with path.with_suffix('.tmp').open('wb') as f:
                np.savez(f,x=x,idx=idx,fps=fps)
            path.with_suffix('.tmp').replace(path)
        with np.load(path,allow_pickle=False) as z:
            monitor = ind.extra.am.Monitor(state)
            records = [dict(t_s=float(n/z['fps']),source_frame_number=int(n)) for n in z['idx']]
            if len(records)!=len(times):
                raise ValueError('Missing samples')
            proposals = [v['t_s'] for v,x in zip(records,torch.from_numpy(z['x']),strict=True)
                         if monitor.update(v['t_s'],x)['warning']]
        events = []
        if proposals:
            if detector is None:
                detector = ind.ec.det.detector()
            gate = Memory()
            seen = set()
            for t,c,boxes,_ in tr.fresh(dict(**r,records=records),proposals,detector):
                seen.add(t)
                event = gate.step(t,c,boxes,False,t in proposals)
                if event:
                    events.append(event)
            if not set(proposals)<=seen:
                raise ValueError(k)
        results.append(dict(key=k, seconds=r['duration'], actor=proposals, events=events, digest=sha256(path)))
        print(k,len(proposals),flush=True)
    counts = {m:sum(m in e['fired'] for r in results for e in r['events']) for m in MODES}
    counts['actor'] = sum(len(r['actor']) for r in results)
    duration = sum(r['seconds'] for r in results)
    write_json(OUT/'controls.json',dict(seconds=duration,counts=counts,records=results))
    print(duration,counts)

if __name__ == '__main__':
    run()
