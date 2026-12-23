"""Additional negative exposure on the three fixed, source-separated 80 s UBI recordings."""
import cv2
import torch
import numpy as np
from src import field_trial as trial
from src.foundation_io import sha256,write_json

fc=trial.fc
d=trial.d
ROOT=fc.ROOT/'additional'


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    src=d.OUT/'controls80/plan.json'
    rows=d.read(src)['rows']
    prior=d.read(fc.ROOT/'plan.json')['sources']
    if (len(rows)!=3 or len({r['group'] for r in rows})!=3 or
        any(r['video_id'] in prior or r['content_sha256'] in prior.values() for r in rows)):
        raise ValueError('Source overlap')
    write_json(ROOT/'plan.json',dict(source=sha256(src),code=sha256(__file__),
               cache=sha256(fc.__file__),fold=0,fit=False,weak=True))
    motion=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
    samples=[]
    for r in rows:
        k=r['video_id']
        times=np.arange(0.,r['duration'],.4).tolist()
        p=ROOT/(k+'.npz')
        if not p.exists():
            z=fc.extract(dict(video=r['video'],digest=r['content_sha256'],times=times),motion)
            with p.with_suffix('.tmp').open('wb') as f:
                np.savez_compressed(f,**z,digest=r['content_sha256'])
            p.with_suffix('.tmp').replace(p)
        with np.load(p,allow_pickle=False) as z:
            if str(z['digest'])!=r['content_sha256'] or not np.array_equal(z['idx'],d.extra.sf.frame_numbers(times,float(z['fps']))):
                raise ValueError(k)
            samples.append((k,(z['idx']/z['fps']).tolist(),[torch.from_numpy(z[a]) for a in ('v','valid','segment')]))
    if not (trial.ROOT/'fold0.pt').exists():
        print('Motion fields cached. Score after fitting.')
        return
    state=torch.load(trial.ROOT/'fold0.pt',weights_only=True)
    details=[]
    for k,times,tensors in samples:
        if k in state['train']+state['dev']:
            raise ValueError('Overlap')
        entry=dict(key=k)
        for mode in trial.MODES:
            x,ok=trial.descriptors(*tensors,mode)
            m=state['models'][mode]
            vals=d.score(x[ok],m)
            entry[mode]=d.alarms(np.array(times)[ok.numpy()].tolist(),vals.tolist(),m['level'])
            entry['valid']=int(ok.sum())
        details.append(entry)
    write_json(ROOT/'results.json',dict(rows=details,seconds=sum(r['duration'] for r in rows)))
    print(details)


if __name__=='__main__':
    run()
