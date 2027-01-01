"""Assess the independent actor-change branch on the frozen 12 V1 control recordings."""
from pathlib import Path
import cv2
import numpy as np
import torch
from src import approach_extra as extra, entry_challenge as ec
from src.foundation_io import sha256,write_json
ROOT=Path('outputs/entry_20261223')
read=ec.read


def run():
    sf=extra.sf
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    ck=extra.mc.DEST/'fold0.pt'
    state=torch.load(ck,map_location='cpu',weights_only=True)
    roster=ec.ctl.ROOT/'plan.json'
    groups=read(roster)['stages']
    ids={r['video_id'] for group in groups for r in group}
    if len(ids)!=12 or ids&set(state['refs']['train']+state['dev']):
        raise ValueError('Overlapping roster')
    write_json(ROOT/'actor_protocol.json',dict(script=sha256(__file__),model=sha256(ck),roster=sha256(roster),
         fold=0,primary='V1 and actor change proposals confirmed by a visible transition from zero to one or one to two',
         secondary=['zero to one only','visibility rise','V1 alone','actor alone'],tuning=False))
    cfg=read(sf.WEIGHTS/'preprocessor_config.json')
    mean,std=[np.array(cfg['image_'+k],dtype=np.float32) for k in ['mean','std']]
    vision=sf.session('vision')
    results=[]
    for stage,group in enumerate(groups):
        cs=read(ec.ctl.ROOT/str(stage)/'inputs/benchmark.json')['contexts']
        for c,r in zip(cs,group,strict=True):
            k=c['video_id']
            if k!=r['video_id'] or sha256(c['video'])!=r['content_sha256']:
                raise ValueError('Drift')
            times=[v['t_s'] for v in c['records']]
            p=ROOT/(k+'.npz')
            if not p.exists():
                x,idx,fps=sf.extract(dict(key=k,video=c['video'],digest=r['content_sha256'],times=times),vision,mean,std)
                with p.with_suffix('.tmp').open('wb') as f:
                    np.savez(f,x=x,indices=idx,digest=r['content_sha256'])
                p.with_suffix('.tmp').replace(p)
            with np.load(p,allow_pickle=False) as z:
                if str(z['digest'])!=r['content_sha256'] or not np.array_equal(z['indices'],[v['source_frame_number'] for v in c['records']]):
                    raise ValueError('Alignment')
                monitor=extra.am.Monitor(state)
                warnings=[t for t,x in zip(times,torch.from_numpy(z['x']),strict=True) if monitor.update(t,x)['warning']]
            results.append(dict(key=k,actor=warnings,features=sha256(p)))
            print(k,len(times),flush=True)
    write_json(ROOT/'actor.json',results)


if __name__=='__main__':
    run()
