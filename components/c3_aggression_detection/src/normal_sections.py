"""Expand training-only normal coverage without touching held recordings."""
import io
import cv2
import torch
import numpy as np
from pathlib import Path
from src import phase_controls as pc
from src.foundation_io import sha256,write_new,write_json

OUT=Path('outputs/normal_sections_20261225')
sf=pc.cp.vm.am.sf


def sections(start,end,duration):
    # Uniform temporal strata. Never join context across section boundaries.
    options=[]
    for a,b in [(0,start),(end,duration)]:
        if b-a>=8:
            options.extend([(u,u+8) for u in range(int(a),int(b)-7,8)])
        elif b-a>=4:
            options.append((a,b))
    if len(options)<=8:
        return options
    return [options[i] for i in np.linspace(0,len(options)-1,8).round().astype(int)]


def plan():
    rows=[r for r in pc.read(sf.ROOT/'frames.json') if r['role']=='train']
    lock=pc.cp.vm.mon.ec.ctl.cpu.p
    locked={r['video_id']:r for r in lock.load_locked(lock.LOCKED)}
    controls=pc.read(pc.OUT/'plan.json')['rows']
    banned={r['digest'] for r in controls}
    groups={locked[r['key']]['leakage_group'] for r in controls if r['key'] in locked}
    fits=[set(pc.states(i)[1]['train']) for i in range(5)]
    result=[]
    for r in rows:
        k=r['key']
        l=locked[k]
        if (not k.startswith('n_') or r['label']['contact_s'] is not None or l['split']!='train'
                or l['leakage_group'] in groups or r['digest'] in banned or not all(k in ids for ids in fits)
                or l['content_sha256']!=r['digest'] or sha256(r['video'])!=r['digest']):
            raise ValueError('Training provenance '+k)
        cap=cv2.VideoCapture(r['video'])
        fps=cap.get(5)
        duration=cap.get(7)/fps
        cap.release()
        result.append(dict(key=k,video=r['video'],digest=r['digest'],duration=duration,
                           original=[r['start'],r['end']],windows=sections(r['start'],r['end'],duration)))
    if len({r['digest'] for r in result})!=23:
        raise ValueError('Unexpected sources')
    return result


def run():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    rows=plan()
    write_json(OUT/'plan.json',dict(rows=rows,encoder=sf.HASHES['vision'],code=sha256(__file__)))
    print(len(rows),sum(len(r['windows']) for r in rows),flush=True)
    encoder,mean,std=pc.vision()
    receipt={}
    for r in rows:
        k=r['key']
        path=OUT/(k+'.npz')
        if not path.exists():
            data={}
            for i,(a,b) in enumerate(r['windows']):
                times=[a+.4*j for j in range(int((b-a)*2.5))]
                z,ids,fps=sf.extract(dict(r,times=times),encoder,mean,std)
                if ids.min()/fps<a-1e-7 or ids.max()/fps>=b:
                    raise ValueError('Section drift')
                data[str(i)]=z
            stream=io.BytesIO()
            np.savez(stream,**data)
            write_new(path,stream.getvalue())
        receipt[k]=sha256(path)
        print(k,len(r['windows']),flush=True)
    write_json(OUT/'receipt.json',receipt)


if __name__=='__main__':
    run()
