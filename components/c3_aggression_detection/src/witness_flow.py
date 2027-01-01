"""Pre-event UCF and complete long-control flows, original player clocks."""
from pathlib import Path
import io
import cv2
import numpy as np
from src import ucf_prefix_compare as u, long_motion_controls as lc, field_cache as fc
from src.foundation_io import write_json,write_new,sha256,read_csv

OUT=Path('outputs/witness_flow_v1')
read=u.read


def roster():
    for k,path,digest,end,times in u.inventory():
        yield dict(key=k,video=str(path),digest=digest,contact=end,times=times)
    meta=read(lc.OUT/'plan.json')
    if meta['fold']!=0 or meta['code']!=sha256(lc.__file__):
        raise ValueError('Control plan')
    lock=lc.fast.d.mem.tr.ind.ec.ctl.cpu.p
    labels={r['video_id']:r for r in lock.load_locked(lock.LOCKED)}
    known=fc.sources()
    groups={labels[k]['leakage_group'] for k in known if k in labels}
    for r in meta['rows']:
        k=r['video_id']
        ref=labels[k]
        path=lc.OUT/(k+'.csv')
        if (ref['split']!='val' or k in known or ref['leakage_group'] in groups or not k.startswith('n_')
            or r['content_sha256']!=ref['content_sha256'] or r['onset'] is not None or
            read(path.with_suffix('.json'))['trace']!=sha256(path)):
            raise ValueError('Wrong controls')
        groups.add(ref['leakage_group'])
        times=[float(v['t']) for v in read_csv(path)]
        if len(times)!=r['ticks'] or times[-1]>=r['duration']:
            raise ValueError('Control length')
        yield dict(key=k,video=r['video'],digest=r['content_sha256'],contact=None,times=times,seconds=r['duration'])


def run():
    cv2.setNumThreads(1)
    rows=list(roster())
    if len(rows)!=24 or len({r['digest'] for r in rows})!=24:
        raise ValueError('Roster')
    write_json(OUT/'plan.json',dict(script=sha256(__file__),flow=sha256(fc.__file__),rows=rows))
    hashes={}
    for r in rows:
        k=r['key']
        path=OUT/(k+'.npz')
        if not path.exists():
            z=fc.extract(r,cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST))
            buf=io.BytesIO()
            np.savez_compressed(buf,**z,digest=r['digest'])
            write_new(path,buf.getvalue())
        with np.load(path) as cache:
            if (str(cache['digest'])!=r['digest'] or len(cache['v'])!=len(r['times']) or
                not np.array_equal(cache['idx'],fc.d.extra.sf.frame_numbers(r['times'],float(cache['fps'])))):
                raise ValueError('Cache mismatch')
        hashes[k]=sha256(path)
        print(k,len(r['times']),flush=True)
    write_json(OUT/'hashes.json',hashes)


if __name__=='__main__':
    run()
