"""Collect aligned optical flow and detections on the already frozen UCF evaluation grid."""
import cv2
import numpy as np
from src import ucf_fixed_transfer as transfer,field_cache as fc,approach_inputs as det
from src.foundation_io import sha256,write_json

ROOT=transfer.ROOT/'motion'
read=transfer.read


def main():
    cv2.setNumThreads(1)
    plan=transfer.ROOT/'plan.json'
    items=read(plan)['items']
    write_json(ROOT/'plan.json',dict(inputs=sha256(plan),code=sha256(__file__),
        flow=sha256(fc.__file__),detector=sha256(det.__file__),weights=det.SHA))
    engine=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
    model=None
    checks={}
    for r in items:
        k=r['key']
        old=read(transfer.ROOT/(k+'.json'))
        times=[row['t'] for row in old]
        source=dict(**r,times=times)
        path=ROOT/(k+'.npz')
        if not path.exists():
            if model is None:
                model=det.detector()
            pose=det.extract(source,model)
            flow=fc.extract(source,engine)
            if not np.array_equal(flow['idx'],pose['idx']):
                raise ValueError('Time mismatch')
            with path.with_suffix('.tmp').open('xb') as out:
                np.savez_compressed(out,**pose,v=flow['v'],valid=flow['valid'],flow_scene=flow['segment'])
            path.with_suffix('.tmp').rename(path)
        with np.load(path,allow_pickle=False) as z:
            if (str(z['digest'])!=r['digest'] or not np.array_equal(z['times'],times)
                    or not np.array_equal(np.diff(z['offsets']),[x['people'] for x in old])):
                raise ValueError('Replay mismatch '+k)
        checks[k]=sha256(path)
        print(k,len(times),flush=True)
    write_json(ROOT/'hashes.json',checks)


if __name__=='__main__':
    main()
