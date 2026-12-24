"""Extract only missing streams, preserving the archived detection clock."""
import csv
import cv2
import numpy as np
from src import restart_challenge as rc, approach_inputs as det, field_cache as fc
from src.foundation_io import sha256,write_json
ROOT=rc.ROOT/'pose'
read=rc.read


def sources():
    sources=fc.sources()
    rows=[]
    for r in read(rc.ROOT/'plan.json')['rows']:
        with (rc.ROOT/'selective'/r['key']/'timeline.csv').open(encoding='utf-8-sig') as f:
            times=[float(x['t']) for x in csv.DictReader(f)]
        rows.append(dict(key=r['key'],video=r['video'],digest=r['digest'],times=times,end=r['duration']))
    fresh={r['key']:r for r in read(rc.v1.ref.u.ROOT/'results.json') if r['cohort']=='fresh'}
    for k,r in fresh.items():
        rows.append(dict(**sources[k],end=r['seconds']))
    if len(rows)!=22 or len({r['digest'] for r in rows})!=22:
        raise ValueError('Inputs')
    return rows


def run():
    rows=sources()
    write_json(ROOT/'plan.json',dict(rows=rows,weights=det.SHA,script=sha256(__file__),
              extractor=sha256(det.__file__),manual=False))
    cv2.setNumThreads(1)
    model=None
    hashes={}
    for r in rows:
        k=r['key']
        file=ROOT/(k+'.npz')
        if not file.exists():
            if model is None:
                model=det.detector()
            data=det.extract(r,model)
            temp=file.with_suffix('.part')
            with temp.open('wb') as f:
                np.savez(f,**data)
            temp.rename(file)
        with np.load(file,allow_pickle=False) as z:
            if str(z['digest'])!=r['digest'] or str(z['weights'])!=det.SHA or not np.array_equal(z['times'],r['times']):
                raise ValueError('Drift')
        hashes[k]=sha256(file)
        print(k,len(r['times']),flush=True)
    write_json(ROOT/'hashes.json',hashes)


if __name__=='__main__':
    run()
