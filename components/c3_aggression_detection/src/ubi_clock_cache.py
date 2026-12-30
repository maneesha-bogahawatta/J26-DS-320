"""Training-only, paired recording prefixes for the VA30 timing intervention."""
import io
from pathlib import Path
import numpy as np
import cv2
from src import va30_alignment as a, uca_video_cache as v
from src.lock_splits import load_locked
from src.foundation_io import sha256,write_csv,write_new,write_json

OUT=Path('outputs/ubi_clock_trial')
LOCK=Path('data/foundation/v1/ubi_locked.csv')


def roster():
    locked={r['video_id']:r for r in load_locked(LOCK) if r['split']=='train'}
    for name in ('events.json','corrections.json'):
        if sha256(a.OUT/name)!=a.HASHES[name]:
            raise ValueError('Metadata drift')
    events=a.read(a.OUT/'events.json')['videos']
    result=[]
    for fix in a.read(a.OUT/'corrections.json')['corrections']:
        vid=fix['video_id']
        k=vid[4:].lower()
        if not vid.startswith('ubi/') or k not in locked or fix['event_index']!=0:
            continue
        r=locked[k]
        verdict=fix['verdict']
        if verdict not in ('keep','earlier','later'):
            continue
        original=float(a.json.loads(r['intervals'])[0][0])
        corrected=fix['corrected_onset_sec']
        if (abs(original-fix['original_onset_sec'])>.001 or corrected!=events[vid]['segments'][0][0]
            or fix['additional_violence_spans'] or abs(float(r['duration_s'])-events[vid]['duration_sec'])>.1):
            raise ValueError('Unresolved timing '+k)
        if min(original,corrected)<3:
            continue
        path=Path(r['video'])
        cap=cv2.VideoCapture(str(path))
        fps,n=cap.get(5),int(cap.get(7))
        cap.release()
        labels=Path(r['source_annotation']).read_text(encoding='utf-8-sig').splitlines()
        if (sha256(path)!=r['content_sha256'] or not 8<=fps<=120 or len(labels)!=n
            or abs(labels.index('1')/fps-original)>.0001 or max(original,corrected)>=n/fps):
            raise ValueError('Source timing '+k)
        result.append(dict(key=k,video=str(path),digest=r['content_sha256'],group=r['leakage_group'],
            annotation=sha256(r['source_annotation']),fps=fps,original=original,corrected=corrected,verdict=verdict))
    if len(result)!=7 or len({r['group'] for r in result})!=7:
        raise ValueError('Group drift')
    return sorted(result,key=lambda r:r['key'])


def run():
    cv2.setNumThreads(1)
    rows=roster()
    write_json(OUT/'plan.json',dict(code=sha256(__file__),locked=sha256(LOCK),rows=rows,
        corrections=a.HASHES['corrections.json'],encoder=v.sf.HASHES['vision'],label='proxy'))
    cfg=a.read(v.sf.WEIGHTS/'preprocessor_config.json')
    mean,std=[np.array(cfg['image_'+k],dtype=np.float32) for k in ('mean','std')]
    model=v.sf.session('vision')
    hashes={}
    for r in rows:
        k=r['key']
        fps=r['fps']
        end=max(r['original'],r['corrected'])
        ids=np.arange(0,int(np.ceil(end*fps)),round(.4*fps))
        ids=ids[ids/fps<end]
        path=OUT/(k+'.npz')
        if not path.exists():
            x,segments=[],[]
            guard=v.SceneChangeGuard()
            for j,im in v.iv.frames(r['video'],ids):
                if j!=ids[len(x)]:
                    raise ValueError('Clock mismatch')
                guard.update(im)
                segments.append(guard.cuts)
                x.append(v.actor_teacher.encode(im,model,mean,std))
            buf=io.BytesIO()
            np.savez(buf,x=np.stack(x),segment=segments,ids=ids,digest=r['digest'],encoder=v.sf.HASHES['vision'])
            write_new(path,buf.getvalue())
        with np.load(path) as z:
            if (str(z['digest'])!=r['digest'] or not np.array_equal(z['ids'],ids) or
                str(z['encoder'])!=v.sf.HASHES['vision'] or z['x'].shape!=(len(ids),512) or
                not np.isfinite(z['x']).all()):
                raise ValueError('Cache mismatch')
        hashes[k]=sha256(path)
        print(k,len(ids),flush=True)
    write_json(OUT/'hashes.json',hashes)


if __name__=='__main__':
    run()
