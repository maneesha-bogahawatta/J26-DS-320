"""Bounded pre-caption video prefixes with explicit provenance and no test footage."""
import io
import json
import math
import numpy as np
import cv2
from src import uca_video_fetch as fetch, caption_bridge as cb, semantic_frames as sf
from src import actor_teacher, interaction_views as iv
from src.auto_annotate_precursors_v4 import SceneChangeGuard
from src.foundation_io import sha256,write_new,write_json

OUT=fetch.OUT/'features'


def schedule(boundary,fps):
    if not (math.isfinite(boundary) and boundary>=3 and 8<=fps<=120):
        raise ValueError('Invalid clock')
    step=round(.4*fps)
    ids=np.arange(0,math.ceil(boundary*fps),step,dtype=np.int64)
    return ids[(ids/fps<boundary)&(ids/fps>=boundary-12)]


def collect():
    manifest=json.loads((fetch.OUT/'manifest.json').read_text())
    if manifest['rows']!=fetch.sources() or manifest['captions']!=sha256(fetch.CAPTIONS):
        raise ValueError('Source drift')
    data=json.loads(cb.SOURCE.read_text())
    if sha256(cb.SOURCE)!=json.loads((cb.OUT/'axes.json').read_text())['uca']:
        raise ValueError('Captions drift')
    cv2.setNumThreads(1)
    cfg=json.loads((sf.WEIGHTS/'preprocessor_config.json').read_text())
    mean,std=[np.array(cfg['image_'+k],dtype=np.float32) for k in ('mean','std')]
    model=None
    hashes={}
    for r in manifest['rows']:
        k=r['source']
        receipt=fetch.ROOT/(k+'.json')
        if not receipt.exists():
            continue
        path=fetch.ROOT/(k+'.mp4')
        h=sha256(path)
        meta=json.loads(receipt.read_text())
        if h!=meta['sha256'] or meta['revision']!=fetch.REV or meta['remote']!=r['remote']:
            raise ValueError('Video drift')
        label=data[k]
        c=float(r['boundary'])
        if label['timestamps'][int(r['index'])]!=[float(r['start']),float(r['end'])] or float(r['end'])>c:
            raise ValueError('Misaligned caption')
        cap=cv2.VideoCapture(str(path))
        fps,n=cap.get(5),int(cap.get(7))
        cap.release()
        ids=schedule(c,fps)
        entry=dict(digest=h,fps=fps,duration=n/fps,caption_duration=label['duration'],boundary=c,
                   caption_index=int(r['index']),status='provisional_caption_proxy')
        if abs(n/fps-label['duration'])>.5 or c>=n/fps:
            entry['status']='excluded_duration'
        else:
            target=OUT/(k+'.npz')
            if not target.exists():
                if model is None:
                    model=sf.session('vision')
                guard=SceneChangeGuard()
                codes=[]
                cuts=[]
                for j,frame in iv.frames(path,ids):
                    if ids[len(codes)]!=j or j/fps>=c:
                        raise ValueError('Future sample')
                    guard.update(frame)
                    cuts.append(guard.cuts)
                    codes.append(actor_teacher.encode(frame,model,mean,std))
                buf=io.BytesIO()
                np.savez(buf,x=np.stack(codes),ids=ids,segment=cuts,digest=h,encoder=sf.HASHES['vision'])
                write_new(target,buf.getvalue())
                print(k,len(codes),flush=True)
            with np.load(target) as z:
                if (str(z['digest'])!=h or str(z['encoder'])!=sf.HASHES['vision'] or not np.array_equal(ids,z['ids'])
                    or z['x'].shape!=(len(ids),512) or not np.isfinite(z['x']).all()):
                    raise ValueError('Cache drift')
            entry['hash']=sha256(target)
        write_json(OUT/(k+'.json'),entry)
        hashes[k]=entry
    print('Checked',len(hashes),'eligible',sum('hash' in v for v in hashes.values()),flush=True)
    if len(hashes)==len(manifest['rows']):
        write_json(OUT/'index.json',dict(rows=hashes,code=sha256(__file__),manifest=sha256(fetch.OUT/'manifest.json')))


if __name__=='__main__':
    collect()
