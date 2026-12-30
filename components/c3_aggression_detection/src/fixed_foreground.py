"""Fixed-camera dense association and foreground-only ablation. Same frozen UT memory."""
import cv2
import json
import numpy as np
from pathlib import Path
from xml.etree import ElementTree as ET
from src import fixed_pair_memory as m
from src.foundation_io import sha256,write_json

OUT=Path('outputs/fixed_foreground_v1')


class Foreground:
    def __init__(self):
        self.bg=cv2.createBackgroundSubtractorMOG2(history=125,varThreshold=24,detectShadows=True)
        self.n=0

    def step(self,frame):
        mask=(self.bg.apply(frame)==255).astype('uint8')
        self.n+=1
        if self.n<=25:
            return []
        mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((2,2),np.uint8))
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((7,5),np.uint8))
        stats=cv2.connectedComponentsWithStats(mask)[2][1:]
        return [[x,y,x+w,y+h] for x,y,w,h,area in stats if
                area>=70 and h>=12 and .16<=w/h<=1.65 and area>=.15*w*h and h<.85*frame.shape[0]]


def dense(samples):
    # Associate at native cache cadence. Keep velocity lags at UT's 400 ms.
    history=[]
    for j,f in enumerate(m.tracked(samples)):
        if j%6:
            continue
        now={i:m.df.geo.people([box])[0] for i,box in f['boxes'].items()}
        for pair in f['pairs']:
            a,b=pair
            past=[(f['t']-t,p[a],p[b]) for t,p in history if a in p and b in p]
            # Short histories without one full UT interval must abstain.
            f['pairs'][pair]=(m.df.features(now[a],now[b],f['boxes'][a],f['boxes'][b],past),len(past))
        history=(history+[(f['t'],now)])[-4:]
        yield f


def samples(scene,z,gt):
    path=m.BASE/'raw'/(scene['scenario']+'.mpg')
    if sha256(path)!=scene['video_sha256']:
        raise ValueError('Video changed')
    cap=cv2.VideoCapture(str(path))
    fg=Foreground()
    out={k:[] for k in ('publisher','yolo','motion')}
    n=-1
    try:
        for j,idx in enumerate(z['frame_index']):
            t=int(idx)/scene['fps']
            if t>=scene.get('fight_state_onset_s',float('inf')):
                break
            while n<idx:
                ok,frame=cap.read()
                if not ok:
                    raise ValueError('Missing frame')
                n+=1
                boxes=fg.step(frame)
            a,b=z['frame_offsets'][j:j+2]
            seg=int(z['segment_id'][j])
            out['publisher'].append((t,seg,sorted(gt[n].values())))
            out['yolo'].append((t,seg,z['boxes'][a:b]))
            out['motion'].append((t,seg,boxes))
    finally:
        cap.release()
    return out


def run():
    cv2.setNumThreads(1)
    plan=json.loads((m.OUT/'plan.json').read_text())
    if plan['script']!=sha256(m.__file__) or plan['cache']!=sha256(m.CACHE):
        raise ValueError('Reference changed')
    write_json(OUT/'plan.json',dict(reference=plan,script=sha256(__file__)))
    model=m.Memory(m.sup.prepare())
    result={}
    for item in json.loads(m.CACHE.read_text())['scenes']:
        name=item['scenario']
        scene=next(s for s in json.loads((m.BASE/'audit.json').read_text())['scenes'] if s['scenario']==name)
        xml=m.BASE/'raw'/m.XML[name]
        cache=Path(item['cache_path'])
        if sha256(xml)!=scene['xml_sha256'] or sha256(cache)!=item['cache_sha256']:
            raise ValueError('Source changed')
        gt={int(f.get('number')):m.published(f) for f in ET.parse(xml).getroot().findall('frame')}
        z,_=m.audit.load_cache(cache)
        banks=samples(scene,z,gt)
        traces={k:m.forecast(dense(v),model) for k,v in banks.items()}
        end=scene.get('fight_state_onset_s')
        ids=m.audit.published_fighters(xml)[1] if end is not None else []
        result[name]={k:m.assess(v,end,gt,ids,scene['fps']) for k,v in traces.items()}
        write_json(OUT/(name+'.json'),traces)
        print(name,[(k,r.get('target_ticks'),r.get('target_peak'),r['peak'],r['status']) for k,r in result[name].items()])
    write_json(OUT/'report.json',result)


if __name__=='__main__':
    run()
