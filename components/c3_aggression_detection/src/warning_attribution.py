"""Retrospective intervention on the CLIP branch only. Never use these masks online."""
from pathlib import Path
from zipfile import ZipFile
import cv2
import numpy as np
import torch
from src import crowd_paced as paced,actor_teacher as teacher
from src.foundation_io import read_csv,sha256,write_csv,write_json

cp=paced.cp
vm=cp.vm
ROOT=paced.ROOT/'attribution'
MODES=('original','participant','shift')


def regions(persons,key,ids):
    boxes={}
    for t,x,y,w,h,kind,who in teacher.boxes.rows(persons,'annotation/'+key+'_ann.txt',7):
        if kind=='person' and who in ids:
            boxes.setdefault(int(t),[]).append((int(x),int(y),int(w),int(h)))
    return boxes


def masks(boxes):
    visible=[(x-140,y,w,h) for x,y,w,h in boxes
             if x<500 and x+w>140 and y<360 and y+h>0 and w>0 and h>0]
    return teacher.masks((360,360),visible)


class Branch:
    def __init__(self,player):
        self.model=cp.bm.Monitor(player.f,player.a)
        self.memory=cp.old.om.em.Memory()
        self.gate=cp.old.om.Gate()
        self.confirm=cp.cc.Confirm()
        self.first=None

    def step(self,t,segment,code,scene,boxes,ring):
        x=self.model.step(t,torch.from_numpy(code),segment)
        actor=x['actor_warning']
        entry=bool(self.memory.step(t,scene,boxes,False,actor))
        clean=vm.veto.accept(actor,ring.stats(t) if actor else {})
        proposal=self.gate.step(t,scene,boxes,actor,entry,x['alarm'],clean)['warning']
        if self.confirm.step(t,scene,len(boxes),x['appearance'],x['margin'],proposal) and self.first is None:
            self.first=t
        return x


def run_one(player,item,expected,regions_by_frame):
    path=Path(item['video'])
    if sha256(path)!=item['digest'] or item['digest'] in player.excluded:
        raise ValueError('Source')
    branches={name:Branch(player) for name in MODES}
    ring=vm.Ring()
    guard=vm.mon.SceneChangeGuard()
    rows=[]
    stream=vm.mon.frames(path,ring.add)
    try:
        for step in stream:
            t,frame=step['t'],step['raw']
            if frame.shape[:2]!=(360,640):
                raise ValueError('Shape')
            guard.update(frame)
            boxes=vm.mon.ec.det.observe(player.detector,frame)
            rect=regions_by_frame.get(step['frame'],[])
            mask,shift=masks(rect)
            row=dict(t=t,frame=step['frame'],boxes=len(rect),pixels=int(np.count_nonzero(mask)),
                     overlap=int(np.count_nonzero(mask & shift)))
            def encode(image):
                return vm.am.encode(image,player.vision,player.mean,player.std)
            original=encode(frame)
            for name,m in zip(MODES,(None,mask,shift),strict=True):
                code=original
                if m is not None and row['pixels']:
                    view=frame.copy()
                    view[:,140:500]=cv2.inpaint(frame[:,140:500].copy(),m,5,cv2.INPAINT_TELEA)
                    code=encode(view)
                x=branches[name].step(t,step['segment'],code,guard.cuts,boxes,ring)
                row[name]=x['score']
            rows.append(row)
            if t>=expected:
                break
    finally:
        stream.close()
    if branches['original'].first!=expected or rows[-1]['t']!=expected:
        raise ValueError('Unmatched original warning')
    total=sum(r['pixels'] for r in rows)
    summary=dict(key=item['key'],contact=item['contact'],ticks=len(rows),
        masked=sum(r['pixels']>0 for r in rows),at_alarm=rows[-1]['pixels'],
        overlap_fraction=sum(r['overlap'] for r in rows)/total if total else None,
        **{k:v.first for k,v in branches.items()})
    return summary,rows


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    archive=teacher.boxes.ROOT/'person_bboxes.zip'
    audit=paced.read(Path('outputs/redid_pair_annotation_audit_v1/results.json'))
    if sha256(archive)!=audit['archives_sha256'][archive.name]:
        raise ValueError('Publisher archive drift')
    ids={r['source']:r['participant_ids'] for r in audit['sources']}
    schedule=paced.read(paced.ROOT/'plan.json')['rows']
    hits={r['key']:float(r['frame']) for r in read_csv(paced.ROOT/'results.csv') if r['status']=='timely'}
    if len(hits)!=5:
        raise ValueError('Cohort')
    write_json(ROOT/'plan.json',dict(code=sha256(__file__),hits=hits,archive=sha256(archive),
        end='original alarm inclusive',retrospective=True,intervention='CLIP only'))
    player=None
    results=[]
    with ZipFile(archive) as persons:
        for item in schedule:
            k=item['key']
            if k not in hits:
                continue
            output=ROOT/(k+'.json')
            if not output.exists():
                if player is None or player.fold!=item['fold']:
                    player=cp.Player(item['fold'])
                summary,rows=run_one(player,item,hits[k],regions(persons,k,ids[k]))
                write_json(output,dict(summary=summary,rows=rows))
            results.append(paced.read(output)['summary'])
            print(results[-1],flush=True)
    write_csv(ROOT/'results.csv',results)


if __name__=='__main__':
    main()
