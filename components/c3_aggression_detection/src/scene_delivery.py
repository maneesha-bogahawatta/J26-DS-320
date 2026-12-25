"""UCF paced replay of the warm-up ablation. Reference times are evaluation-only."""
import time
from pathlib import Path
import cv2
import torch
from src import field_monitor as field,scene_surprise as study
from src.foundation_io import write_json,write_csv,sha256

ROOT=study.ROOT/'paced'
read=study.read
lc=study.lc


class Stream:
    def __init__(self,weights,detector):
        self.motion=field.Stream(weights['full'])
        self.head=weights['relative']
        self.model=detector
        self.guard=field.mon.SceneChangeGuard()
        self.focus=lc.lf.State()
        self.monitor=study.Monitor(self.head['level'])

    def step(self,t,frame):
        self.motion.score(t)
        v,valid,segment=self.motion.values[-1]
        self.guard.update(frame)
        scene=(self.guard.cuts,segment)
        detections=lc.fc.view.det.observe(self.model,frame)
        values=self.focus.step(t,scene,v,valid,detections,frame.shape[:2][::-1])
        score=None if values is None else lc.d.score(torch.from_numpy(values['relative'][None]),self.head).item()
        ready,novel,persistent=self.monitor.step(t,scene,score)
        alarm=bool(ready and score>self.head['level'])
        return dict(t=t,score=score,ready=ready,alarm=alarm,novel=novel,persistent=persistent)


def online(video,weights,detector):
    state=Stream(weights,detector)
    start=time.perf_counter()
    def ingest(i,fps,frame):
        time.sleep(max(0.,start+i/fps-time.perf_counter()))
        state.motion.add(i,fps,frame)
    for decision in field.mon.frames(video,ingest):
        result=state.step(decision['t'],decision['raw'])
        if result['alarm']:
            print('Research warning at %.3f s'%decision['t'],flush=True)
        yield dict(**result,elapsed=time.perf_counter()-start)
        if result['alarm']:
            break


def evaluate(trace,end,expected):
    if (not trace or trace[0]['t']!=0 or any(r['elapsed']<r['t']-1e-6 for r in trace)
        or any(a['alarm'] or not .39999<=b['t']-a['t']<=.40001 or b['elapsed']<=a['elapsed']
               for a,b in zip(trace,trace[1:]))):
        raise ValueError('Invalid timeline')
    last=trace[-1]
    if not last['alarm'] and last['t']<end:
        raise ValueError('Incomplete replay')
    prefix=last['t'] if last['alarm'] and last['t']<end else None
    if prefix!=next(iter(expected),None):
        raise ValueError('Replay drift')
    lead=end-last['elapsed'] if prefix is not None else None
    return dict(frame=prefix,elapsed=last['elapsed'] if prefix is not None else None,
        lead=lead,timely=lead is not None and 1<=lead<=3,ticks=len(trace))


def main():
    cv2.setNumThreads(1)
    fp=lc.ROOT/'fold0.pt'
    other=field.trial.ROOT/'fold0.pt'
    model=torch.load(fp,weights_only=True,map_location='cpu')
    base=torch.load(other,weights_only=True,map_location='cpu')
    weights=dict(relative=model['heads']['relative'],full=base['models']['full'])
    items=[r for r in read(study.ub.transfer.ROOT/'plan.json')['items'] if r['onset'] is not None]
    expected={r['key']:r['ready'] for r in read(study.ROOT/'ucf.json')}
    if len(items)!=4:
        raise ValueError('Cohort')
    write_json(ROOT/'plan.json',dict(code=sha256(__file__),items=items,selected_after_replay=True,
              model=sha256(fp),buffer_model=sha256(other),policy=sha256(study.__file__),fold=0))
    detector=None
    results=[]
    for r in items:
        k=r['key']
        path=ROOT/(k+'.json')
        if k in model['train']+model['dev'] or sha256(r['video'])!=r['digest']:
            raise ValueError('Source')
        if not path.exists():
            if detector is None:
                detector=lc.fc.view.det.detector()
            stream=online(Path(r['video']),weights,detector)
            trace=[]
            try:
                for row in stream:
                    trace.append(row)
                    if row['alarm'] or row['t']>=r['onset']:
                        break
            finally:
                stream.close()
            write_json(path,trace)
        results.append(dict(key=k,boundary=r['onset'],**evaluate(read(path),r['onset'],expected[k])))
        print(results[-1],flush=True)
    write_csv(ROOT/'summary.csv',results)


if __name__=='__main__':
    main()
