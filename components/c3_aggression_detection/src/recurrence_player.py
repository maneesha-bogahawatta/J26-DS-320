"""Optional combined CPU replay. No contact timestamps in the alarm path."""
import argparse
import time
from pathlib import Path
from contextlib import closing
import torch
import cv2
from src import contrast_player as c, motion_tile_play as tile, motion_recurrence as rec
from src.foundation_io import sha256,write_csv,write_json

m=rec.m


class Player:
    def __init__(self,fold):
        self.primary=c.cp.Player(fold)
        self.fold=fold
        self.head=c.load_head(self.primary)
        path=m.OUT/f'fold{fold}.pt'
        state=torch.load(path,weights_only=True,map_location='cpu')
        levels=m.OUT/'background/levels.json'
        self.level=rec.read(levels)[fold]
        if (state['train']!=self.primary.f['train'] or state['dev']!=self.primary.f['dev']
            or not state['level']<=self.level<float('inf')):
            raise ValueError('Mismatched calibration')
        self.nets=[]
        for weights in state['models']:
            net=m.network()
            net.load_state_dict(weights)
            self.nets.append(net.eval())
        self.hashes=dict(actor=sha256(self.primary.actor),forecast=sha256(self.primary.forecast),
            contrast=self.head[2],motion=sha256(path),levels=sha256(levels),rule=sha256(rec.__file__),
            player=sha256(__file__),tile=sha256(tile.__file__),primary=sha256(c.__file__))

    def play(self,path,out,sound=False,stop=None):
        if out.exists():
            raise FileExistsError(out)
        digest=sha256(path)
        if digest in self.primary.excluded:
            raise ValueError('Seen or locked recording')
        flow=tile.Stream()
        history=rec.History()
        trace=[]
        # The frozen primary implementation owns pacing. The second decoder
        # advances only up to that tick. No time from either path is subtracted.
        with closing(c.stream(self.primary,path,self.head,False)) as primary, closing(
                tile.entry_monitor.frames(path,flow.observe)) as secondary:
            start=time.perf_counter()
            for row in primary:
                step=next(secondary,None)
                t=row['t']
                if step is None or step['t']!=t:
                    raise ValueError('Clock mismatch')
                x=flow.step(step['frame'])
                evidence=history.step(t,flow.guard.cuts,x[0][0] if x is not None else None)
                score=reverse=static=None
                novel=bool(evidence and evidence['novel'])
                triggered=False
                if x is not None:
                    a=x[0]
                    score,reverse,static=m.predict(self.nets,torch.cat([a,tile.order.reverse(a),tile.order.repeat(a)])).tolist()
                    triggered=novel and score>self.level and max(reverse,static)<=0
                branch='contrast' if row['warning'] else 'motion' if triggered else ''
                if branch=='motion':
                    print(f'Experimental movement warning at {t:.3f}s. Review recording.',flush=True)
                signal=c.research_alarm.notify(sound) if branch else 'none'
                trace.append(dict(t=t,elapsed=time.perf_counter()-start,branch=branch,signal=signal,
                     primary=row['warning'],margin=row['margin'],score=score,reverse=reverse,static=static,
                     novel=novel,energy=evidence and evidence['energy'],similarity=evidence and evidence['similarity']))
                if branch or (stop and stop(t)):
                    break
        if not trace:
            raise ValueError('Empty stream')
        write_csv(out/'trace.csv',trace)
        write_json(out/'receipt.json',dict(video=digest,fold=self.fold,hashes=self.hashes,
            trace=sha256(out/'trace.csv'),level=self.level,last=trace[-1],limited=stop is not None))
        if not trace[-1]['branch']:
            print('No research warning during this interval. Violence remains possible.',flush=True)
        return trace[-1]


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--video',type=Path,required=True)
    p.add_argument('--fold',type=int,choices=range(5),required=True)
    p.add_argument('--out',type=Path,default=rec.OUT/time.strftime('play_%Y%m%d_%H%M%S'))
    p.add_argument('--sound',action='store_true')
    args=p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    print(Player(args.fold).play(args.video,args.out,args.sound))
    print(args.out)
