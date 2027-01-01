"""Post-hoc spatial continuity when two overlapping detections collapse to one."""
from collections import deque
import numpy as np
from src import entry_memory as em


def overlap(pair):
    if len(pair)!=2:
        return False
    a,b=pair[:,:4]
    return bool(np.all(np.minimum(a[2:],b[2:])>np.maximum(a[:2],b[:2])))


class Evidence:
    def __init__(self):
        self.history=deque()

    def step(self,t,segment,boxes):
        if self.history:
            last,scene,_=self.history[-1]
            if t<=last:
                raise ValueError('Invalid clock')
            if t-last>.6 or scene!=segment:
                self.history.clear()
        while self.history and t-self.history[0][0]>2.+1e-8:
            self.history.popleft()
        self.history.append((t,segment,boxes[:,:5].copy()))
        support=sum(len(b)>0 for _,_,b in self.history)>=2
        merged=False
        if len(boxes)==1:
            current=boxes[0]
            for _,_,past in list(self.history)[:-1][::-1]:
                if not em.matches(current,past):
                    break
                if len(past)!=1:
                    merged=overlap(past)
                    break
                current=past[0]
        return support,merged


class Gate:
    def __init__(self):
        self.evidence=Evidence()
        self.last_actor=self.last_union=-np.inf

    def step(self,t,segment,boxes,actor,entry,watch,clean):
        support,merged=self.evidence.step(t,segment,boxes)
        spatial=actor and (entry or merged)
        candidate=spatial and clean and t-self.last_actor>=5-1e-9
        if candidate:
            self.last_actor=t
        emit=(candidate or watch) and t-self.last_union>=5-1e-9
        if emit:
            self.last_union=t
        return dict(warning=bool(emit and support),merged=merged,support=support,
                    rescued=bool(emit and support and candidate and not entry and not watch))
