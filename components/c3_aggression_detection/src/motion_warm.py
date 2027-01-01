"""Speculate on past frame pairs only. No model output or alert policy changes."""
import math
import time
from src import veto_monitor as vm
from src.veto_monitor import may_warn


def next_index(index,fps):
    target=index+math.ceil((.4-1e-8)*fps)
    if fps>15:
        tick=math.floor(((target-1)/fps+1e-9)*15)+1
        target=math.ceil((tick/15-1e-9)*fps)
    return target


class SplitAhead(vm.Ahead):
    def __init__(self,pool,start,pace):
        super().__init__(pool,start,pace)
        self.early={}
        self.speculated=0
        self.reused=0
        self.waits=[]

    def warm(self,index):
        # Schedule the older half of the flow window two ticks ahead.
        # Future image indices only determine the alignment of historical pairs.
        if self.history[-1][0]!=index:
            raise ValueError('Expected latest frame')
        fps=self.fps
        t=next_index(next_index(index,fps),fps)/fps
        ticks=[t-j/8 for j in range(40,19,-1) if t-j/8>=0]
        if len(ticks)<2:
            return
        ids=vm.am.sf.frame_numbers(ticks,fps)
        images=dict(self.history)
        for a,b in zip(ids,ids[1:]):
            if a in images and b in images:
                self.early[a,b]=self.pool.submit(vm.veto.b.motion,images[a],images[b])
                self.speculated+=1

    def schedule(self,policy,t):
        index=self.history[-1][0]
        if may_warn(policy,t):
            self.cache.update(self.early)
            self.early={}
            self.prepare(index)
            return
        for job in self.early.values():
            job.cancel()
        self.early={}
        threshold=policy.thresholds[0]
        if (policy.state is not None and (.5+threshold)/2<=policy.state[0]<threshold
                and t+1.2>=policy.last_alert+policy.cooldown_s):
            self.warm(index)

    def prepare(self,index):
        before=set(self.cache)
        super().prepare(index)
        self.reused+=len(before.intersection(self.cache))

    def stats(self,t,pool=None,cache=None):
        start=time.perf_counter()
        ready=sum(f.done() for f in self.cache.values())
        value=super().stats(t,pool,cache)
        self.waits.append(dict(t=t,ready=ready,wait=time.perf_counter()-start))
        return value
