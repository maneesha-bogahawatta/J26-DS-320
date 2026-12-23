"""Single-process instrumentation of the unchanged archived monitor for paired replay."""
import csv
from pathlib import Path
from unittest.mock import patch
from src import overlap_monitor as player, overlap_paced as original, motion_warm as warm
from src.foundation_io import sha256,write_json,write_csv
vm=player.vm
ROOT=original.ROOT/'latency'
read=original.read
Ahead=vm.Ahead
hint=vm.may_warn


def timed(video,fold,folder,mode):
    instances=[]
    class Probe(warm.SplitAhead):
        def __init__(self,*args):
            super().__init__(*args)
            instances.append(self)

    def schedule(policy,t):
        ring=instances[0]
        if mode=='baseline':
            return hint(policy,t)
        ring.schedule(policy,t)
        return False

    # Scope instrumentation to a single isolated benchmark process. The monitor
    # retains its original decision logic, weights, frame clock and warning path.
    with patch.object(vm,'Ahead',Probe),patch.object(vm,'may_warn',schedule):
        player.run(video,fold,folder)
    ring=instances[0]
    write_json(folder/'timing.json',dict(early=ring.speculated,reused=ring.reused,waits=ring.waits))


def trace(folder):
    with (folder/'timeline.csv').open(encoding='utf-8-sig') as stream:
        rows=list(csv.DictReader(stream))
    return [{k:v for k,v in row.items() if k!='elapsed'} for row in rows]


def main():
    plan=read(original.ROOT/'plan.json')
    keys=[x for x in plan['rows'] if x['key'].split('_')[1] in ('010','023','025')]
    if len(keys)!=3 or sha256(player.__file__)!=plan['script']:
        raise ValueError('Original protocol drift')
    order=[(r,item,mode) for r in range(2) for item in keys
           for mode in (('baseline','warm') if r==0 else ('warm','baseline'))]
    write_json(ROOT/'plan.json',dict(order=order,benchmark=sha256(__file__),scheduler=sha256(warm.__file__),
               primary='paired elapsed minus warning frame',selected=True))
    results=[]
    for r,item,mode in order:
        k=item['key']
        folder=ROOT/f'{k}_{r}_{mode}'
        if not (folder/'summary.json').exists():
            timed(Path(item['video']),item['fold'],folder,mode)
        s=read(folder/'summary.json')
        if (s['video']!=item['digest'] or s['fold']!=item['fold'] or not s['pace']
                or trace(folder)!=trace(original.ROOT/k)):
            raise ValueError('Changed decision trace '+k)
        event=s['warnings'][0]
        profile=read(folder/'timing.json')
        timing=profile['waits'][-1]
        if event['t']!=timing['t'] or event['elapsed']<event['t']:
            raise ValueError('Timing drift')
        lead=item['contact']-event['elapsed']
        row=dict(key=k,trial=r,mode=mode,frame=event['t'],lag=event['elapsed']-event['t'],
                 lead=lead,hit=1<=lead<=3,ready=timing['ready'],wait=timing['wait'],
                 early=profile['early'],reused=profile['reused'])
        results.append(row)
        print('RESULT',row,flush=True)
    write_csv(ROOT/'results.csv',results)


if __name__=='__main__':
    main()
