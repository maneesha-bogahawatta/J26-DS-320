"""Offline V1 first-alarm replay using identical source clocks."""
import sys
from src import va30_player as study, entry_monitor as mon
a=study.a


def run(external):
    study.cv2.setNumThreads(1)
    study.torch.set_num_threads(1)
    rows=list(study.groups(external))
    root=a.OUT/('external' if external else 'overlap')/'v1'
    model,state=mon.ec.head(0)
    blocked=set(state['fit_ids']+state['dev_ids'])
    a.write_json(root/'protocol.json',dict(script=a.sha256(__file__),fold=0,rows=rows,
       head=a.sha256(mon.ec.ir.b.DEFAULT/'0/v1/experimental_head.pt'),clock='offline frame time'))
    summary=[]
    with mon.Encoder(4) as encoder:
        for r in rows:
            k=r['key']
            path=a.ROOT/(k+'.mp4')
            if a.sha256(path)!=r['digest'] or k in blocked:
                raise ValueError('Source drift')
            cap=study.cv2.VideoCapture(str(path))
            fps,n=cap.get(5),int(cap.get(7))
            cap.release()
            if fps!=r['fps'] or abs(n-r.get('frames',n))>1:
                raise ValueError('Clock drift')
            end=min(r['onset'],r.get('caption',r['onset']))
            clock=study.ut.ticks(fps,end)
            target=root/(k+'.json')
            if not target.exists():
                policy=mon.ec.Predictor(model,state)
                trace=[]
                for step in mon.frames(path):
                    if step['t']!=clock[len(trace)]:
                        raise ValueError('Clock mismatch')
                    vector=None
                    if step['clip'] is not None:
                        encoder.send(step['clip'])
                        vector=encoder.receive()
                    trace.append(policy.update(step['t'],vector,step['segment']))
                    if trace[-1]['candidate'] or len(trace)==len(clock):
                        break
                a.write_json(target,trace)
            trace=a.read(target)
            if (not trace or [x['t'] for x in trace]!=clock[:len(trace)] or any(x['candidate'] for x in trace[:-1])
                or not trace[-1]['candidate'] and len(trace)!=len(clock)):
                raise ValueError('Incomplete V1 replay')
            last=trace[-1]
            lead=r['onset']-last['t'] if last['candidate'] else None
            item=dict(key=k,last=last['t'],observations=len(trace),onset_t=study.classify(lead),lead=lead)
            summary.append(item)
            print(item,flush=True)
    a.write_json(root/'summary.json',summary)


if __name__=='__main__':
    run('--external' in sys.argv)
