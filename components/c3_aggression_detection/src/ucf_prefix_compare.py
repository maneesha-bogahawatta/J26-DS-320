"""Paired frame-time comparison on held UCF activity proxies. No contact labels inferred."""
from collections import Counter
from contextlib import nullcontext
import sys
from src import ucf_short_fetch as inputs,va30_v1 as v1
from src.foundation_io import sha256,write_json,read_csv
from pathlib import Path

study,mon=v1.study,v1.mon
OUT=inputs.OUT
read=inputs.a.read


def inventory():
    spec=read(OUT/'plan.json')
    if spec['code']!=sha256(inputs.__file__) or spec['revision']!=inputs.fetch.REV:
        raise ValueError('Plan changed')
    for r in spec['rows']:
        key=r['source']
        path=inputs.fetch.ROOT/(key+'.mp4')
        receipt=path.with_suffix('.json')
        if not receipt.exists():
            continue
        info=read(receipt)
        if info['revision']!=spec['revision'] or info['remote']!=r['remote'] or sha256(path)!=info['sha256']:
            raise ValueError('Source mismatch')
        cap=study.cv2.VideoCapture(str(path))
        fps,n=cap.get(5),int(cap.get(7))
        cap.release()
        if fps!=r['fps'] or abs(n-r['frames'])>1 or n/fps<=r['onset']:
            raise ValueError(('Media mismatch',key,n,r['frames'],fps))
        yield key,path,info['sha256'],r['onset'],study.ut.ticks(fps,r['onset'])


def verify(trace,times,signal):
    if not trace or [float(v['t']) for v in trace]!=times[:len(trace)] or any(v[signal] for v in trace[:-1]):
        raise ValueError('Bad prefix')
    if not trace[-1][signal] and len(trace)!=len(times):
        raise ValueError('Incomplete silent prefix')
    return float(trace[-1]['t']) if trace[-1][signal] else None


def run(mode):
    study.torch.set_num_threads(1)
    study.cv2.setNumThreads(1)
    root=OUT/mode
    if mode=='v1':
        model,state=mon.ec.head(0)
        forbidden=set(state['fit_ids']+state['dev_ids'])
        weights=sha256(mon.ec.ir.b.DEFAULT/'0/v1/experimental_head.pt')
    elif mode=='guard':
        player=study.ut.sp.Player(0)
        weights=player.hashes
    else:
        raise ValueError('Unknown policy')
    write_json(root/'protocol.json',dict(script=sha256(__file__),mode=mode,fold=0,
                plan=sha256(OUT/'plan.json'),weights=weights))
    rows=[]
    with (mon.Encoder(4) if mode=='v1' else nullcontext()) as encoder:
        for k,path,digest,end,ticks in inventory():
            elapsed=None
            if mode=='v1':
                if k in forbidden:
                    raise ValueError('Used for fitting')
                target=root/(k+'.json')
                if not target.exists():
                    policy=mon.ec.Predictor(model,state)
                    trace=[]
                    for step in mon.frames(path):
                        if step['t']!=ticks[len(trace)]:
                            raise ValueError('Frame drift')
                        vector=None
                        if step['clip'] is not None:
                            encoder.send(step['clip'])
                            vector=encoder.receive()
                        trace.append(policy.update(step['t'],vector,step['segment']))
                        if trace[-1]['candidate'] or len(trace)==len(ticks):
                            break
                    write_json(target,dict(digest=digest,trace=trace))
                saved=read(target)
                if saved['digest']!=digest:
                    raise ValueError('Digest drift')
                trace=saved['trace']
                t=verify(trace,ticks,'candidate')
            else:
                folder=root/k
                if digest in player.primary.excluded:
                    raise ValueError('Player overlap')
                if not (folder/'receipt.json').exists():
                    player.play(path,folder,sound=False,stop=lambda t:t>=ticks[-1])
                saved=read(folder/'receipt.json')
                if (saved['video']!=digest or saved['hashes']!=weights or saved['fold']!=0 or
                        sha256(folder/'trace.csv')!=saved['trace']):
                    raise ValueError('Player trace drift')
                trace=read_csv(folder/'trace.csv')
                t=verify(trace,ticks,'branch')
                if t is not None:
                    elapsed=saved['last']['elapsed']
            lead=None if t is None else end-t
            row=dict(key=k,digest=digest,proxy=end,ticks=len(trace),first=t,lead=lead,status=study.classify(lead),
                     elapsed=elapsed,delivery=study.classify(end-elapsed) if elapsed is not None else None)
            rows.append(row)
            print(mode,k,len(trace),row['status'],lead,flush=True)
    if len(rows)!=len(read(OUT/'plan.json')['rows']) or len(set(r['digest'] for r in rows))!=len(rows):
        raise ValueError('Incomplete roster, resume after download')
    write_json(root/'report.json',rows)
    print(Counter(r['status'] for r in rows))


if __name__=='__main__':
    run(sys.argv[1])
