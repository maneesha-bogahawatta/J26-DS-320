"""Secondary restart endpoint. A later contact cannot count as a first-fight hit."""
import csv
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import cv2
import torch
from src import bout_cache as bc, v1_delivery_pair as v1, crowd_player as cp
from src.foundation_io import sha256,write_json,write_csv

ROOT=cp.cc.ROOT/'restarts'
read=v1.read


def windows(intervals,fps,count):
    if fps<=0:
        raise ValueError('Invalid fps')
    intervals=sorted(intervals)
    if any(not 0<=a<=b<=count for a,b in intervals):
        raise ValueError('Invalid interval')
    starts=[event['start'] for event in bc.slices(intervals,fps,count) if not event['first']]
    return [dict(clear=(1+max(end for start,end in intervals if start<onset))/fps,
                 contact=onset/fps) for onset in starts]


def schedule():
    meta=read(bc.boxes.ROOT/'download.json')
    tb=read(bc.boxes.TIMEBASES)['timebases']
    labels=bc.boxes.ROOT/'actions_bboxes.zip'
    if meta['annotation_sha256']!=sha256(labels):
        raise ValueError('Action provenance')
    folds={r['key']:r['fold'] for r in v1.ref.schedule()}
    rows=[]
    with ZipFile(labels) as z:
        for video in meta['members']:
            k=Path(video['file']).stem
            path=bc.boxes.ROOT/video['file']
            times=tb[k]
            fps=times['fps_numerator']/times['fps_denominator']
            intervals=sorted((int(a),int(b)) for a,b,_,label,_ in
                bc.boxes.rows(z,f'actions_annotations/{k}_act.txt',5) if label=='fight')
            if intervals[0][0]!=video['first_contact_frame']:
                raise ValueError('First start mismatch')
            episodes=windows(intervals,fps,times['frame_count'])
            if not episodes:
                continue
            if sha256(path)!=video['sha256']:
                raise ValueError('Recording changed')
            cap=cv2.VideoCapture(str(path))
            if abs(cap.get(5)-fps)>1e-6 or int(cap.get(7))!=times['frame_count']:
                raise ValueError('Timebase mismatch')
            cap.release()
            rows.append(dict(key=k,video=str(path),digest=video['sha256'],fold=folds.get(k,0),
                outside=k not in folds,episodes=episodes,duration=times['frame_count']/fps))
    if len({x['digest'] for x in rows})!=10 or sum(len(x['episodes']) for x in rows)!=15:
        raise ValueError('Unexpected roster')
    return sorted(rows,key=lambda r:(not r['outside'],r['fold'],r['key']))


def evaluate(events,start,end):
    # Stale evidence from the earlier fight cannot rescue a missed restart.
    if end-start<5-1e-8:
        raise ValueError('Short gap')
    first=next(((t,w) for t,w in events if start<=w<end),None)
    if first is None:
        return dict(status='silent',lead=None,frame=None)
    t,w=first
    if t>w+1e-6:
        raise ValueError('Future evidence')
    status='stale' if t<start else v1.ref.classify(end,w)
    return dict(status=status,lead=end-w,frame=t)


def check(trace,deadline):
    if not trace or trace[0][0]!=0 or trace[-1][1]<deadline:
        raise ValueError('Incomplete replay')
    if any(w+1e-6<t for t,w,_ in trace) or any(not .39999<=c-a<=.6 or d<=b
            for (a,b,_),(c,d,_) in zip(trace,trace[1:])):
        raise ValueError('Clock')
    return [(t,w) for t,w,alarm in trace if alarm]


def new_stream(rows):
    player=None
    for item in rows:
        folder=ROOT/'selective'/item['key']
        if not (folder/'summary.json').exists():
            if not player or player.fold!=item['fold']:
                player=cp.Player(item['fold'])
            player.play(Path(item['video']),folder,first=False)
        s=read(folder/'summary.json')
        if (s['video']!=item['digest'] or s['fold']!=item['fold'] or s['first_only']
            or not s['pace'] or s['player']!=sha256(cp.__file__) or s['policy']!=sha256(cp.cc.__file__)):
            raise ValueError('Different player')
        with (folder/'timeline.csv').open(encoding='utf-8-sig') as stream:
            trace=[(float(x['t']),float(x['elapsed']),x['warning']=='True') for x in csv.DictReader(stream)]
        if len(trace)!=s['decisions'] or not 0<item['duration']-trace[-1][0]<=.6:
            raise ValueError('Truncated timeline')
        events=check(trace,item['episodes'][-1]['contact'])
        if events!=[(w['t'],w['elapsed']) for w in s['warnings']]:
            raise ValueError('Missing alert')
        yield item,events


def baseline(rows):
    models={i:v1.mon.ec.head(i) for i in range(5)}
    encoder=None
    try:
        for item in rows:
            model,state=models[item['fold']]
            if item['key'] in state['fit_ids']+state['dev_ids']:
                raise ValueError('V1 split')
            path=ROOT/'v1'/(item['key']+'.json')
            deadline=item['episodes'][-1]['contact']
            if not path.exists():
                if encoder is None:
                    encoder=v1.mon.Encoder(4)
                stream=v1.online(Path(item['video']),model,state,encoder)
                trace=[]
                try:
                    for r in stream:
                        trace.append([r['t'],r['elapsed'],r['candidate']])
                        if r['elapsed']>=deadline:
                            break
                finally:
                    stream.close()
                write_json(path,trace)
            yield item,check(read(path),deadline)
    finally:
        if encoder:
            encoder.close()


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    rows=schedule()
    for i in range(5):
        f=torch.load(cp.bm.watch.forecast.ROOT/f'fold{i}.pt',weights_only=True,map_location='cpu')
        for item in rows:
            if (item['outside'] or item['fold']==i) and item['key'] in set(f['train']+f['dev'])|set(f['used']):
                raise ValueError('Seen restart')
    write_json(ROOT/'plan.json',dict(rows=rows,code=sha256(__file__),player=sha256(cp.__file__),
        v1=sha256(v1.__file__),policy=sha256(cp.cc.__file__),min_gap_s=5,
        endpoint='first console alarm per gap, stale source frame counts as miss',
        exploratory=True,continuous=True,additional_fold=0))
    results=[]
    for method,runner in [('selective',new_stream),('V1',baseline)]:
        for item,events in runner(rows):
            for interval in item['episodes']:
                r=dict(method=method,key=item['key'],outside=item['outside'],fold=item['fold'],**interval,
                       **evaluate(events,interval['clear'],interval['contact']))
                results.append(r)
                print('EVENT',r,flush=True)
    write_csv(ROOT/'results.csv',results)
    summary={name:dict(Counter(x['status'] for x in results if x['method']==name))
             for name in ('selective','V1')}
    write_json(ROOT/'summary.json',summary)
    print(summary)


if __name__=='__main__':
    main()
