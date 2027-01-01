"""Predeclared negative challenge. Never use action intervals to choose warning times."""
import csv
import time
from zipfile import ZipFile
import cv2
from src import fast_controls as ctrl, fetch_dance_challenge as fetch
from src import audit_redid_pair_annotations as ann
from src.foundation_io import sha256,write_json,write_csv
vm=ctrl.vm
ROOT=ctrl.root.parent/'dance_challenge'


def schedule():
    labels=ann.ROOT/'actions_bboxes.zip'
    if sha256(labels)!=ctrl.d.read(ann.ROOT/'download.json')['annotation_sha256']:
        raise ValueError('Annotation source changed')
    plan=ctrl.d.read(ctrl.root/'plan.json')
    if (plan['actor']!=sha256(vm.am.mc.DEST/'fold0.pt') or
        plan['forecast']!=sha256(ctrl.old.monitor.watch.forecast.ROOT/'fold0.pt') or
        plan['watch']!=sha256(ctrl.old.monitor.__file__) or plan['script']!=sha256(vm.__file__)
        or plan['policy']!=sha256(ctrl.old.monitor.watch.__file__)):
        raise ValueError('Drift from validation controls')
    rows=[]
    with ZipFile(labels) as z:
        for i in range(5,30):
            k=f'dancing_{i:03d}_small'
            data=ann.rows(z,f'actions_annotations/{k}_act.txt',5)
            if not data or any(x[3]!='dancing' for x in data):
                raise ValueError(k)
            rows.append(dict(key=k,intervals=[[int(x[0]),int(x[1])] for x in data]))
    return dict(rows=rows,source=fetch.BASE,labels=sha256(labels),code=sha256(__file__),
                inherited=sha256(ctrl.root/'plan.json'),fold=0,primary='all warnings per full hour',
                secondary='warnings within union of publisher intervals, inclusive',**{
                k:plan[k] for k in ('actor','forecast','watch','script','policy')})


def union_mask(intervals,count):
    mask=bytearray(count)
    for start,end in intervals:
        if not 0<=start<=end or start>=count or end>count:
            raise ValueError('Action outside recording')
        stop=min(count,end+1)
        mask[start:stop]=bytes([1])*(stop-start)
    return mask


def evaluate(row,plan,seen):
    key=row['key']
    path=fetch.ROOT/(key+'.avi')
    if not path.exists():
        raise FileNotFoundError(path)
    digest=sha256(path)
    if digest in seen:
        raise ValueError('Duplicate input '+key)
    seen.add(digest)
    cap=cv2.VideoCapture(str(path))
    fps,count=cap.get(5),int(cap.get(7))
    cap.release()
    if not (8<=fps<=240 and count>0):
        raise ValueError('Undecodable video')
    info=dict(video_id=key,content_sha256=digest,duration=count/fps)
    folder=ROOT/key
    write_json(folder.parent/(key+'.json'),dict(**info,count=count,fps=fps))
    if not (folder/'summary.json').exists():
        vm.run(path,folder,0,4,actor_only=True,ahead=True,fast_watch=True)
    stats=ctrl.audit(info,folder,plan)
    mask=union_mask(row['intervals'],count)
    with (folder/'timeline.csv').open(encoding='utf-8-sig') as f:
        timeline=list(csv.DictReader(f))
    events=[int(x['frame']) for x in timeline if x['warning']=='True']
    if any(abs(t-i/fps)>1e-6 for t,i in zip(stats['alarms'],events,strict=True)):
        raise ValueError('Frame clock')
    return dict(key=key,seconds=count/fps,annotated=sum(mask)/fps,frames=count,
                ticks=stats['ticks'],warnings=len(events),inside=sum(mask[i] for i in events),
                forecast=stats['proposals'],watch=stats['confirmed'],entry=stats['actor'],
                candidates=sum(x['actor']=='True' for x in timeline),
                burst=sum(x['burst']=='True' for x in timeline))


def report(results):
    sums={k:sum(r[k] for r in results) for k in results[0] if k!='key'}
    return dict(**sums,recordings=len(results),affected=sum(r['warnings']>0 for r in results),
                rate=sums['warnings']*3600/sums['seconds'],
                annotated_rate=sums['inside']*3600/sums['annotated'])


def run(wait=False):
    plan=schedule()
    write_json(ROOT/'plan.json',plan)
    seen={x['digest'] for x in ctrl.d.read(vm.am.sf.ROOT/'frames.json')}
    seen.update(sha256(fetch.ROOT/f'dancing_{i:03d}_small.avi') for i in range(1,5))
    results=[]
    for row in plan['rows']:
        path=fetch.ROOT/(row['key']+'.avi')
        if wait:
            until=time.monotonic()+420
            while not path.exists() and time.monotonic()<until:
                time.sleep(3)
        result=evaluate(row,plan,seen)
        results.append(result)
        write_json(ROOT/f'checked_{len(results):02d}.json',result)
        print('CHECK',result,flush=True)
    write_csv(ROOT/'results.csv',results)
    write_json(ROOT/'summary.json',report(results))
    print(report(results))


if __name__=='__main__':
    import sys
    run('--wait' in sys.argv)
