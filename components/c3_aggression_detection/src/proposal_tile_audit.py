"""Post-decision time and publisher evidence check. No selection."""
from zipfile import ZipFile
import numpy as np
from src import proposal_tiles as tile, approach_visibility as oracle
from src.foundation_io import read_csv,write_json,sha256


def run():
    root=tile.OUT
    read=tile.read
    plan=read(root/'plan.json')
    events=read(root/'events.json')
    points={(r['key'],float(r['t'])):r for r in read_csv(root/'points.csv')}
    if len(events)!=366 or set(points)!=set(map(tuple,plan['targets'])):
        raise ValueError('Incomplete proposals')
    times=np.array([float(r['seconds']) for r in points.values()])
    labels=read(oracle.pub.TIMEBASES)['timebases']
    sources={r['key']:r for r in read(oracle.sf.ROOT/'frames.json') if r['label']['contact_s'] is not None}
    checked=[]
    with ZipFile(oracle.pub.ROOT/'actions_bboxes.zip') as actions,ZipFile(oracle.pub.ROOT/'person_bboxes.zip') as people:
        for r in events:
            k=r['key']
            if r['contact'] is None or not r['language']:
                continue
            source=sources[k]
            ids,_,gt=oracle.publisher(actions,people,source,labels)
            for t in r['language']:
                j=source['times'].index(t)
                item=read(root/'frames'/f'{k}_{ids[j]}.json')
                if item['digest']!=source['digest']:
                    raise ValueError('Source drift')
                lead=r['contact']-t
                _,both=oracle.matches(gt[j],np.asarray(item['boxes']).reshape(-1,56))
                checked.append(dict(key=k,t=t,lead=lead,annotations=len(gt[j]),matched=bool(both),
                    people=len(item['boxes']),current_s=item['elapsed'],pair_s=float(points[k,t]['seconds']),
                    optimistic_lead=lead-float(points[k,t]['seconds']),linked=t in r['tile_linked']))
    report=dict(checked=checked,n=len(times),latency=np.quantile(times,[.5,.95]).tolist(),
        source=sha256(root/'events.json'),script=sha256(__file__))
    write_json(root/'audit.json',report)
    print(report['latency'],[r for r in checked if 1<=r['lead']<=3])


if __name__=='__main__':
    run()
