"""Audit frozen first-warning timing and matched full-pipeline interventions."""
from collections import Counter
from src import full_warning_intervention as fw, single_pass_delivery as delivery
from src.foundation_io import read_csv,write_csv,write_json,sha256

OUT=fw.OUT
read=fw.read


def verified(folder):
    receipt=read(folder/'receipt.json')
    if sha256(folder/'trace.csv')!=receipt['trace']:
        raise ValueError('Trace changed')
    trace=read_csv(folder/'trace.csv')
    if not trace or float(trace[-1]['t'])!=receipt['last']['t'] or trace[-1]['branch']!=receipt['last']['branch']:
        raise ValueError('Incomplete trace')
    return receipt,trace


def run():
    plan=read(OUT/'plan.json')
    ref=fw.sp.rec.OUT/'events.json'
    if plan['code']!=sha256(fw.__file__) or plan['player']!=sha256(fw.sp.__file__) or plan['roster']!=sha256(ref):
        raise ValueError('Protocol drift')
    rows=[]
    events={r['key']:r for r in read(ref) if r['contact'] is not None}
    if len(events)!=26 or len(set(plan['keys']))!=5:
        raise ValueError('Coverage')
    for k in plan['keys']:
        r=events[k]
        cut=r['motion_only_guard'][0]
        contact=r['contact']
        old,original=verified(delivery.OUT/k)
        current,trace=verified(OUT/k/'original')
        if (current['video']!=old['video'] or current['fold']!=r['fold'] or current['hashes']!=old['hashes']
            or [v['t'] for v in trace]!=[v['t'] for v in original] or current['last']['t']!=cut
            or old['last']['branch']!=current['last']['branch'] or not current['last']['branch']):
            raise ValueError('Unmatched reference')
        logs=read_csv(OUT/k/'areas.csv')
        if [int(v['frame']) for v in logs]!=list(range(len(logs))):
            raise ValueError('Frame coverage')
        area=sum(int(x['pixels']) for x in logs)
        changed={}
        for mode in ('participant','shift'):
            item,masked=verified(OUT/k/mode)
            if (item['hashes']!=old['hashes'] or item['fold']!=r['fold'] or
                [v['t'] for v in masked]!=[v['t'] for v in trace[:len(masked)]] or
                (not item['last']['branch'] and item['last']['t']!=cut)):
                raise ValueError('Invalid masked timing')
            changed[mode]=item['last']['t'] if item['last']['branch'] else None
        status=fw.classify(cut,changed['participant'],changed['shift'],area)
        if status!=read(OUT/k/'result.json')['status']:
            raise ValueError('Classification drift')
        before=contact-old['last']['elapsed']
        after=contact-current['last']['elapsed']
        rows.append(dict(key=k,branch=current['last']['branch'],frame=cut,frame_lead=contact-cut,
             previous_lead=before,repeat_lead=after,both_timely=1<=before<=3 and 1<=after<=3,
             **changed,overlap=sum(int(x['overlap']) for x in logs)/area if area else None,
             centre_fraction=sum(int(x['centre']) for x in logs)/area if area else None,
             status=status))
    result=dict(status=dict(Counter(r['status'] for r in rows)),repeated=sum(r['both_timely'] for r in rows),
                both_checks=sum(r['both_timely'] and r['status']=='specific_loss' for r in rows),
                script=sha256(__file__))
    write_csv(OUT/'evidence.csv',rows)
    write_json(OUT/'summary.json',result)
    print(result)


if __name__=='__main__':
    run()
