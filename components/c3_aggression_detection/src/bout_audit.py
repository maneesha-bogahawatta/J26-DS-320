"""Compare replay with paced raw timelines and a descriptive timer-only counterfactual."""
import csv
import numpy as np
import torch
from src import bout_monitor as live
from src.foundation_io import write_json

d=live.d
ROOT=live.watch.forecast.ROOT


def run():
    torch.set_num_threads(1)
    records=d.read(ROOT/'results.json')
    watch={r['key']:r for r in d.read(ROOT/'watch/events.json')}
    contacts=d.read(live.watch.forecast.bc.boxes.TIMEBASES)['timebases']
    index=d.read(live.watch.forecast.bc.boxes.ROOT/'download.json')['members']
    ids={r['file'][:-4]:r for r in index}
    recomputed=[]
    for r in records:
        i,k=r['fold'],r['key']
        state=torch.load(ROOT/f'fold{i}.pt',weights_only=True)
        if k in set(state['used'])|set(state['train'])|set(state['dev']):
            raise ValueError('Fold overlap')
        proposals=[]
        for t,s in zip(r['times'],r['repeat_scores'],strict=True):
            if s>state['level'][-1].item() and (not proposals or t-proposals[-1]>=5-1e-9):
                proposals.append(t)
        if proposals!=watch[k]['repeat']:
            raise ValueError('Threshold mismatch')
        if r['contact'] is None or not proposals:
            continue
        v=contacts[k]
        contact=ids[k]['first_contact_frame']*v['fps_denominator']/v['fps_numerator']
        if abs(contact-r['contact'])>1e-7:
            raise ValueError('Wrong timebase')
        w=watch[k]['appearance']
        item=dict(key=k,proposal=proposals[0],contact=contact,
                  confirmation=w[0] if w else None,lead=contact-w[0] if w else None)
        folder=live.watch.forecast.bc.ROOT/('pace'+k.split('_')[1])
        if folder.exists():
            meta=d.read(folder/'summary.json')
            if (not meta['pace'] or meta['fold']!=i or meta['video']!=ids[k]['sha256']
                    or [t for t in meta['warnings'] if t<contact]!=w):
                raise ValueError('Raw output mismatch')
            with (folder/'timeline.csv').open() as stream:
                timeline=[row for row in csv.DictReader(stream) if float(row['t'])<contact]
            if not np.allclose([float(row['t']) for row in timeline],r['times'],atol=1e-8):
                raise ValueError('Cadence drift')
            err=max(abs(float(row['score'])-s) for row,s in zip(timeline,r['repeat_scores'],strict=True))
            if err>1e-5:
                raise ValueError('Prefix score drift')
            item.update(delivery_lead=contact-meta['delivery'][0],max_error=err)
        recomputed.append(item)
    placebo={}
    for wait in (0.,1.,2.,3.,4.,5.):
        placebo[str(wait)]=sum(1<=r['contact']-r['proposal']-wait-.2<=3 for r in recomputed)
    result=dict(armed=recomputed,posthoc_fixed_delay_hits200=placebo,
                note='Timing sensitivity only. No delay selected or deployed.')
    write_json(ROOT/'watch/audit.json',result)
    print(result)


if __name__=='__main__':
    run()
