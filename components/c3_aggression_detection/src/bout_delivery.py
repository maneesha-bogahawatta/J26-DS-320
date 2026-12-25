"""Audit recorded first warnings separately from simulated constant latencies."""
import csv
import json
from pathlib import Path


def audit(folder, reference):
    result=json.loads((folder/'summary.json').read_text())
    with (folder/'timeline.csv').open(encoding='utf-8-sig') as f:
        timeline=list(csv.DictReader(f))
    if not all(result[k] for k in ('actor_only','fast_watch','ahead','playback_paced','first_only')):
        raise ValueError('Incorrect mode')
    if result['fold']!=reference['fold'] or result['decisions']!=len(timeline):
        raise ValueError('Fold or coverage')
    rows=[row for row in timeline if row['warning']=='True']
    if len(rows)!=1 or rows[0]!=timeline[-1] or len(result['warnings'])!=1:
        raise ValueError('Expected one terminal warning')
    times=[float(row['t']) for row in timeline]
    elapsed=[float(row['elapsed']) for row in timeline]
    if any(y<=x for axis in (times,elapsed) for x,y in zip(axis,axis[1:])):
        raise ValueError('Clock regression')
    if any(wall<t-1e-6 for wall,t in zip(elapsed,times)):
        raise ValueError('Unpaced frame')
    alarm=result['warnings'][0]
    if (times[-1]!=reference['fast_watch'][0] or times[-1]!=alarm['t']
            or elapsed[-1]!=alarm['elapsed']):
        raise ValueError('First warning mismatch')
    lead=reference['contact']-elapsed[-1]
    return dict(run=folder.name,fold=result['fold'],frame_s=times[-1],elapsed_s=elapsed[-1],
                contact_s=reference['contact'],lead_s=lead,hit=1<=lead<=3)


def main():
    base=Path('outputs/bout_20261223')
    data=json.loads((base/'forecast/watch/union/results.json').read_text())
    bank={row['key']:row for row in data}
    for folder in sorted((base/'fast_paced').iterdir()):
        key='pos_'+folder.name.split('_')[0]+'_small'
        print(audit(folder,bank[key]))
    controls=[r for r in data if r['cohort'] in ('main','extra','fresh')]
    fights=[r for r in data if r['cohort']=='fight']
    if len(controls)!=68 or len(fights)!=26 or len(bank)!=len(data):
        raise ValueError('Unexpected cohort')
    for model in ('V1','watch','veto_guarded','fast_watch'):
        leads=[r['contact']-r[model][0] for r in fights if r[model]]
        alarms=sum(len(r[model]) for r in controls)
        hits={ms:sum(1-1e-9<=lead-ms/1000<=3+1e-9 for lead in leads)
              for ms in (0,100,150,200,300,400,450,500)}
        print(model,hits,alarms,alarms*3600/sum(r['seconds'] for r in controls))


if __name__=='__main__':
    main()
