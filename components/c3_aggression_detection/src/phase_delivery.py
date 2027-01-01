"""Audit the six selected demonstration cases. This is not an independent trial."""
import csv
import cv2
import torch
from pathlib import Path
from src import phase_player as pp, fast_paced_cohort as prior
from src.foundation_io import write_csv,sha256

OUT=pp.pc.OUT


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    base={r['key']:r for r in prior.read(OUT/'events.json')}
    player=None
    rows=[]
    for r in prior.schedule():
        key=r['key']
        a=base[key]
        if not a['base'] or (a['confirmed'] and prior.classify(r['contact'],a['base'][0])!='timely'):
            continue
        folder=OUT/('paced'+key.split('_')[1])
        if not (folder/'receipt.json').exists():
            if player is None or player.fold!=r['fold']:
                player=pp.cp.Player(r['fold'])
            pp.play(player,Path(r['video']),folder)
        info=prior.read(folder/'receipt.json')
        if (info['video']!=r['digest'] or not info['paced'] or info['fold']!=r['fold']
            or info['code']!=sha256(pp.__file__) or info['actor']!=r['actor'] or info['forecast']!=r['forecast']):
            raise ValueError('Provenance')
        with (folder/'trace.csv').open() as f:
            trace=list(csv.DictReader(f))
        proposals=[float(x['t']) for x in trace if x['proposal']=='True']
        if proposals!=a['base'] or any(float(x['elapsed'])<float(x['t']) for x in trace):
            raise ValueError('Replay mismatch')
        last=info['last']
        alarm=last['elapsed'] if last['warning'] else None
        rows.append(dict(key=key,contact=r['contact'],proposal=proposals[0],frame=last['t'] if alarm else None,
                         elapsed=alarm,lead=r['contact']-alarm if alarm else None,status=prior.classify(r['contact'],alarm)))
    if len(rows)!=6:
        raise ValueError('Selection drift')
    write_csv(OUT/'selected.csv',rows)
    print(rows)


if __name__=='__main__':
    run()
