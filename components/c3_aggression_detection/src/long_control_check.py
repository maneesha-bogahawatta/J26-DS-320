"""Full-decoder parity on the shortest clip and the first with actor activity."""
import argparse
from pathlib import Path
import cv2
import torch
from src import long_control_audit as audit
from src.foundation_io import sha256,write_json


def main(candidate=False):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    run=audit.run
    root=run.OUT
    plan=run.read(root/'plan.json')
    item=min(plan['rows'],key=lambda r:r['duration'])
    if candidate:
        item=next(r for r in plan['rows'] if any(q['actor']=='True' for q in
            audit.table(run.fast.root/r['video_id']/'timeline.csv')))
    k=item['video_id']
    player=run.s.Player(0)
    folder=root/'full'/k
    if player.hashes!=plan['hashes'] or sha256(item['video'])!=item['content_sha256']:
        raise ValueError('Replay provenance')
    if not (folder/'receipt.json').exists():
        player.play(Path(item['video']),folder)
    receipt=run.read(folder/'receipt.json')
    if (receipt['hashes']!=player.hashes or receipt['limited'] or receipt['video']!=item['content_sha256']
        or receipt['trace']!=sha256(folder/'trace.csv') or sha256(root/(k+'.csv'))!=run.read(root/(k+'.json'))['trace']):
        raise ValueError('Trace drift')
    raw=audit.table(folder/'trace.csv')
    fast=audit.table(root/(k+'.csv'))
    if len(raw)!=item['ticks'] or len(raw)!=len(fast):
        raise ValueError('Incomplete coverage')
    for a,b in zip(raw,fast,strict=True):
        if any(a[name]!=b[name] for name in ('t','score','reverse','static','novel','margin')):
            raise ValueError('Score disagreement')
        if a['primary']!=b['contrast'] or bool(a['branch'])!=(b['contrast']=='True' or b['motion']=='True'):
            raise ValueError('Alert mismatch')
    result=dict(key=k,ticks=len(raw),seconds=item['duration'],full=receipt['trace'],matched=True)
    write_json(root/'full'/('candidate.json' if candidate else 'parity.json'),result)
    print(result)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--candidate',action='store_true')
    main(parser.parse_args().candidate)
