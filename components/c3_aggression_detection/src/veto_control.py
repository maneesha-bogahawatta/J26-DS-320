"""Paced raw playback on the first unused 80-second weak control in fixed hash order."""
from pathlib import Path
import torch
from src import veto_monitor as monitor, entry_controls as controls
from src.foundation_io import sha256,write_json
from src.veto_delivery import BASE,ROOT,read


def run():
    prior = read(BASE/'burst_full/records.json')
    used = {r['key'] for r in prior}
    ck = monitor.am.mc.DEST/'fold0.pt'
    head = torch.load(ck,map_location='cpu',weights_only=True)
    used.update(head['refs']['train']+head['dev'])
    locked = controls.cpu.p.load_locked(controls.cpu.p.LOCKED)
    groups = {r['leakage_group'] for r in locked if r['video_id'] in used}
    hashes = {r['content_sha256'] for r in locked if r['video_id'] in used}
    eligible = [r for r in controls.available() if r['duration']==80 and
                r['video_id'] not in used and r['group'] not in groups and r['content_sha256'] not in hashes]
    row = eligible[0]
    if sha256(row['video'])!=row['content_sha256']:
        raise ValueError('Video changed')
    write_json(ROOT/'control_plan.json',dict(eligible=[r['video_id'] for r in eligible],row=row,
                script=sha256(__file__),monitor=sha256(monitor.__file__),head=sha256(ck),
                fold=0,actor_only=True,weak_negative=True))
    monitor.run(Path(row['video']),ROOT/row['video_id'],0,4,actor_only=True,pace=True,ahead=True)


if __name__=='__main__':
    run()
