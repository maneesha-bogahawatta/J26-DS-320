"""Freeze the appearance watch, then process complete, unused short validation controls."""
from pathlib import Path
from src import bout_monitor as monitor
from src.foundation_io import sha256, write_json

d=monitor.d
ROOT=monitor.watch.forecast.ROOT/'fresh'


def run():
    ctl=d.mem.tr.ind.ec.ctl
    seen={r['key'] for r in d.read(monitor.watch.field_fusion.ROOT/'events.json')}
    seen.update(d.read(d.BASE/'paced/control_plan.json')['eligible'])
    prior=[r for r in ctl.cpu.p.load_locked(ctl.cpu.p.LOCKED) if r['video_id'] in seen]
    groups={r['leakage_group'] for r in prior}
    hashes={r['content_sha256'] for r in prior}
    roster=[]
    for r in ctl.available():
        if (r['duration'] not in (96.,112.) or r['video_id'] in seen
                or r['group'] in groups or r['content_sha256'] in hashes):
            continue
        roster.append(r)
        groups.add(r['group'])
        hashes.add(r['content_sha256'])
    if not roster:
        raise ValueError('No new controls')
    write_json(ROOT/'plan.json',dict(roster=roster,fold=0,weak_negative=True,
        monitor=sha256(monitor.__file__),policy=sha256(monitor.watch.__file__),
        forecast=sha256(monitor.watch.forecast.ROOT/'fold0.pt'),
        actor=sha256(monitor.am.mc.DEST/'fold0.pt'),pace=False))
    summaries=[]
    for r in roster:
        folder=ROOT/r['video_id']
        path=Path(r['video'])
        if sha256(path)!=r['content_sha256']:
            raise ValueError('Drift')
        if not (folder/'summary.json').exists():
            monitor.run(path,0,folder,False)
        s=d.read(folder/'summary.json')
        if s['video']!=r['content_sha256'] or not 0<r['duration']-s['last_t']<=.6:
            raise ValueError('Incomplete control')
        summaries.append(s)
    write_json(ROOT/'summary.json',dict(seconds=sum(r['duration'] for r in roster),
               proposals=sum(len(s['proposals']) for s in summaries),
               warnings=sum(len(s['warnings']) for s in summaries)))


if __name__=='__main__':
    run()
