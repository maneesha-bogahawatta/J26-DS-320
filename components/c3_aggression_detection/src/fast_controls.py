"""Frozen fast-watch evaluation on remaining UBI validation negatives."""
import csv
from pathlib import Path
from src import bout_controls as old, veto_monitor as vm
from src.foundation_io import sha256,write_json
d=old.d
root=old.ROOT.parent/'fast_controls'


def roster():
    ctl=d.mem.tr.ind.ec.ctl
    seen={r['key'] for r in d.read(old.monitor.watch.field_fusion.ROOT/'events.json')}
    seen.update(d.read(d.BASE/'paced/control_plan.json')['eligible'])
    seen.update(r['video_id'] for r in d.read(old.ROOT/'plan.json')['roster'])
    prev=[r for r in ctl.cpu.p.load_locked(ctl.cpu.p.LOCKED) if r['video_id'] in seen]
    groups={r['leakage_group'] for r in prev}
    hashes={r['content_sha256'] for r in prev}
    rows=[]
    for r in sorted(ctl.available(),key=lambda r:r['duration']):
        if r['video_id'] in seen or r['group'] in groups or r['content_sha256'] in hashes:
            continue
        groups.add(r['group'])
        hashes.add(r['content_sha256'])
        rows.append(r)
    if not rows:
        raise ValueError('No eligible controls')
    return rows


def audit(r,folder,plan):
    s=d.read(folder/'summary.json')
    if not (s['video']==r['content_sha256'] and s['fast_watch'] and s['actor_only']
            and not s.get('first_only') and s['fold']==0 and not s['playback_paced']
            and s['actor_checkpoint']==plan['actor'] and s['forecast_checkpoint']==plan['forecast']
            and s['script']==plan['script'] and s['watch_script']==plan['watch']):
        raise ValueError('Provenance')
    with (folder/'timeline.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    ticks=[float(x['t']) for x in rows]
    alerts=[float(x['t']) for x in rows if x['warning']=='True']
    if (len(rows)!=s['decisions'] or ticks[0]!=0 or not 0<r['duration']-ticks[-1]<=.6
            or any(not .39999<=b-a<=.6 for a,b in zip(ticks,ticks[1:]))
            or alerts!=[w['t'] for w in s['warnings']]
            or any(b-a<5-1e-8 for a,b in zip(alerts,alerts[1:]))):
        raise ValueError('Exposure or warning mismatch')
    return dict(key=r['video_id'],seconds=r['duration'],ticks=len(rows),alarms=alerts,
                proposals=sum(x['forecast']=='True' for x in rows),
                confirmed=sum(x['watch']=='True' for x in rows),
                actor=sum(x['actor_alarm']=='True' for x in rows))


def run():
    path=root/'plan.json'
    rows=d.read(path)['rows'] if path.exists() else roster()
    plan=dict(rows=rows,fold=0,weak_controls=True,script=sha256(vm.__file__),
              watch=sha256(old.monitor.__file__),actor=sha256(vm.am.mc.DEST/'fold0.pt'),
              forecast=sha256(old.monitor.watch.forecast.ROOT/'fold0.pt'),
              code=sha256(__file__),policy=sha256(old.monitor.watch.__file__))
    write_json(path,plan)
    print([(r['video_id'],r['duration']) for r in rows],flush=True)
    completed=[]
    for r in rows:
        video=Path(r['video'])
        if sha256(video)!=r['content_sha256']:
            raise ValueError('Changed input')
        folder=root/r['video_id']
        if not (folder/'summary.json').exists():
            vm.run(video,folder,0,4,actor_only=True,ahead=True,fast_watch=True)
        completed.append(audit(r,folder,plan))
        print(completed[-1],flush=True)
        seconds=sum(a['seconds'] for a in completed)
        count=sum(len(a['alarms']) for a in completed)
        write_json(root/f'completed_{len(completed):02d}.json',
                   dict(rows=completed,complete=len(rows)==len(completed),seconds=seconds,
                        alarms=count,rate=count*3600/seconds))


if __name__=='__main__':
    run()
