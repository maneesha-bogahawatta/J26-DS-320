"""Unreviewed HIVAU activity starts, disjoint from the earlier UCA and pilot videos."""
from src import va30_fresh as old
from pathlib import Path
import re
a,fetch=old.a,old.fetch
OUT=Path('outputs/ucf_short_v1')


def roster():
    prev={r['source'] for r in fetch.sources()+old.roster()}
    prev.update(p.stem for p in fetch.PILOT.rglob('*.mp4'))
    train,test=[{Path(s.strip()).stem for s in (fetch.PILOT/f'Anomaly_{p}.txt').read_text().splitlines()}
                for p in ('Train','Test')]
    dump=a.read(fetch.PILOT/'files.json')
    if dump['sha']!=fetch.REV:
        raise ValueError('Wrong revision')
    revised={v['video_id'] for v in a.read(a.OUT/'corrections.json')['corrections'] if v['event_index']==0}
    rows=[]
    for k,r in sorted(a.read(a.OUT/'hivau_train.json').items()):
        if not re.fullmatch('Fighting[0-9]{3}_x264',k) or k in prev or k not in train or k in test:
            continue
        onset=min(t for t,e in r['events'])
        if onset<3 or 'ucf/'+k in revised:
            continue
        path,=[p for p in dump['files'] if re.fullmatch('Anomaly-Videos-Part-[123]/Fighting/'+k+r'\.mp4',p)]
        rows.append(dict(source=k,remote=path,onset=onset,fps=r['fps'],frames=r['n_frames']))
    return rows


def run():
    rows=roster()
    print(len(rows),sum(r['onset'] for r in rows),flush=True)
    a.write_json(OUT/'plan.json',dict(rows=rows,code=a.sha256(__file__),revision=fetch.REV,
        timing=a.sha256(a.OUT/'hivau_train.json'),exclusions=a.sha256(a.OUT/'corrections.json'),
        method='HIVAU first activity, training split only, no VA30 first correction, >=3s prefix',
        endpoint='first warning 1-3 seconds before proxy, frozen fold zero V1 and single-pass guard'))
    with fetch.ThreadPoolExecutor(3) as pool:
        receipts=list(pool.map(fetch.fetch,rows))
    if not all(receipts):
        raise SystemExit(1)
    if len({r['sha256'] for r in receipts})!=len(rows):
        raise ValueError('Duplicate videos')
    a.write_json(OUT/'receipts.json',receipts)


if __name__=='__main__':
    run()
