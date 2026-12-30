"""New AI-reviewed UCF first-event proxies outside the caption experiment."""
import re
from src import va30_alignment as a, uca_video_fetch as fetch

OUT=a.OUT/'external'


def roster():
    old={r['key'] for r in a.audit()}
    train,test=[{a.Path(s.strip()).stem for s in (fetch.PILOT/f'Anomaly_{p}.txt').read_text().splitlines()}
                for p in ('Train','Test')]
    dump=a.read(fetch.PILOT/'files.json')
    if dump['sha']!=fetch.REV:
        raise ValueError('Mirror drift')
    events=a.read(a.OUT/'events.json')['videos']
    raw=a.read(a.OUT/'hivau_train.json')
    rows=[]
    for fix in a.read(a.OUT/'corrections.json')['corrections']:
        vid=fix['video_id']
        if not re.fullmatch('ucf/Fighting[0-9]{3}_x264',vid) or fix['event_index']!=0:
            continue
        k=vid.split('/')[1]
        if k in old or k not in train or k in test or fix['verdict'] not in ('keep','earlier','later'):
            continue
        onset=fix['corrected_onset_sec']
        original=min(t for t,e in raw[k]['events'])
        if (fix['original_onset_sec']!=original or onset!=events[vid]['segments'][0][0]
            or onset<3 or fix['additional_violence_spans']):
            raise ValueError('Unexpected timing')
        paths=[s for s in dump['files'] if re.fullmatch('Anomaly-Videos-Part-[123]/Fighting/'+k+r'\.mp4',s)]
        if len(paths)!=1:
            raise ValueError(k)
        rows.append(dict(source=k,remote=paths[0],original=original,onset=onset,verdict=fix['verdict'],
                         fps=raw[k]['fps'],frames=raw[k]['n_frames']))
    if len(rows)!=3 or len({r['source'] for r in rows})!=3:
        raise ValueError('Roster')
    return sorted(rows,key=lambda r:r['onset'])


if __name__=='__main__':
    rows=roster()
    a.write_json(OUT/'plan.json',dict(rows=rows,revision=fetch.REV,code=a.sha256(__file__),fold=0,
                 endpoint='AI reviewed first event, first alert 1-3 seconds, no tuning'))
    with fetch.ThreadPoolExecutor(3) as pool:
        results=list(pool.map(fetch.fetch,rows))
    if not all(results):
        raise SystemExit(1)
    a.write_json(OUT/'receipts.json',results)
