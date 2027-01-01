"""Retrospective comparison only. Never import publisher evidence in online inference."""
from zipfile import ZipFile
import numpy as np
from src import solo_trial as st,approach_visibility as vis
from src.foundation_io import sha256,write_json,write_csv


def run():
    read=st.read
    out=st.OUT
    models={k:read(out/f'{k}_None.json') for k in st.MODES}
    models['matched']=read(out/'matched/model_None.json')
    rows={r['key']:r for r in read(out/'matched/events.json') if r['contact'] is not None}
    clocks=read(vis.pub.TIMEBASES)['timebases']
    folder=st.common.dr.inp.det.OUT
    hashes=read(folder/'hashes.json')
    records=[]
    with ZipFile(vis.pub.ROOT/'actions_bboxes.zip') as acts,ZipFile(vis.pub.ROOT/'person_bboxes.zip') as people:
        for source in read(vis.sf.ROOT/'frames.json'):
            k=source['key']
            if k not in rows:
                continue
            path=folder/(k+'.npz')
            if sha256(path)!=hashes[k]:
                raise ValueError('Changed detections')
            with np.load(path) as z:
                frames=st.dm.df.sequence(z)
                ids=z['idx']
            obs=list(st.solo.observe(frames))
            streams={n:st.solo.score_stream(obs,m) for n,m in models.items()}
            idx,target,labels=vis.publisher(acts,people,source,clocks)
            if not np.array_equal(idx,ids):
                raise ValueError('Mismatched frames')
            initial=rows[k]['motion_only_guard']
            for j in target:
                t,now=obs[j]
                candidates=set(now)&set(obs[j-1][1]) if j else set()
                matched={i for i in candidates if any(vis.overlap(b,frames[j]['boxes'][i])>=.5 for b in labels[j].values())}
                records.append(dict(key=k,t=t,annotated=bool(labels[j]),eligible=bool(candidates),
                    possible=bool(matched),open_match=bool(matched and (not initial or initial[0]>t)),
                    **{name:trace[j][1]['solo'][1] in matched for name,trace in streams.items()}))
    if len(records)!=127 or len(rows)!=26 or any(sum(r['eligible'] for r in records if r['key']==k)!=v['eligible']
                                               for k,v in rows.items()):
        raise ValueError('Eligibility mismatch')
    counts={n:[sum(r[n] for r in records),len({r['key'] for r in records if r[n]})]
            for n in ['annotated','eligible','possible','open_match',*models]}
    write_csv(out/'attribution.csv',records)
    write_json(out/'attribution.json',dict(counts=counts,script=sha256(__file__)))
    print(counts)


if __name__=='__main__':
    run()
