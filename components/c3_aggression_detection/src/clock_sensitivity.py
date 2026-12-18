"""Post-hoc timestamp audit, using the original fit/development split."""
import csv
from pathlib import Path
import cv2
from src.weak_timing_audit import raw, rf, torch, OUT
from src.source_supervision_trial import subset


def aligned(t):
    return t is not None and t>0 and t%16==0


def run():
    plan=raw.read(raw.ROOT/'plan.json')
    if raw.sha256(raw.LOCK)!=plan['locked']:
        raise ValueError('Invalid split')
    rows=[r for r in plan['rows'] if r['role'] in ('fit','dev')]
    with raw.LOCK.open(encoding='utf-8-sig') as stream:
        index={r['video_id']:r for r in csv.DictReader(stream) if r['split']=='train'}
    checks=[]
    for row in rows:
        if row['onset'] is None:
            continue
        src=index[row['key']]
        lines=Path(src['source_annotation']).read_text(encoding='utf-8-sig').splitlines()
        first=next(i for i,v in enumerate(lines) if float(v.strip())>0)
        cap=cv2.VideoCapture(src['video'])
        fps=cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        checks.append(dict(source=row['key'],aligned=aligned(row['onset']),role=row['role'],
                           first_frame=first,fps=fps,agrees=abs(first/fps-row['onset'])<=1/fps))
    if not all(c['agrees'] for c in checks):
        raise ValueError('Annotation and manifest clocks differ')
    fit,dev=[raw.load(rows,r) for r in ('fit','dev')]
    baseline=raw.read(raw.ROOT/'forest/development.json')['choice']
    report=dict(verified_contact=False,checked=checks,post_hoc=True)
    for name,train in [('original',fit),('sensitivity',subset(fit,{k for k,v in fit[1].items()
                                                          if not aligned(v['contact_s'])}))]:
        forest=rf.fit(train)
        preds=rf.predict(forest,dev)
        summary,records=raw.evaluate(dev,preds,baseline['level'])
        ranks={}
        for flag in (False,True):
            keys={k for k,v in dev[1].items() if v['contact_s'] is not None and aligned(v['contact_s'])==flag}
            partial=subset(dev,keys)
            ranks[str(flag)]=rf.paired_rank(partial,[p for p,c in zip(preds,dev[0],strict=True) if c['video_id'] in keys])
        report[name]=dict(summary=summary,ranks=ranks,overall_rank=rf.paired_rank(dev,preds))
        print(name,report[name],flush=True)
    raw.write_json(OUT/'clock_sensitivity.json',report)


if __name__=='__main__':
    torch.set_num_threads(2)
    run()
