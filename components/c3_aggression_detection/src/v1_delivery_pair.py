"""Measure the frozen V1 CPU deadline, paired with the existing crowd player."""
import time
from pathlib import Path
from collections import Counter
import cv2
import torch
from src import entry_monitor as mon, crowd_paced as cp, fast_paced_cohort as ref
from src.foundation_io import write_json,write_csv,sha256

ROOT=cp.ROOT/'paired_v1'
read=ref.read


def online(path,model,state,encoder):
    """Sequential no-skip player. The consumer owns the censoring clock."""
    policy=mon.ec.Predictor(model,state)
    start=time.perf_counter()
    def pace(index,fps,frame):
        time.sleep(max(0.,start+index/fps-time.perf_counter()))
    for step in mon.frames(path,pace):
        vector=None
        if step['clip'] is not None:
            encoder.send(step['clip'])
            vector=encoder.receive()
        pred=policy.update(step['t'],vector,step['segment'])
        if pred['candidate']:
            print(f"V1 research warning at {step['t']:.3f} s of recording. Review required.",flush=True)
        yield dict(**pred,elapsed=time.perf_counter()-start)


def observe(stream,contact):
    timeline=[]
    for row in stream:
        timeline.append(row)
        if row['candidate'] or row['elapsed']>=contact:
            break
    if not timeline or (not timeline[-1]['candidate'] and timeline[-1]['elapsed']<contact):
        raise ValueError('Stream ended before contact deadline')
    return timeline


def audit(rows,contact,expected):
    if not rows or rows[0]['t']!=0:
        raise ValueError('Bad start')
    if any(r['elapsed']+1e-6<r['t'] for r in rows):
        raise ValueError('Future frame')
    for prev,now in zip(rows,rows[1:]):
        if (prev['candidate'] or prev['elapsed']>=contact or now['elapsed']<=prev['elapsed']
                or not .39999<=now['t']-prev['t']<=.6):
            raise ValueError('Non-causal trace')
    last=rows[-1]
    if not last['candidate'] and last['elapsed']<contact:
        raise ValueError('Unfinished')
    observed=last['t'] if last['candidate'] and last['t']<contact else None
    reached=expected if expected is not None and expected<=last['t'] else None
    if observed!=reached:
        raise ValueError(f'V1 candidate mismatch {observed} versus {reached}')
    wall=last['elapsed'] if last['candidate'] else None
    return dict(status=ref.classify(contact,wall),delivered=wall,processed_through=last['t'],
                stop_s=last['elapsed'],decisions=len(rows),expected_frame=expected,
                frozen_frame_status=ref.classify(contact,expected))


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    schedule=ref.schedule()
    models={i:mon.ec.head(i) for i in range(5)}
    src=ref.u.ROOT/'results.json'
    baseline={r['key']:next(iter(r['V1']),None) for r in read(src)}
    for item in schedule:
        state=models[item['fold']][1]
        if item['key'] in state['fit_ids']+state['dev_ids']:
            raise ValueError('Seen recording')
    encoder_path=Path('outputs/first_contact_full_v1/vjepa21_encoder_range.safetensors')
    write_json(ROOT/'plan.json',dict(schedule=schedule,baseline=sha256(src),encoder=sha256(encoder_path),
        heads=[sha256(mon.ec.ir.b.DEFAULT/str(i)/'v1/experimental_head.pt') for i in range(5)],
        code=sha256(__file__),threads=4,skip=False,int8=False,primary='first delivery before contact',
        censor='after first alarm or first completed tick reaching contact wall time'))
    paired=[]
    encoder=None
    try:
        for item in schedule:
            k=item['key']
            contact=item['contact']
            candidate=cp.audit(item,cp.ROOT/k,next(v['crowd'] for v in read(cp.cp.cc.ROOT/'results.json') if v['key']==k))
            path=ROOT/(k+'.json')
            if not path.exists():
                if encoder is None:
                    encoder=mon.Encoder(4)
                stream=online(Path(item['video']),*models[item['fold']],encoder)
                try:
                    rows=observe(stream,contact)
                finally:
                    stream.close()
                write_json(path,rows)
            result=audit(read(path),contact,baseline[k])
            pair=dict(key=k,fold=item['fold'],contact=contact,crowd=candidate['status'],
                      crowd_lead=candidate['lead'],**result)
            print('PAIR',pair,flush=True)
            paired.append(pair)
    finally:
        if encoder is not None:
            encoder.close()
    report={k:dict(Counter(r[k] for r in paired)) for k in ('status','crowd','frozen_frame_status')}
    report['decisions']=sum(r['decisions'] for r in paired)
    write_csv(ROOT/'paired.csv',paired)
    write_json(ROOT/'summary.json',report)
    print(report)


if __name__=='__main__':
    main()
