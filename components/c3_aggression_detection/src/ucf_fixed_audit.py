"""Independent arithmetic and trace integrity checks for the 30 fps transfer pilot."""
from pathlib import Path
import json
import math
from src.foundation_io import sha256,read_csv,write_json,write_csv

ROOT=Path('outputs/ucf_fixed_transfer_20261224')
REF=Path('outputs/bout_20261223/forecast/watch/union/person_support/overlap/crowd/paced')
METHODS=('v1','plain','crowd','all')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def audit(row,trace):
    end=row['end']
    positive=row['onset'] is not None
    if row['fps']!=30 or (positive and end!=row['onset']):
        raise ValueError('Clock')
    # Every twelfth frame, with the onset frame explicitly excluded.
    expected=[idx/30 for idx in range(0,round(end*30),12)]
    if [r['t'] for r in trace]!=expected:
        raise ValueError('Unexpected decision timestamp')
    if any(type(r[k])!=bool for r in trace for k in METHODS):
        raise ValueError('Invalid flags')
    subset=[r for r in trace if not positive or 1<=end-r['t']<=3]
    out=dict(key=row['key'],positive=positive,seconds=end,ticks=len(trace),window=len(subset),
        support=sum(r['support'] for r in subset),actor=sum(r['actor'] for r in subset),
        watch=sum(r['watch'] for r in subset),appearance=sum(r['appearance']>.5 and r['margin']>0 for r in subset))
    for k in METHODS:
        alerts=[x['t'] for x in trace if x[k]]
        out[k]=int(bool(alerts) and 1<=end-alerts[0]<=3) if positive else len(alerts)
    return out


def main():
    plan=read(ROOT/'plan.json')
    old=read(REF/'plan.json')
    baseline=read(REF/'paired_v1/plan.json')
    weights=next(r for r in old['rows'] if r['fold']==0)
    if (plan['fold']!=0 or plan['v1']!=baseline['heads'][0] or plan['policy']!=old['policy']
            or plan['code']!=sha256(Path(__file__).with_name('ucf_fixed_transfer.py'))
            or any(plan[k]!=weights[k] for k in ('actor','forecast'))
            or sha256(Path('outputs/first_contact_full_v1/vjepa21_encoder_range.safetensors'))!=baseline['encoder']):
        raise ValueError('Artifact mismatch')
    rows=[]
    digests={}
    for item in plan['items']:
        p=ROOT/(item['key']+'.json')
        if sha256(item['video'])!=item['digest'] or item['digest'] in digests:
            raise ValueError('Source mismatch')
        digests[item['digest']]=sha256(p)
        rows.append(audit(item,read(p)))
    normal=[r for r in rows if not r['positive']]
    fight=[r for r in rows if r['positive']]
    seconds=sum(r['seconds'] for r in normal)
    summary=read_csv(ROOT/'summary.csv')
    if (len(normal),len(fight))!=(20,4) or {r['method'] for r in summary}!=set(METHODS):
        raise ValueError('Cohort')
    for r in summary:
        k=r['method']
        if (sum(x[k] for x in fight)!=int(r['timely']) or sum(x[k] for x in normal)!=int(r['alarms'])
             or not math.isclose(float(r['seconds']),seconds)):
            raise ValueError('Metric mismatch')
    meta=dict(fight_ticks=sum(r['ticks'] for r in fight),control_ticks=sum(r['ticks'] for r in normal),
         warning_ticks=sum(r['window'] for r in fight),seconds=seconds,
         poisson_upper95_if_zero=-math.log(.05)*3600/seconds)
    write_csv(ROOT/'stages.csv',rows)
    write_json(ROOT/'verification.json',dict(code=sha256(__file__),checksums=digests,**meta))
    print(meta)


if __name__=='__main__':
    main()
