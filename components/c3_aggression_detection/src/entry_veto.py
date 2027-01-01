"""Post-hoc motion-burst veto. Keep this separate from the original hypotheses."""
import math
from src import entry_burst as b
from src.foundation_io import write_csv, write_json, sha256

OUT = b.ROOT / 'veto'


def accept(transition, stats):
    return bool(transition and stats and not stats['burst'])


def replay(info):
    alarms = []
    last = -math.inf
    for row in info:
        t = row['t']
        if t <= last:
            raise ValueError('Invalid clock')
        last = t
        s = b.evidence(row['series'])
        if s != row['stats']:
            raise ValueError('Changed motion evidence')
        if accept(row['transition'],s) and (not alarms or t-alarms[-1]>=5-1e-9):
            alarms.append(t)
    return alarms


def run():
    src = b.ROOT/'records.json'
    data = b.read(src)
    pos = [r for r in data if r['cohort']=='fight']
    neg = [r for r in data if r['cohort'] in ('main','extra','fresh')]
    other = [r for r in data if r['cohort']=='actor_only']
    if (len(pos),len(neg),len(other))!=(26,68,19):
        raise ValueError('Roster')
    for r in data:
        r['veto'] = replay(r['info'])
        if [v['t'] for v in r['info']] != sorted(set(r['actor']+r['V1'])):
            raise ValueError('Missing decision')
    summary = []
    for m in ('V1','reference','turnover','transition_burst','veto'):
        leads = [r['contact']-r[m][0] for r in pos if r[m]]
        seconds = sum(r['seconds'] for r in neg)
        same_seconds = sum(max(0,r['contact']-3) for r in pos)
        same = sum(t<r['contact']-3 for r in pos for t in r[m])
        alarms = sum(len(r[m]) for r in neg)
        partial = [r for r in neg if r['key']!='n_158_0_0_1_0']
        hit = sum(1<=v<=3 for v in leads)
        summary.append(dict(method=m,hits=hit,recall=hit/len(pos),premature_first=sum(v>3 for v in leads),
            silent=len(pos)-len(leads),delay100=sum(1.1<=v<=3.1 for v in leads),
            delay200=sum(1.2<=v<=3.2 for v in leads),alarms=alarms,rate=alarms*3600/seconds,
            remove_corrupt=sum(len(r[m]) for r in partial)*3600/sum(r['seconds'] for r in partial),
            premature_total=same,premature_seconds=same_seconds,premature_per_hour=same*3600/same_seconds,
            combined_off_target_rate=(same+alarms)*3600/(seconds+same_seconds)))
    write_csv(OUT/'summary.csv',summary)
    write_json(OUT/'decisions.json',dict(source=sha256(src),code=sha256(__file__),
        posthoc=True,control_seconds=seconds,extra_actor_only=sum(len(r['veto']) for r in other),
        records=[dict(key=r['key'],contact=r['contact'],alarms=r['veto'],cohort=r['cohort']) for r in data]))
    print((OUT/'summary.csv').read_text())


if __name__=='__main__':
    run()
