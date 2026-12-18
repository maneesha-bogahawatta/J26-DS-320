"""Post-hoc outcome audit of archived XD data only. No fitting or tuning."""
from pathlib import Path
import json
import math
import numpy as np

ROOT = Path('outputs/xd_external_20261217')


def tail(probabilities, observed):
    pmf = np.array([1.])
    for p in probabilities:
        pmf = np.convolve(pmf, [1-p, p])
    return float(pmf[observed:].sum())


def timely(row, time):
    return bool(row['warnings']) and 1-1e-8 <= time-row['warnings'][0] <= 3+1e-8


def study(rows):
    pos = [r for r in rows if r['proxy_time_s'] is not None]
    neg = [r for r in rows if r['proxy_time_s'] is None]
    hits, probabilities, sizes = set(), [], []
    for r in pos:
        t = r['proxy_time_s']
        if timely(r,t):
            hits.add(r['source'])
        pool = [q for q in neg if q['end_s'] >= t and q['start_s']==0]
        if not pool:
            raise ValueError('No matched negative')
        probabilities.append(sum(timely(q,t) for q in pool)/len(pool))
        sizes.append(len(pool))
    durations = np.array([r['end_s']-r['start_s'] for r in neg])
    counts = np.array([len(r['warnings']) for r in neg])
    rng = np.random.default_rng(17122026)
    samples = rng.integers(len(neg),size=(20000,len(neg)))
    rates = counts[samples].sum(1)*3600/durations[samples].sum(1)
    return hits,dict(timely=len(hits),events=len(pos),mean_placebo_hits=sum(probabilities),
        reference_tail=tail(probabilities,len(hits)),eligible_control_range=[min(sizes),max(sizes)],
        alarms_per_hour=float(counts.sum()*3600/durations.sum()),
        source_bootstrap_95=np.quantile(rates,[.025,.975]).tolist())


def run():
    result=json.loads((ROOT/'comparison.json').read_text())
    roster={r['key']:r for r in json.loads((ROOT/'external.json').read_text())}
    union=set()
    report=dict(dataset=result['dataset'],verified_contact=False,models={})
    for name, model in result['models'].items():
        rows=model['records']
        if len(rows)!=len(roster) or {r['source'] for r in rows}!=set(roster):
            raise ValueError('Roster mismatch')
        for r in rows:
            source=roster[r['source']]
            if r['proxy_time_s']!=source['onset'] or r['end_s']!=source['end'] or r['start_s']!=0:
                raise ValueError('Time mismatch')
            r['kind']='xd_segment_proxy'
        hits,stats=study(rows)
        if len(hits)!=model['summary']['timely'] or not math.isclose(stats['alarms_per_hour'],model['summary']['per_hour']):
            raise ValueError('Count mismatch')
        union.update(hits)
        report['models'][name]=stats
    n=sum(r['onset'] is not None for r in roster.values())
    report.update(unique_timely=len(union),positive_sources=n,minimum_for_target=int(.1333*n)+1)
    print(json.dumps(report,indent=2))
    (ROOT/'comparison_xd_corrected.json').write_text(json.dumps(result,indent=2)+'\n')
    (ROOT/'negative_control.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    run()
