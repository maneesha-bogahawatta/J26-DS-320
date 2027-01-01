"""Independent tally from full control traces. No fitting or model selection."""
import csv
import math
from src import long_motion_controls as run
from src.foundation_io import sha256,write_json,write_csv


def upper(count,hours):
    if type(count)!=int or count<0 or not math.isfinite(hours) or hours<=0:
        raise ValueError('Exposure')
    def cdf(mu):
        return sum(math.exp(-mu+i*math.log(mu)-math.lgamma(i+1)) for i in range(count+1))
    low,high=0.,2*count+16.
    while cdf(high)>.05:
        high*=2
    for _ in range(70):
        mid=(low+high)/2
        if cdf(mid)>.05:
            low=mid
        else:
            high=mid
    return high/hours


def tally(rows,archived,threshold,seconds):
    fired=[]
    usable=novel=passed=0
    for q,a in zip(rows,archived,strict=True):
        if any(q[k]!=a[k] for k in ('actor','watch','t')):
            raise ValueError('Upstream mismatch')
        t=float(q['t'])
        if not math.isfinite(t) or t<0 or t>=seconds:
            raise ValueError('Bad time')
        if (q['actor']=='True' or q['watch']=='True') and (q['pose']!='True' or q['rgb']!='True'):
            raise ValueError('Missing candidate evidence')
        values=[q[key] for key in ('score','reverse','static')]
        trigger=False
        if any(values):
            if not all(values) or not all(math.isfinite(float(v)) for v in values):
                raise ValueError('Malformed motion evidence')
            score,reverse,static=map(float,values)
            usable+=1
            novel+=q['novel']=='True'
            strict=score>threshold and max(reverse,static)<=0
            passed+=strict
            trigger=strict and q['novel']=='True'
        elif q['novel']=='True':
            raise ValueError('Missing tile')
        if trigger!=(q['motion']=='True'):
            raise ValueError('Threshold mismatch')
        if (trigger or q['contrast']=='True') and (not fired or t-fired[-1]>=5-1e-9):
            fired.append(t)
    return dict(ticks=len(rows),usable=usable,novel=novel,strict=passed,alarms=len(fired),events=fired)


def table(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def main():
    root=run.OUT
    plan=run.read(root/'plan.json')
    if plan['code']!=sha256(run.__file__) or plan['fold']!=0 or plan['cooldown']!=5:
        raise ValueError('Changed protocol')
    summary=run.read(root/'summary.json')
    results=[]
    for item,expected in zip(plan['rows'],summary['rows'],strict=True):
        k=item['video_id']
        path=root/(k+'.csv')
        raw=run.fast.root/k/'timeline.csv'
        if (sha256(raw)!=item['timeline'] or run.read(root/(k+'.json'))!=dict(
            trace=sha256(path),source=item['content_sha256'],plan=sha256(root/'plan.json'))):
            raise ValueError('Trace provenance')
        stats=tally(table(path),table(raw),plan['threshold'],item['duration'])
        if expected['key']!=k or stats['ticks']!=item['ticks'] or stats['events']!=expected['combined']:
            raise ValueError('Summary mismatch')
        results.append(dict(key=k,seconds=item['duration'],**stats))
    hours=sum(r['seconds'] for r in results)/3600
    n=sum(r['alarms'] for r in results)
    if len(results)!=10 or hours!=summary['hours'] or n!=summary['alarms']:
        raise ValueError('Coverage mismatch')
    rates=[(n-r['alarms'])/(hours-r['seconds']/3600) for r in results]
    audit=dict(hours=hours,alarms=n,per_hour=n/hours,poisson_upper95=upper(n,hours),
               omit_one_range=[min(rates),max(rates)],
               **{key:sum(r[key] for r in results) for key in ('ticks','usable','novel','strict')})
    write_csv(root/'coverage.csv',results)
    write_json(root/'audit.json',audit)
    print(audit)


if __name__=='__main__':
    main()
