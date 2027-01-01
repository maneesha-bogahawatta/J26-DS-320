"""Audit the first alarm independently, including a fixed delivery-delay sensitivity."""
import math
from src.foundation_io import write_csv, write_json
from src.direction_trial import ROOT, raw


def outcome(row,delay=0.):
    t = row['contact_s']
    if t is None:
        return 'control'
    if not row['warnings']:
        return 'silent'
    lead = t-row['warnings'][0]-delay
    return 'early' if lead>3 else 'timely' if lead>=1 else 'late'


def paired(a,b):
    new,lost = len(a-b),len(b-a)
    n = new+lost
    p = min(1.,2*sum(math.comb(n,i) for i in range(min(new,lost)+1))/(2**n))
    return dict(gains=new,losses=lost,descriptive_p=p)


def run():
    out = ROOT/'evidence'
    baseline = raw.read(ROOT/'checks/results.json')['records']['V1_all']
    expected = {x['source']:(x['fold'],x['start_s'],x['end_s'],x['contact_s']) for x in baseline}
    reference = {x['source'] for x in baseline if outcome(x)=='timely'}
    results,details = [],[]
    for family,path in [('direction','direction/comparison'),('initial','student/comparison'),
                        ('fusion','checks/results'),('motion','motion_check/results')]:
        study = raw.read(ROOT/(path+'.json'))
        for name,rows in study['records'].items():
            if len(rows)!=53 or expected!={x['source']:(x['fold'],x['start_s'],x['end_s'],x['contact_s']) for x in rows}:
                raise ValueError('Unpaired recording')
            timely = {x['source'] for x in rows if outcome(x)=='timely'}
            seconds = sum(x['end_s']-x['start_s'] for x in rows if outcome(x)=='control')
            count = sum(len(x['warnings']) for x in rows if outcome(x)=='control')
            premature = sum(t<x['contact_s']-3 for x in rows if x['contact_s'] is not None for t in x['warnings'])
            stats = study['summary'][name]
            if (len(timely),count,premature)!=(stats['timely'],stats['false_alarms'],stats['pre_window_alarms']):
                raise ValueError('Invalid counts')
            results.append(dict(family=family,model=name,first_timely=len(timely),events=26,
                controls=27,control_s=seconds,control_alarms=count,control_per_hour=3600*count/seconds,
                premature_first=stats['premature'],premature_total=premature,late=stats['late'],silent=stats['silent'],
                **paired(timely,reference),
                **{f'timely_delay_{ms}ms':sum(outcome(x,ms/1000)=='timely' for x in rows)
                   for ms in (100,250,500)}))
            if (family,name) in {('fusion','V1_all'),('fusion','union_change_context'),('motion','contrast_centroid')}:
                for r in rows:
                    first = r['warnings'][0] if r['warnings'] else None
                    details.append(dict(model=name,source=r['source'],fold=r['fold'],contact_s=r['contact_s'],
                        first_s=first,outcome=outcome(r),warnings=len(r['warnings']),duration_s=r['end_s']-r['start_s'],
                        lead_s=r['contact_s']-first if first is not None and r['contact_s'] is not None else None))
    write_csv(out/'arms.csv',results)
    write_csv(out/'per_source.csv',details)
    traces = raw.read(ROOT/'checks/traces.json')['pos_010_small']
    demo = raw.read(ROOT/'raw_010.json')
    prefix = [r for r in demo['records'] if r['time_s']<expected['pos_010_small'][3]]
    assert [r['time_s'] for r in prefix]==traces['times']
    error = max(abs(r['score']-s) for r,s in zip(prefix,traces['change'],strict=True))
    if error>1e-8:
        raise ValueError('Raw replay drift')
    write_json(out/'raw_replay.json',dict(max_error=error,samples=len(prefix),
               warnings=[r['time_s'] for r in prefix if r['warning']],first_contact=expected['pos_010_small'][3]))
    for m in results:
        if m['model'] in ('V1_all','union_change_context','contrast_centroid'):
            print(m)


if __name__=='__main__':
    run()
