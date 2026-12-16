"""Independent recount and concise Markdown summary of the CPU comparison."""
import argparse
from pathlib import Path
import math
from src.redid26_v1_cv import DEFAULT, raw, split_plan


def recount(records, splits, roster):
    events=hits=alerts=0
    seconds=0.
    seen=set()
    for r in records:
        key=r['source']
        fold=r['fold']
        fit,dev,test,ctrl=splits[fold]
        if key in seen or key in fit+dev or key not in test+ctrl:
            raise ValueError('Repeated source or training overlap')
        seen.add(key)
        if r['warnings']!=sorted(set(r['warnings'])):
            raise ValueError('Repeated or unordered warning')
        if roster[key]['onset'] is None:
            seconds+=roster[key]['end']
            alerts+=len(r['warnings'])
        else:
            events+=1
            hits+=int(bool(r['warnings']) and 1<=roster[key]['onset']-r['warnings'][0]<=3)
    if events!=26 or len(seen)!=44:
        raise ValueError('Incomplete evaluation')
    return dict(timely=hits,recall=hits/events,control_seconds=seconds,
                false_alarms=alerts,per_hour=3600*alerts/seconds)


def report(folder):
    roster,splits=split_plan()
    d=raw.read(folder/'comparison.json')
    s=d['summary']
    assignments=[]
    for name in ('V1','Residual'):
        records=d['records'][name]
        assignments.append({r['source']:r['fold'] for r in records})
        for key,value in recount(records,splits,roster).items():
            if not math.isclose(s[name][key],value):
                raise ValueError('Recount mismatch')
    if assignments[0]!=assignments[1]:
        raise ValueError('Unpaired sources')
    lines=['# Re-DID | Five-fold CPU study | 17 December 2026','',
           'The same 26 fights and 18 controls were evaluated out of sample for both methods. Only the first warning counted. All 26 fights contributed once to the pooled recall. The paired control exposure was 793.05 seconds (13 minutes 13 seconds), including two Re-DID dancing clips and 16 CUHK Avenue normal clips.','',
           '| Model | Timely first warning | Recall | Earlier | Later | Silent | False alarms | Alarms/hour |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,r in s.items():
        lines.append(f"| {name} | {r['timely']}/26 | {r['recall']:.2%} | {r['premature']} | {r['late']} | {r['silent']} | {r['false_alarms']} | {r['per_hour']:.2f} |")
    lines.extend(['','| Fold | Fights | V1 timely | Residual timely | Control seconds | V1 alarms | Residual alarms |',
                  '|---|---:|---:|---:|---:|---:|---:|'])
    for f in d['folds']:
        a,b=f['V1']['unique'],f['Residual']['unique']
        lines.append(f"| {f['fold']+1} | {a['events']} | {a['timely']} | {b['timely']} | {a['control_seconds']:.2f} | {a['false_alarms']} | {b['false_alarms']} |")
    lines.extend(['','## Interpretation','',
        'The main comparison assigns each control to one fold deterministically for both methods. As a sensitivity check, replaying all 18 controls separately for each model fit gives the following mean rates. The five repeats do not supply additional independent footage.',''])
    for name,r in s.items():
        lines.append(f"* {name} averaged {r['mean_rate_same_controls']:.2f} false alarms/hour over five full-control replays. The main count included {r['by_control']['dancing']['alarms']} dancing and {r['by_control']['avenue']['alarms']} Avenue alarms.")
    lines.extend(['',
        'The earlier six-fight reference was the first fold with all controls. Its stored warning times matched the rerun. Neither model was evaluated on its all-data refit. V1 was refitted five times, including a separate provisional-label teacher for each fold. V1 retained its original auxiliary UBI training material. The residual comparison reused the corresponding saved fold weights. This compares the two research approaches with matched evaluation sources but different training material. No manual labels were added and no locked UBI footage was used.','',
        'Full recording prefixes began at time zero. Twenty missing V1 prefixes were rebuilt using the RGB-only input path with one continuous segment per recording. The six earlier full-prefix caches were reused. All times use the [publisher interaction boundary](https://loki.disi.unitn.it/~ReDID/). The data include dashcams and other devices. These previously examined examples cannot establish generalization to fixed CCTV, and first contact does not verify early intent.','',
        'An independent recount matched the pooled metrics. The small control sample limits rate precision. Even zero events in this exposure gives a one-sided 95% Poisson upper limit of 13.60/hour under a constant rate assumption.','',
        '[Per-source results](comparison.json) · [Source partitions](../study/plan.json) · [Training provenance](protocol.json)'])
    (folder/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Paired recount matched.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=DEFAULT)
    report(parser.parse_args().out)
