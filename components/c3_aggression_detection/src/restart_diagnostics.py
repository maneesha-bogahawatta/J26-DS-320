"""Read-only analysis of where restart warnings were lost. No threshold selection."""
import csv
from collections import defaultdict
from statistics import mean
from src import restart_challenge as rc
from src.foundation_io import write_json,write_csv,sha256


def measure(timeline,contact):
    earlier=[r for r in timeline if 3<contact-float(r['t'])<=5]
    target=[r for r in timeline if 1<=contact-float(r['t'])<=3]
    if not target or not earlier:
        raise ValueError('Missing comparison window')
    def strength(rows):
        return max(float(r['appearance']) for r in rows)
    def count(flag):
        return sum(x[flag]=='True' for x in target)
    return dict(ticks=len(target),visible=sum(int(r['people'])>0 for r in target),
                pair=sum(int(r['people'])>=2 for r in target),
                positive_margin=sum(float(r['margin'])>0 for r in target),
                joint_support=sum(float(r['margin'])>0 and float(r['appearance'])>.5 for r in target),
                actor=count('actor'),watch=count('watch'),proposal=count('proposal'),warning=count('warning'),
                earlier_peak=strength(earlier),target_peak=strength(target),
                peak_change=strength(target)-strength(earlier))


def main():
    root=rc.ROOT
    plan=rc.read(root/'plan.json')
    if plan['player']!=sha256(rc.cp.__file__):
        raise ValueError('Player drift')
    rows=[]
    per_video=defaultdict(list)
    for item in plan['rows']:
        with (root/'selective'/item['key']/'timeline.csv').open(encoding='utf-8-sig') as f:
            seq=list(csv.DictReader(f))
        for event in item['episodes']:
            measurement=measure(seq,event['contact'])
            rows.append(dict(key=item['key'],contact=event['contact'],outside=item['outside'],**measurement))
            per_video[item['key']].append(measurement['peak_change'])
    if len(rows)!=15 or len(per_video)!=10:
        raise ValueError('Wrong roster')
    fields=('visible','pair','positive_margin','joint_support','actor','watch','proposal','warning')
    stats=dict(episodes=len(rows),sources=len(per_video),ticks=sum(r['ticks'] for r in rows),
               tick_counts={k:sum(r[k] for r in rows) for k in fields},
               episode_counts={k:sum(r[k]>0 for r in rows) for k in fields},
               larger_peak=sum(r['peak_change']>0 for r in rows),
               source_mean_change=mean(mean(v) for v in per_video.values()))
    write_csv(root/'diagnostics.csv',rows)
    write_json(root/'diagnostics.json',stats)
    print(stats)


if __name__=='__main__':
    main()
