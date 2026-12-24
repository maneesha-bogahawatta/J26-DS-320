"""Post-hoc transfer of the existing CLIP confirmation rule to motion proposals."""
from src import local_contrast_trial as lc
from src.foundation_io import sha256,write_json,write_csv

ROOT=lc.ROOT/'confirmation'
read=lc.read


def confirm(proposals,signals):
    # Use only the current signal and, for persistence, one prior observation.
    active=[]
    sustained=[]
    previous=None
    seen=set()
    for t,scene,_,appearance,margin in signals:
        if previous and t<=previous[0]:
            raise ValueError('Nonmonotonic time')
        good=appearance>.5 and margin>0
        if t in proposals:
            seen.add(t)
            if good:
                active.append(t)
                if previous and previous[1]==scene and t-previous[0]<=.6 and previous[2]:
                    sustained.append(t)
        previous=t,scene,good
    if seen!=set(proposals):
        raise ValueError('Missing proposal')
    return dict(confirmed=active,sustained=sustained)


def main():
    path=lc.ROOT/'events.json'
    ref=lc.trial.cc.fusion.ROOT/'events.json'
    records=read(path)
    bank={r['key']:r for r in read(ref)}
    write_json(ROOT/'plan.json',dict(code=sha256(__file__),source=sha256(path),
        visual=sha256(ref),primary='confirmed',secondary='sustained',exploratory=True))
    for r in records:
        v=bank[r['key']]
        if v['fold']!=r['fold']:
            raise ValueError('Fold mismatch')
        accepted=confirm(r['relative'],v['signals'])
        r.update(accepted)
        for k,alarms in accepted.items():
            r['union_'+k]=lc.trial.union(r['crowd'],alarms)
    table=[lc.trial.first_hits(records,k) for k in ('crowd','confirmed','sustained','union_confirmed','union_sustained')]
    write_json(ROOT/'events.json',records)
    write_csv(ROOT/'summary.csv',table)
    print(table)


if __name__=='__main__':
    main()
