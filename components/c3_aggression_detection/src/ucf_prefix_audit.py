"""Separate early peaks, target-window coverage, and actual first-alarm results."""
from collections import Counter
from src import ucf_prefix_compare as case
from src.foundation_io import read_csv,write_csv,write_json,sha256

OUT,read=case.OUT,case.read


def compare(seq,end):
    target=[s for t,s in seq if s is not None and 1<=end-t<=3]
    earlier=[s for t,s in seq if s is not None and end-t>3]
    return dict(target_n=len(target),before_n=len(earlier),target=max(target,default=None),
                early=max(earlier,default=None),usable=sum(s is not None for t,s in seq))


def run():
    methods=['guard','concept','v1']
    reports={name:{r['key']:r for r in read(OUT/name/'report.json')} for name in methods}
    roster=list(case.inventory())
    if len(roster)!=14 or any(set(report)!={x[0] for x in roster} for report in reports.values()):
        raise ValueError('Incomplete roster')
    details=[]
    for key,path,digest,end,times in roster:
        r={name:reports[name][key] for name in methods}
        if any(v['digest']!=digest or v['proxy']!=end for v in r.values()):
            raise ValueError('Paired identity')
        guard=read_csv(OUT/'guard'/key/'trace.csv')
        v1=read(OUT/'v1'/(key+'.json'))['trace']
        if case.verify(guard,times,'branch')!=r['guard']['first'] or case.verify(v1,times,'candidate')!=r['v1']['first']:
            raise ValueError('First alarm')
        if sha256(OUT/'concept'/(key+'.npz'))!=r['concept']['hash']:
            raise ValueError('Cache hash')
        row=dict(key=key,proxy=end,ticks=len(times),target_ticks=sum(1<=end-t<=3 for t in times),
                 neighbours=r['concept']['neighbours'],**{name:r[name]['status'] for name in methods})
        for name,values in [('v1',[(x['t'],x['smoothed']) for x in v1]),
                            ('motion',[(float(x['t']),float(x['score']) if x['score'] else None) for x in guard])]:
            row.update({name+'_'+k:v for k,v in compare(values,end).items()})
        row.update(concept_target=r['concept']['target'],concept_early=r['concept']['early'],
                   proposals=sum(bool(x['margin']) for x in guard))
        details.append(row)
    summary={name:dict(Counter(row[name] for row in details)) for name in methods}
    summary.update({field:sum(r[field] for r in details) for field in
                    ('ticks','target_ticks','v1_target_n','v1_usable','motion_target_n','motion_usable','proposals')})
    for name in ('concept','v1','motion'):
        pairs=[(r[name+'_target'],r[name+'_early']) for r in details]
        available=[(a,b) for a,b in pairs if a is not None and b is not None]
        summary[name+'_rank']=dict(covered=sum(a is not None for a,b in pairs),comparable=len(available),
                                    target_stronger=sum(a>b for a,b in available))
    write_csv(OUT/'comparison.csv',details)
    write_json(OUT/'comparison.json',summary)
    print(summary)


if __name__=='__main__':
    run()
