"""Disentangle next-pair selection, action type, timing, and proposal confirmation."""
from collections import defaultdict
import numpy as np
from src import dyad_confirm as cf,dyad_audit as audit
from src.foundation_io import read_csv,write_json,sha256

dr=cf.dr
OUT=audit.OUT/'separation'


def compare(samples,positive,negative):
    scores={}
    for name,rows in samples.items():
        x=np.asarray([v for c,v in rows if c==positive])
        y=np.asarray([v for c,v in rows if c==negative])
        if not len(x) or not len(y):
            continue
        d=x[:,None]-y[None]
        scores[name]=float(np.mean((d>0)+.5*(d==0)))
    return dict(n=len(scores),mean=float(np.mean(list(scores.values()))),scores=scores)


def discriminate():
    data=dr.study.sup.prepare()
    result=defaultdict(lambda:defaultdict(list))
    for i in (0,1):
        model=dr.read(dr.study.OUT/f'scene{i}.json')
        for k,record in data.items():
            if record['scene']!=i:
                continue
            if k in model['train']:
                raise ValueError('Overlap')
            for r in record['rows']:
                scores=dr.dm.estimates(model,r['x'])
                for key,v in scores.items():
                    result[key][k].append((r['kind'],v))
    return {kind:{n:compare(records,'physical',kind) for n,records in result.items()}
            for kind in ('social','quiet','other')}


def ablate():
    data,extra=dr.rp.streams()
    source=dr.read(cf.OUT/'results.json')['records']
    checks=read_csv(cf.OUT/'checks.csv')
    keyed={(r['source'],float(r['t'])):r for r in checks}
    if set(keyed)!={(k,t) for k,r in data.items() for t in r['raw']}:
        raise ValueError('Decision list mismatch')
    modes={}
    for k,r in data.items():
        for proposal in ('V1','actor'):
            for rule in ('entry','pair','either'):
                def accept(t):
                    rec=keyed[k,t]
                    if rule=='either':
                        return rec['entry']=='True' or rec['pair']=='True'
                    return rec[rule]=='True'
                row=dr.OLD.teacher_replay.replay_row(r['row'],[r[proposal]],accept)
                name=proposal.lower()+'_'+rule
                if rule=='either' and row['warnings']!=next(v for v in source[name] if v['source']==k)['warnings']:
                    raise ValueError('Reproduction failed')
                modes.setdefault(name,[]).append(row)
    plan=dr.plan_sources()[0]
    roster,_=dr.OLD.base.dt.b.split_plan()
    ref={k for k,v in data.items() if dr.OLD.audit.outcome(v['row'])=='timely'}
    stats={}
    for mode,rr in modes.items():
        main=[r for r in rr if r['source'] not in extra]
        check=dr.OLD.base.dt.audit(main,plan,roster)
        s=dr.OLD.audit.first_stats(main,ref)
        if check['timely']!=s['timely']:
            raise ValueError('Recount')
        stats[mode]=dict(s,extra=sum(len(r['warnings']) for r in rr if r['source'] in extra))
    return dict(records=modes,stats=stats,posthoc=True)


if __name__=='__main__':
    dr.model()
    d=discriminate()
    a=ablate()
    write_json(OUT/'diagnoses.json',dict(scores=d,alarms=a,script=sha256(__file__)))
    for c,m in d.items():
        print(c,[(n,s['n'],round(s['mean'],4)) for n,s in m.items()])
    for k,s in a['stats'].items():
        print(k,s['timely'],s['pre_window_alarms'],s['false_alarms'],s['extra'])
