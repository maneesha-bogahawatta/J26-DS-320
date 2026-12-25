"""Compare the complete paced proposal history to the frozen offline replay."""
import csv
import math
from src import contrast_delivery as d
from src.foundation_io import write_csv


def rows(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def check(trace,expected,contact):
    actual=[r for r in trace if float(r['t'])<contact and r['proposal']=='True']
    errors=[]
    for r,e in zip(actual,expected,strict=True):
        diff=abs(float(r['margin'])-float(e['expanded']))
        if (not math.isfinite(diff) or diff>1e-5 or float(r['t'])!=float(e['proposal'])
            or (r['accepted']=='True')!=(float(e['expanded'])>0)):
            raise ValueError('Proposal mismatch')
        errors.append(diff)
    frames=[float(r['t']) for r in trace if r['warning']=='True' and float(r['t'])<contact]
    alerts=[float(e['alert']) for e in expected if float(e['expanded'])>0]
    if frames!=alerts[:1]:
        raise ValueError('First alert mismatch')
    return max(errors,default=0.)


def main():
    scores=rows(d.c.n.OUT/'scores.csv')
    results=[]
    for item in d.d.prior.schedule():
        k=item['key']
        selected=[r for r in scores if r['key']==k and int(r['fold'])==item['fold']]
        if not selected:
            if not d.d.audit(item,d.d.ROOT/k,[])['match']:
                raise ValueError('Unexpected proposal')
            continue
        folder=d.ROOT/k
        d.audit(item,folder)
        trace=rows(folder/'trace.csv')
        error=check(trace,selected,item['contact'])
        results.append(dict(key=k,proposals=len(selected),max_error=error))
    if len(results)!=10:
        raise ValueError('Changed selection')
    write_csv(d.ROOT/'parity.csv',results)
    print(len(results),'matched, maximum score difference',max(r['max_error'] for r in results))


if __name__=='__main__':
    main()
