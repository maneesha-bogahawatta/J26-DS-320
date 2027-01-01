"""Hold the target windows fixed while changing the comparison population."""
import json
import numpy as np
from src.phase6_metrics import OUT, ranking
from src.foundation_io import sha256, write_json


def contrast(rows, mode):
    by_source = []
    for row in rows:
        if row['contact'] is None:
            continue
        target, earlier = [], []
        for t,z in zip(row['times'],row['scores'][mode],strict=True):
            if z is None:
                continue
            lead = row['contact']-t
            if 1<=lead<=3:
                target.append(z)
            elif lead>3:
                earlier.append(z)
        if not target or not earlier:
            continue
        def win(reference):
            return ranking([1]*len(target)+[0]*len(reference),target+reference)['auroc']
        external = [win([z for z in other['scores'][mode] if z is not None])
                    for other in rows if other['contact'] is None and other['fold']==row['fold']
                    and any(z is not None for z in other['scores'][mode])]
        if not external:
            raise ValueError('Missing within-fold controls')
        by_source.append(dict(key=row['key'],same=win(earlier),external=float(np.mean(external)),
                              fold=row['fold'],references=len(external)))
    return dict(rows=by_source,means={k:float(np.mean([r[k] for r in by_source]))
                                      for k in ('same','external')})


if __name__=='__main__':
    source = OUT/'scores.json'
    data = json.loads(source.read_text())['rows']
    result = {m:contrast(data,m) for m in ('matched','relative')}
    for m,r in result.items():
        print(m,len(r['rows']),r['means'])
    write_json(OUT/'contrast.json',dict(results=result,code=sha256(__file__),source=sha256(source)))
