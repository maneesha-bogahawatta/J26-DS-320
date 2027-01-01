"""Diagnostic limits of first crossings. Does not select or export a threshold."""
import json
from collections import Counter
from src.phase6_metrics import OUT
from src.foundation_io import write_json, sha256


def interval(row, mode):
    c = row['contact']
    early, target = [], []
    for t,v in zip(row['times'],row['scores'][mode],strict=True):
        if v is None or c-t < 1:
            continue
        (early if c-t>3 else target).append(v)
    if not target:
        return None
    left, right = max(early,default=float('-inf')), max(target)
    return (left,right) if left < right else None


def overlap(intervals):
    # Half-open intervals [left,right). Tied end points leave before starts.
    points = sorted((t,d) for a,b in intervals for t,d in ((a,1),(b,-1)))
    peak = active = 0
    for _,d in points:
        active += d
        peak = max(peak,active)
    return peak


def audit(rows, mode):
    groups = {}
    reasons = Counter()
    for row in rows:
        if row['contact'] is None:
            continue
        pair = interval(row,mode)
        group = groups.setdefault(row['fold'],[])
        if pair is None:
            reasons['impossible']+=1
        else:
            group.append(pair)
            reasons['too_low' if pair[0]>0 else 'too_high' if pair[1]<=0 else 'hit']+=1
    return dict(counts=dict(reasons),fold_ceiling=sum(overlap(v) for v in groups.values()),
                individual_ceiling=sum(map(len,groups.values())))


if __name__=='__main__':
    source = OUT/'scores.json'
    rows = json.loads(source.read_text())['rows']
    result = {m:audit(rows,m) for m in ('matched','relative')}
    print(result)
    write_json(OUT/'ceiling.json',dict(results=result,code=sha256(__file__),source=sha256(source)))
