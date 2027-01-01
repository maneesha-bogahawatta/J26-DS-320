"""Post-hoc complementarity audit. No tuning, threshold changes or model updates."""
import json
from pathlib import Path
from src.phase6_contrast import contrast
from src.phase6_metrics import event
from src.foundation_io import write_json, sha256

ROOT = Path('outputs/movement_order_v1')


def run():
    source = ROOT/'results.json'
    data = json.loads(source.read_text())
    rows = data['rows']
    write_json(ROOT/'comparison.json',{m:contrast(rows,m) for m in data['table']})
    for row in rows:
        a = row['alarms']
        merged = []
        for t in sorted(a['motion_only_guard']+a['bag']):
            if not merged or t-merged[-1]>=5-1e-9:
                merged.append(t)
        a['union'] = merged
    report = {m:event(rows,m) for m in ('motion_only_guard','bag','union')}
    print(report['union'])
    write_json(ROOT/'union.json',dict(source=sha256(source),code=sha256(__file__),results=report))


if __name__=='__main__':
    run()
