"""Recount archived results on identical folds without fitting any model."""
from collections import Counter
from src.redid26_matched_cv import raw, base


def outcome(r):
    if not r['warnings']:
        return 'silent'
    lead = r['contact_s'] - r['warnings'][0]
    return 'premature' if lead > 3 else 'late' if lead < 1 else 'timely'


def audit():
    roster, splits = base.split_plan()
    assigned = base.assign(splits[0][3])
    results = {}
    for name, folder in [('V1',base.DEFAULT), ('Matched',base.ROOT/'matched_kernel_cv'),
                         ('Hybrid',base.ROOT/'hybrid_cv'), ('MLP',base.ROOT/'mlp_cv')]:
        records = raw.read(folder/'comparison.json')['records']
        if name == 'V1':
            records = records[name]
        for i, split in enumerate(splits):
            base.validate([r for r in records if r['fold']==i], roster, split[2]+assigned[i])
        summary = base.aggregate(records)
        for k,v in base.recount(records,splits,roster).items():
            if abs(summary[k]-v)>1e-8:
                raise ValueError('Recount mismatch')
        results[name] = {r['source']:outcome(r) for r in records if r['contact_s'] is not None}
        print(name, Counter(results[name].values()), summary['false_alarms'],summary['per_hour'])
    print(Counter((s,results['Hybrid'][k]) for k,s in results['Matched'].items()))


if __name__ == '__main__':
    audit()
