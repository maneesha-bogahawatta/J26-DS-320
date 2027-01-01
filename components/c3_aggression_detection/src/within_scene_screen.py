"""Screen frozen score timelines for within-recording pre-contact escalation."""
import argparse
import csv
import json
from pathlib import Path


def screen(root):
    result=json.loads((root/'comparison.json').read_text())
    rows=[]
    for cohort in ('expanded','coldstart'):
        by_source={}
        with (root/(cohort+'_scores.csv')).open(newline='') as handle:
            for item in csv.DictReader(handle):
                if item['score']:
                    by_source.setdefault(item['source'],[]).append((float(item['t_s']),float(item['score'])))
        sources=result['diagnostics'][cohort]['interaction']['sources']
        for source in sources:
            if source['contact_s'] is None:
                continue
            contact=float(source['contact_s']); timeline=by_source.get(source['source'],[])
            near=[v for t,v in timeline if contact-3<=t<=contact-1]
            far=[v for t,v in timeline if t<contact-6]
            rows.append(dict(source=source['source'],contact_s=contact,
                near_count=len(near),far_count=len(far),
                near_max=max(near) if near else None,
                far_max=max(far) if far else None,
                escalation=(max(near)-max(far)) if near and far else None))
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('outputs/interaction_retrained_v1/fit'))
    args=parser.parse_args()
    print(json.dumps(screen(args.root),indent=2))
