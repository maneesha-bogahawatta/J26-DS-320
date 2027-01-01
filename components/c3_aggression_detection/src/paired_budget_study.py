"""CPU-only paired study. Select once on development, then audit the frozen choice."""
import argparse
import json
from pathlib import Path
import torch
from src import crossfit_cpu as x

p = x.p


class Pair(torch.nn.Module):
    def __init__(self, first, second, mix):
        super().__init__()
        self.first, self.second, self.mix = first, second, mix

    def forward(self, z):
        return self.first(z).lerp(self.second(z), self.mix)


def cohort(states):
    locked = {r['video_id']:r for r in p.load_locked(p.LOCKED) if r['split']=='train'}
    blocked = {k for state in states for k in state['fit_ids']}
    for folder in [x.ROOT,x.data.V1]:
        blocked.update(x.read(folder/'provisional.json')['source_ids'])
    groups = set()
    contexts,folder,receipt = x.bundle(p.BASE,'colab_bundle/gpu_inputs','cpu128_embeddings')
    batches = []
    selected = []
    for c in contexts:
        if c['role'] != 'dev':
            continue
        key = c['video_id']
        row = locked[key]
        t = x.first(row)
        if t is not None and t-c['start']<3:
            continue
        if (c['group']!=row['leakage_group'] or c['group'] in groups or key in blocked
                or t!=c['onset'] or (t is None and not key.startswith('n_'))):
            raise ValueError('Invalid development group or clock')
        groups.add(c['group'])
        selected.append(c)
    batches.append((selected,folder,receipt))
    clips,folder,receipt = x.bundle(x.previous.ROOT)
    safe = [c for c in clips if c['role']=='fit' and c['category']=='NonFight']
    if len(safe)!=8 or any(c['video_id'] in blocked or c['group'] in groups for c in safe):
        raise ValueError('Auxiliary source conflict')
    for c in safe:
        c['onset'] = None
    batches.append((safe,folder,receipt))
    return batches


def screen(heads,states,strict=False):
    batches = cohort(states)
    contexts = [c for batch,_,_ in batches for c in batch]
    labels = {c['video_id']:dict(contact_s=c['onset'],kind='development_proxy',
                                 frame_interval_s=0.) for c in contexts}
    with torch.no_grad():
        logits = []
        for batch,folder,receipt in batches:
            for c in batch:
                indices,matrix = p.features_for(c,folder,receipt,pose=False)
                a,b = [head(torch.from_numpy(matrix)) for head in heads]
                logits.append((indices,a,b))
    choices = []
    for mix in (.25,.5,.75,1.):
        scores = []
        for c,(indices,a,b) in zip(contexts,logits,strict=True):
            values = [None]*len(c['records'])
            for i,val in zip(indices,a.lerp(b,mix).sigmoid().tolist(),strict=True):
                values[i]=val
            scores.append(values)
        for width,hits in [(3,2),(3,3),(4,3),(4,4),(5,4),(5,5)]:
            config = dict(confirmation_window=width,minimum_hits=hits)
            grid = []
            for step in range(45,101 if strict else 100):
                summary,_ = p.replay(contexts,scores,labels,step/100,scene_identity=True,policy_config=config)
                audit = p.first_warning_audit(summary)
                stable = sum(r['timely'] and 1.1<=r['first_lead_s']<=2.9 for r in audit['sources'])
                grid.append(dict(mix=mix,threshold=step/100,trial_config=config,timely=audit['timely'],
                                 stable=stable,early=audit['premature'],alarms=summary['negative_false_alarms']))
            for i in range(2,len(grid)-2):
                region = grid[i-2:i+3]
                if strict and (grid[i]['threshold'] < max(s['threshold'] for s in states)
                               or any(r['early'] for r in region)):
                    continue
                if not any(r['alarms'] for r in region):
                    choices.append(dict(**grid[i],worst=min(r['timely'] for r in region),
                                        total=sum(r['timely'] for r in region)))
    if not choices:
        raise ValueError('No qualifying development choices')
    selected = max(choices,key=lambda r:(r['worst'],r['stable'],r['timely'],-r['early'],r['total'],r['threshold']))
    if strict and not selected['timely']:
        selected = min(choices,key=lambda r:r['threshold'])
    return dict(selected=selected, eligible=len(choices),sources=sorted(labels),
                positives=sum(c['onset'] is not None for c in contexts),
                control_s=sum(c['end']-c['start'] for c in contexts if c['onset'] is None))


def main(out,strict=False):
    out.mkdir(parents=True,exist_ok=False)
    roots = [x.data.V1,x.ROOT]
    heads,states = zip(*(x.previous.load_model(r) for r in roots))
    result = screen(heads,states,strict)
    result['strict'] = strict
    result['input_hashes'] = [p.sha256(r/'experimental_head.pt') for r in roots]
    p.write_json(out/'selection.json',result)
    print('Dev:',result['positives'],result['control_s'],result['selected']['timely'],flush=True)
    frozen = json.loads((out/'selection.json').read_text())
    choice = frozen['selected']
    state = dict(choice,fit_ids=sorted(set(states[0]['fit_ids']+states[1]['fit_ids'])),
                 dev_ids=frozen['sources']+states[0]['dev_ids']+states[1]['dev_ids'])
    head = Pair(*heads,choice['mix']).eval()
    x.evaluate(True,candidate=(head,state),destination=out/'comparison.json')
    report = x.read(out/'comparison.json')
    prior = x.read(x.ROOT/'comparison.json')
    for name in ('V1','crossfit'):
        if report[name]!=prior[name]:
            raise ValueError('Reference results changed')
    for dataset,entry in report['trial'].items():
        ids = [r['source'] for r in entry['records']]
        if ids!=[r['source'] for r in report['V1'][dataset]['records']] or set(ids)&set(state['dev_ids']):
            raise ValueError('Unpaired or overlapping evaluation')
    print('Paired reference checks passed')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('outputs/paired_budget_v1'))
    torch.set_num_threads(4)
    parser.add_argument('--strict',action='store_true')
    args=parser.parse_args()
    main(args.out,args.strict)
