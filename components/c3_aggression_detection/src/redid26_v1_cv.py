"""CPU comparison using the recorded residual study splits and full prefixes."""
import argparse
from functools import partial
from pathlib import Path
import torch
from src import provisional_cpu_trial as trial, crossfit_cpu as study
from src.redid26_inputs import ROOT, SOURCE, raw
from src.redid26_study import partitions
from src.redid26_v1_inputs import WORK

P=trial.p
PREV=ROOT/'study'
DEFAULT=ROOT/'v1_cv'


def split_plan():
    rows=raw.read(ROOT/'roster.json')
    plan=raw.read(PREV/'plan.json')
    if plan['source']!=raw.sha256(SOURCE) or plan['splits']!=[list(s) for s in partitions(rows)]:
        raise ValueError('Original split changed')
    return {r['key']:r for r in rows},plan['splits']


def fights(split):
    return tuple([k for k in ids if k.startswith('pos_')] for ids in split[:3])


def verify_ids(head,fold):
    fit,dev,test=map(set,fold)
    for name,expected in [('fit_ids',fit),('dev_ids',dev)]:
        actual={k for k in head[name] if k.startswith('pos_')}
        if actual!=expected or actual&test:
            raise ValueError('Contamination in '+name)


def train(out):
    roster,splits=split_plan()
    out.mkdir(parents=True,exist_ok=False)
    raw.write_json(out/'protocol.json',dict(split_sha=raw.sha256(PREV/'plan.json'),
                   residual_sha=raw.sha256(PREV/'results.json'),v1_sha=raw.sha256(study.data.V1/'experimental_head.pt')))
    _,original=study.previous.load_model(study.data.V1)
    for i,split in enumerate(splits):
        fold=fights(split)
        root=out/str(i)
        for folder,augmentation in [('teacher',None),('v1',partial(trial.augment,teacher_root=root/'teacher'))]:
            torch.manual_seed(42)
            P.run(root/folder,True,augment=augmentation,fit_only=True,contact_fold=fold)
            _,head=study.previous.load_model(root/folder)
            verify_ids(head,fold)
        if i==0:
            for field in ('fit_ids','dev_ids','threshold'):
                if original[field]!=head[field]:
                    raise ValueError('V1 reproduction mismatch '+field)
            for k,tensor in original['state'].items():
                torch.testing.assert_close(head['state'][k],tensor,rtol=1e-4,atol=1e-5)
        raw.write_json(root/'receipt.json',dict(sha=raw.sha256(root/'v1/experimental_head.pt'),
             held=fold[2],teacher=raw.sha256(root/'teacher/experimental_head.pt')))
        print('Fitted',i,len(fold[0]),len(fold[1]),len(fold[2]),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=DEFAULT)
    args=parser.parse_args()
    torch.set_num_threads(4)
    train(args.out)
