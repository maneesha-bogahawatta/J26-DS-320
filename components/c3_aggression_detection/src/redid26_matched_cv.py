"""Offline kernel vs V1 study with identical fold-specific training targets."""
import argparse
import math
from pathlib import Path
from functools import partial
import torch
from torch import nn
from src import redid26_kernel_cv as base
from src.redid26_v1_cv import fights, verify_ids, trial

P, raw = base.P, base.raw
DEFAULT = base.ROOT/'matched_kernel_cv'


class Head(nn.Module):
    def __init__(self, state):
        super().__init__()
        for k in ('x','a','bias'):
            self.register_buffer(k, state[k])

    def forward(self, x):
        return base.kernel(base.features(x.double()), self.x) @ self.a + self.bias


class Experiment:
    schema = 'matched_kernel_cv'
    limits = None

    @staticmethod
    def collect(fit, directory, receipt, loader):
        chunks = []
        counts = [0,0]
        for c in fit:
            indices, x = loader(c, directory, receipt)
            labels = [c['records'][i]['train_target'] for i in indices]
            for cls in (0,1):
                rows = [j for j,v in enumerate(labels) if v==cls]
                if rows:
                    counts[cls] += len(rows)
                    chunks.append((cls,torch.from_numpy(x[rows]).double()))
        return chunks, dict(negative=counts[0],positive=counts[1])

    @classmethod
    def fit(cls, fit, directory, receipt, loader):
        chunks, counts = cls.collect(fit,directory,receipt,loader)
        model = base.fit_chunks(chunks,[c['video_id'] for c in fit])
        return Head(model).eval(), counts


def read_head(path):
    return torch.load(path/'experimental_head.pt',map_location='cpu',weights_only=True)


def verify(fold, original, new):
    verify_ids(new,fold)
    for k in ('fit_ids','dev_ids','source_manifest_sha256','embedding_receipt_sha256','label_status'):
        if original[k]!=new[k]:
            raise ValueError('Different '+k)
    if set(new['fit_ids']) & set(new['dev_ids']):
        raise ValueError('Overlapping training and development')


def train(out,i,split,experiment=None):
    ref=base.DEFAULT/str(i)
    r=raw.read(ref/'receipt.json')
    for name,key in [('teacher','teacher'),('v1','sha')]:
        if raw.sha256(ref/name/'experimental_head.pt')!=r[key]:
            raise ValueError('Reference changed')
    fold=fights(split)
    verify_ids(read_head(ref/'teacher'),fold)
    folder=out/str(i)
    torch.manual_seed(42)
    P.run(folder,True,augment=partial(trial.augment,teacher_root=ref/'teacher'),
          experiment=experiment or Experiment(),fit_only=True,contact_fold=fold)
    verify(fold,read_head(ref/'v1'),read_head(folder))
    if raw.read(folder/'provisional.json')!=raw.read(ref/'v1/provisional.json'):
        raise ValueError('Different provisional annotations')
    counts=raw.read(folder/'fit.json')['fit_counts']
    if counts!=raw.read(ref/'v1/fit.json')['fit_counts']:
        raise ValueError('Different training sample counts')
    print('Verified',i,counts,flush=True)
    return raw.sha256(folder/'experimental_head.pt')


def run(out,experiment=None,candidate='Matched'):
    roster,splits=base.split_plan()
    controls=base.assign(splits[0][3])
    out.mkdir(parents=True,exist_ok=False)
    refs={'V1':base.DEFAULT/'comparison.json','Kernel':base.ROOT/'kernel_cv/comparison.json'}
    if candidate!='Matched':
        refs['Matched']=DEFAULT/'comparison.json'
    frozen=[train(out,i,split,experiment) for i,split in enumerate(splits)]
    raw.write_json(out/'protocol.json',dict(folds=splits,controls=controls,checkpoint_hashes=frozen,
        reference_hashes={k:raw.sha256(p) for k,p in refs.items()},new_manual_annotations=False))
    cache=base.inputs(roster)
    first=raw.read(refs['V1'])
    second=raw.read(refs['Kernel'])
    rows={'V1':first['records']['V1'],'Kernel':second['records'],candidate:[]}
    if 'Matched' in refs:
        rows['Matched']=raw.read(refs['Matched'])['records']
    folds=[]
    for i,split in enumerate(splits):
        folder=out/str(i)
        if raw.sha256(folder/'experimental_head.pt')!=frozen[i]:
            raise ValueError('Changed checkpoint')
        s=read_head(folder)
        ids=split[2]+split[3]
        if set(ids)&set(s['fit_ids']+s['dev_ids']):
            raise ValueError('Overlapping test data')
        predictor=experiment.predict if experiment else base.predict
        data,scores=predictor(cache,ids,dict(s['state'],keys=s['fit_ids']))
        stats,records=raw.evaluate(data,scores,s['threshold'])
        base.validate(records,roster,ids)
        keys=split[2]+controls[i]
        rows[candidate].extend(dict(r,fold=i) for r in records if r['source'] in keys)
        fold=dict(fold=i,all_controls=stats)
        for name,rr in rows.items():
            chosen=[r for r in rr if r['fold']==i]
            base.validate(chosen,roster,keys)
            fold[name]=base.aggregate(chosen)
        folds.append(fold)
    summary={}
    for name,rr in rows.items():
        stats=base.aggregate(rr)
        for k,v in base.recount(rr,splits,roster).items():
            if not math.isclose(v,stats[k]):
                raise ValueError('Recount mismatch')
        summary[name]=stats
    summary[candidate]['mean_rate_same_controls']=sum(f['all_controls']['per_hour'] for f in folds)/5
    raw.write_json(out/'comparison.json',dict(summary=summary,folds=folds,records=rows[candidate],
                   previously_seen=True,independent_validation=False))
    print(summary[candidate],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=DEFAULT)
    torch.set_num_threads(4)
    run(parser.parse_args().out)
