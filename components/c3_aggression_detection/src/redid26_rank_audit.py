"""Retrospective within-source ranking check. Never fits or selects a model."""
import torch
import numpy as np
from src import redid26_lda_cv as lda, redid26_mlp_cv as mlp
from src.redid26_hybrid_cv import Experiment as Hybrid
from src.redid26_matched_cv import base, raw, read_head


def auc(scores, labels):
    scores = np.asarray(scores)
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite score')
    a = scores[np.asarray(labels)==1]
    b = scores[np.asarray(labels)==0]
    if not len(a) or not len(b):
        return None
    diff = a[:,None] - b
    return float((diff>0).mean() + .5*(diff==0).mean())


@torch.no_grad()
def run(out):
    roster, splits = base.split_plan()
    cache = base.inputs(roster)
    table = {}
    for name, exp in [('matched_kernel',None),('hybrid',Hybrid),('mlp',mlp.Experiment),('lda',lda.Experiment)]:
        folder = base.ROOT/(name+'_cv')
        protocol = raw.read(folder/'protocol.json')
        if protocol['folds'] != splits:
            raise ValueError('Different splits')
        rows = {}
        for i,split in enumerate(splits):
            root = folder/str(i)
            if raw.sha256(root/'experimental_head.pt') != protocol['checkpoint_hashes'][i]:
                raise ValueError('Changed checkpoint')
            state = read_head(root)
            if set(split[2]) & set(state['fit_ids']+state['dev_ids']):
                raise ValueError('Training overlap')
            predict = exp.predict if exp else base.predict
            (cs,labels), values = predict(cache,split[2],dict(state['state'],keys=state['fit_ids']))
            for c, scores in zip(cs,values,strict=True):
                key = c['video_id']
                t = labels[key]['contact_s']
                valid = [(v,t-r['t_s']) for v,r in zip(scores,c['records'],strict=True) if v is not None]
                rows[key] = auc([v for v,_ in valid],[1 if 1<=d<=3 else 0 if d>3 else -1 for _,d in valid])
        if len(rows)!=26:
            raise ValueError('Incomplete roster')
        usable = [v for v in rows.values() if v is not None]
        table[name] = dict(available=len(usable),mean_auc=float(np.mean(usable)),
                           above_half=sum(v>.5 for v in usable),rows=rows)
        print(name, len(usable),np.mean(usable),table[name]['above_half'])
    if out.exists():
        raise FileExistsError(out)
    raw.write_json(out,table)


if __name__ == '__main__':
    torch.set_num_threads(4)
    run(base.ROOT/'lda_cv/rank_audit.json')
