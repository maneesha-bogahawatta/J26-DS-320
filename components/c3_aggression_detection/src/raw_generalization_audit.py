"""Reproduce the two archived training runs and audit source-level generalization."""
from src.raw_forest_trial import paired_rank, raw, torch


def run():
    torch.set_num_threads(3)
    plan=raw.read(raw.ROOT/'plan.json')
    output={}
    for name in ('run','spatial'):
        spatial=name=='spatial'
        train,dev=[raw.load(plan['rows'],role,spatial) for role in ('fit','dev')]
        models=[raw.fit(train,seed)[0] for seed in (103,211,307)]
        entry={}
        for key,source in [('train',train),('development',dev)]:
            preds=raw.predict(models,source)
            entry[key]=paired_rank(source,preds)
            if key=='development':
                prior=raw.read(raw.ROOT/name/'development.json')
                selected,_=raw.evaluate(source,preds,prior['choice']['level'])
                entry['reproduced_development']=all(selected[k]==prior['choice'][k] for k in selected)
        output[name]=entry
        print(name,entry,flush=True)
    raw.write_json(raw.ROOT/'forest'/'generalization.json',output)


if __name__=='__main__':
    run()
