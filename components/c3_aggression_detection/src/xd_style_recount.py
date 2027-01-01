"""Frozen research comparison on the archived partitions."""
from src.xd_style_study import Path, StyleNet, raw, guard, BASE, OUT, load_test, torch
from src.raw_forest_trial import paired_rank

STYLE = Path('outputs/xd_style_20261217')


def run():
    torch.set_num_threads(2)
    info=raw.read(STYLE/'freeze.json')
    plan=raw.read(BASE/'plan.json')
    guard(plan)
    if info['plan']!=raw.sha256(BASE/'plan.json') or info['cohort']!=raw.sha256(OUT/'external.json'):
        raise ValueError('Manifest mismatch')
    result={}
    data={k:raw.load(plan['rows'],k) for k in ('fit','dev')}
    data['external']=load_test()[0]
    for name,meta in info['models'].items():
        p=STYLE/(name+'.pt')
        if raw.sha256(p)!=meta['sha']:
            raise ValueError('Weights changed')
        models=[]
        for state in torch.load(p,weights_only=True,map_location='cpu'):
            m=StyleNet(state['mean'].shape[1],name=='mixstyle')
            m.load_state_dict(state)
            models.append(m.eval())
        result[name]={}
        for split,d in data.items():
            scores=raw.predict(models,d)
            stats,_=raw.evaluate(d,scores,meta['development']['level'])
            result[name][split]=dict(stats=stats,rank=paired_rank(d,scores))
            print(name,split,stats['timely'],stats['silent'],result[name][split]['rank'],flush=True)
        if result[name]['external']['stats']!=raw.read(STYLE/'results.json')['models'][name]['summary']:
            raise ValueError('Replay mismatch')
    raw.write_json(Path('outputs/style_recount_20261217.json'),result)


if __name__=='__main__':
    run()
