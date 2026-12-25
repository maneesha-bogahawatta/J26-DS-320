"""Offline negative-control study. Surrogate labels exist only in memory."""
import numpy as np
import torch
from src import raw_forest_trial as rf

raw = rf.raw
OUT = raw.ROOT / 'timing_audit'


def rotate(targets, rng):
    """Preserve each recording's class counts, order around a circle and exclusions."""
    result = {}
    for key, original in targets.items():
        y = original.clone()
        valid = y >= 0
        part = y[valid]
        if (part == 1).any() and (part == 0).any():
            y[valid] = torch.roll(part, int(rng.integers(len(part))))
        result[key] = y
    return result


def compare(observed, values):
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError('Invalid control values')
    matches = int((values >= observed).sum())
    return dict(observed=observed, controls=len(values), at_least_observed=matches,
                upper_tail=(matches+1)/(len(values)+1), median=float(np.median(values)),
                mean=float(values.mean()), central_95=np.quantile(values,[.025,.975]).tolist())


def check_recordings(dev, scores, n=10000):
    rng = np.random.default_rng(4242)
    simulated = []
    observed = []
    for context, pred in zip(dev[0],scores,strict=True):
        onset=dev[1][context['video_id']]['contact_s']
        if onset is None:
            continue
        lead=onset-np.array([r['t_s'] for r in context['records']])
        positive=(lead>=1.1)&(lead<=2.9)
        negative=lead>=3.2
        if not positive.any() or not negative.any():
            continue
        valid=positive|negative
        mask=positive[valid]
        v=np.asarray(pred)[valid]
        ranks=[]
        for shift in range(len(mask)):
            m=np.roll(mask,shift)
            diff=v[m,None]-v[~m][None,:]
            ranks.append(float(((diff>0)+.5*(diff==0)).mean()))
        observed.append(ranks[0])
        simulated.append(rng.choice(ranks,n))
    if not observed:
        raise ValueError('No paired recordings')
    result=compare(float(np.mean(observed)),np.mean(simulated,axis=0))
    result['sources']=len(observed)
    bootstrap=rng.choice(observed,(n,len(observed))).mean(1)
    result['recording_bootstrap_95']=np.quantile(bootstrap,[.025,.975]).tolist()
    return result


def run():
    plan=raw.read(raw.ROOT/'plan.json')
    if raw.sha256(raw.LOCK)!=plan['locked']:
        raise ValueError('Split changed')
    rows=[r for r in plan['rows'] if r['role'] in ('fit','dev')]
    if {r['group'] for r in rows if r['role']=='fit'} & {r['group'] for r in rows if r['role']=='dev'}:
        raise ValueError('Source overlap')
    fit,dev=[raw.load(rows,k) for k in ('fit','dev')]
    OUT.mkdir(exist_ok=False)
    pred=rf.predict(rf.fit(fit),dev)
    rank=rf.paired_rank(dev,pred)
    reference=raw.read(raw.ROOT/'forest/development.json')
    if not np.isclose(rank['mean'],reference['diagnosis']['development_rank']['mean']):
        raise ValueError('Original result not reproduced')
    frozen=reference['choice']['level']
    observed=raw.evaluate(dev,pred,frozen)[0]
    shifted=check_recordings(dev,pred)
    if not np.isclose(shifted['observed'],rank['mean']):
        raise ValueError('Paired rank cross-check failed')
    print('Development clock control:',shifted,flush=True)
    trials=[]
    for seed in range(99):
        labels=rotate(fit[3],np.random.default_rng(seed+10000))
        surrogate=(*fit[:3],labels)
        scores=rf.predict(rf.fit(surrogate),dev)
        summary=raw.evaluate(dev,scores,frozen)[0]
        trials.append(dict(seed=seed+10000,rank=rf.paired_rank(dev,scores)['mean'],
                           timely=summary['timely'],alarms=summary['false_alarms']))
        if len(trials)%20==0:
            print(len(trials),'of 99 completed',flush=True)
    report=dict(original=observed,development_rotation=shifted,
                training_rotation=compare(rank['mean'],[t['rank'] for t in trials]),
                descriptive_hits=compare(observed['timely'],[t['timely'] for t in trials]),
                descriptive_alarms=compare(observed['false_alarms'],[t['alarms'] for t in trials]),
                mixed_training_sources=sum(int((v==0).any() and (v==1).any()) for v in fit[3].values()),
                roster_sha256=raw.sha256(raw.ROOT/'plan.json'),trials=trials)
    raw.write_json(OUT/'results.json',report)
    print({k:v for k,v in report.items() if k!='trials'})


if __name__=='__main__':
    torch.set_num_threads(2)
    run()
