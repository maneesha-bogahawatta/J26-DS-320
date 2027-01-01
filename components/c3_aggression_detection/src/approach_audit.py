"""Audit paired first warnings from individual CPU decisions and committed folds."""
import math
from collections import Counter

import numpy as np
import torch

from src import approach_forecast as af, approach_replay as stream, approach_inputs as inputs
from src.actor_evidence import outcome, paired
from src.foundation_io import write_csv,write_json,sha256


def times_for(key,model,visual,cache):
    if key in model['train']+model['dev_sources']+model['used']:
        raise ValueError('Training source in evaluation')
    monitor = stream.Stream(model)
    with np.load(inputs.OUT/(key+'.npz'),allow_pickle=False) as v:
        z = v['observed']
        stops = v['offsets']
        # Recover unnormalised CLIP codes, as supplied to the runtime.
        return [monitor.update(float(t),int(seg),z[a:b],code)
                for t,seg,a,b,code in zip(v['times'],v['segment'],stops[:-1],stops[1:],cache[key][2],strict=True)]


def first_stats(rows,reference):
    positives = [r for r in rows if r['contact_s'] is not None]
    controls = [r for r in rows if r['contact_s'] is None]
    seconds = sum(r['end_s']-r['start_s'] for r in controls)
    earlier = sum(r['contact_s']-3 for r in positives)
    early = sum(t<r['contact_s']-3 for r in positives for t in r['warnings'])
    count = sum(len(r['warnings']) for r in controls)
    hits = {r['source'] for r in positives if outcome(r)=='timely'}
    hist = Counter(outcome(r) for r in positives)
    return dict(timely=len(hits),recall=len(hits)/len(positives),
                premature=hist['early'],late=hist['late'],silent=hist['silent'],
                false_alarms=count,control_seconds=seconds,per_hour=count*3600/seconds,
                zero_alarm_upper_per_hour=-math.log(.05)*3600/seconds if not count else None,
                pre_window_alarms=early,prefix_seconds=earlier,pre_window_per_hour=3600*early/earlier,
                pair=paired(hits,reference),delay_hits={str(ms):sum(outcome(r,ms/1000)=='timely' for r in positives)
                                                      for ms in (100,200,500)})


def run():
    torch.set_num_threads(1)
    root = af.OUT
    protocol = af.raw.read(root/'protocol.json')
    if protocol['script']!=sha256(af.__file__) or protocol['geometry']!=sha256(af.geometry.__file__):
        raise ValueError('Code changed after training')
    plan,roster,cache,proxy,visual,geom,_ = af.load_data()
    original = af.raw.read(root/'results.json')
    if protocol['folds']!=plan:
        raise ValueError('Incorrect split plan')
    expected = original['records']
    grouped = {k:{r['source']:r for r in rows} for k,rows in expected.items()}
    target = {r['source'] for r in expected['V1'] if outcome(r)=='timely'}
    outputs,counts,detail = {},{},[]
    errors = {}
    for mode in af.MODES:
        verified = 0
        maximum = 0.
        external = {r['source']:r for r in original['transfer'][mode]['records']}
        for i in range(5):
            m = torch.load(root/f'{mode}{i}.pt',map_location='cpu',weights_only=True)
            fit,dev,ids = af.dt.partitions(plan,i)
            if fit!=m['train'] or dev!=m['dev_sources'] or set(m['used'])-set(fit):
                raise ValueError('Training overlap')
            keys = ids+(proxy if i==0 else [])
            _,scores = af.infer(keys,m,cache,visual,geom)
            for key,offline in zip(keys,scores,strict=True):
                src = external[key] if key in external else grouped[mode][key]
                rows = times_for(key,m,visual,cache)
                maximum = max(maximum,max(abs(r['score']-s) for r,s in zip(rows,offline,strict=True)))
                verified += len(rows)
                warnings = [r['time_s'] for r in rows if r['candidate']]
                if warnings!=src['warnings'] or src.get('fold',i)!=i:
                    raise ValueError('Replay drift '+key)
        if maximum>1e-9:
            raise ValueError('Score mismatch')
        errors[mode]=dict(maximum=maximum,decisions=verified)
    for name,rows in expected.items():
        stats = first_stats(rows,target)
        for key in ('timely','recall','premature','late','silent','pre_window_alarms','false_alarms'):
            if stats[key]!=original['summary'][name][key]:
                raise ValueError('Recount mismatch')
        counts[name] = stats
        for r in rows:
            first = r['warnings'][0] if r['warnings'] else None
            lead = r['contact_s']-first if r['contact_s'] is not None and first is not None else None
            detail.append(dict(model=name,source=r['source'],fold=r['fold'],contact=r['contact_s'],
                               first=first,lead=lead,decision=outcome(r),count=len(r['warnings'])))
    outputs.update(summary=counts,verified=errors,protocol=sha256(root/'protocol.json'),
                   reference=sha256(root/'results.json'),script=sha256(__file__))
    write_csv(root/'paired.csv',detail)
    write_json(root/'audit.json',outputs)
    print(errors,flush=True)


if __name__=='__main__':
    run()
