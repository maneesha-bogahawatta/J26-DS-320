"""Offline source-disjoint weak annotation and paired CPU study."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from src import new_source_cpu as previous
from src import paired_data_cpu as data
from src.audit_first_alarm import timing

p, read = data.p, data.paired.read
ROOT = Path('outputs/crossfit_cpu_v1')
OUT = Path('outputs')
EXTRA = OUT/'all_eligible_ubi_extra_v1'


def bundle(root, inputs='inputs', directory='features'):
    source = root/inputs/'benchmark.json'
    enc = read(root/directory/'encoding.json')
    ref = read(p.EMBEDDINGS/'encoding.json')
    if (p.sha256(source)!=enc['input_manifest_sha256'] or
            any(enc[k]!=ref[k] for k in ('model','upstream_rev','weights_sha256','crop_size','algorithm'))):
        raise ValueError('Incompatible cache '+str(root))
    return read(source)['contexts'],root/directory,enc


def crossfit(matrix, labels, groups):
    x = torch.as_tensor(matrix,dtype=torch.float64)
    y = torch.tensor(labels,dtype=torch.float64)*2-1
    order = sorted(set(groups),key=p.order)
    folds = {g:i%5 for i,g in enumerate(order)}
    assignments = torch.tensor([folds[g] for g in groups])
    out = torch.full_like(y,float('nan'))
    for fold in range(5):
        train, hold = assignments!=fold, assignments==fold
        if set(y[train].tolist())!={-1.,1.}:
            raise ValueError('Missing class')
        a = x[train]
        center = a.mean(0)
        scale = a.std(0,correction=0).clamp_min(.01)
        z = ((a-center)/scale).clamp(-5,5)
        test = ((x[hold]-center)/scale).clamp(-5,5)
        tgt = y[train]
        weight = torch.where(tgt>0,.5/(tgt>0).sum(),.5/(tgt<0).sum())
        gram = (z@z.T)/z.shape[1]
        alpha = torch.linalg.solve(gram+torch.diag(.001/weight),tgt)
        out[hold] = test@(z.T@alpha)/z.shape[1]
    if not torch.isfinite(out).all():
        raise ValueError('Missing out-of-fold predictions')
    return out.tolist(),assignments.tolist()


def train():
    extras,directory,receipt = bundle(data.ROOT)
    storage = {}
    def augment(fit,manifest,enc,training,excluded):
        candidates = [c for c in manifest['contexts'] if c['role']=='fit' and c['video_id'].startswith('f_')]
        used = set(excluded) | {c['group'] for c in manifest['contexts'] if c['role']!='fit'}
        rows,features,keys = [],[],[]
        for c in candidates+extras:
            key = c['video_id']
            row = training[key]
            if c['group'] in used or c['group']!=row['leakage_group'] or row['annotation_status']!='weak':
                raise ValueError('Training group mismatch')
            used.add(c['group'])
            onset = min(t for t,_ in json.loads(row['intervals']))
            if abs(c['onset']-onset)>.001:
                raise ValueError('Clock mismatch')
            folder,meta = (directory,receipt) if key in extra_ids else (p.EMBEDDINGS,enc)
            indices,matrix = p.features_for(c,folder,meta,pose=False)
            storage[key] = indices,matrix
            for rec in c['records']:
                rec['train_target'] = None
            for i,x in zip(indices,matrix,strict=True):
                rec = c['records'][i]
                dt = onset-rec['t_s']
                weak = p.target(dt)
                if weak is None or min(abs(dt-v) for v in (1.,3.))<.2:
                    continue
                features.append(x)
                keys.append((c,rec))
                rows.append(dict(source=key,group=c['group'],t_s=rec['t_s'],weak=weak))
        scores,folds = crossfit(np.stack(features),[r['weak'] for r in rows],[r['group'] for r in rows])
        accepted = set()
        for row,score,fold,(c,rec) in zip(rows,scores,folds,keys,strict=True):
            label = row['weak'] if (score>0 and row['weak']==1) or (score<0 and row['weak']==0) else None
            row.update(provisional=label,fold=fold,margin=score)
            rec['train_target'] = label
            if label is not None:
                accepted.add(c['video_id'])
        fit.extend(c for c in candidates+extras if c['video_id'] in accepted)
        stats = dict(positive=sum(r['provisional']==1 for r in rows),
                     negative=sum(r['provisional']==0 for r in rows),
                     unresolved=sum(r['provisional'] is None for r in rows),
                     source_count=len(accepted),positive_sources=len({r['source'] for r in rows if r['provisional']==1}),
                     unfiltered_positive=sum(r['weak']==1 for r in rows))
        print(stats,flush=True)
        return dict(status='provisional',human_verified=False,weak_onset_only=True,
                    source_ids=sorted(storage),rows=rows,counts=stats)
    extra_ids = {c['video_id'] for c in extras}
    p.run(ROOT,True,augment=augment,extra_features=storage,fit_only=True)


def prepare():
    val = [r for r in p.load_locked(p.LOCKED) if r['split']=='val']
    roster = [dict(video_id=r['video_id'],video=r['video'],group=r['leakage_group'],
                   content_sha256=r['content_sha256'],role='evaluation',onset=first(r))
              for r in val if (first(r) or 0)>20]
    previous.export_roster(sorted(roster,key=lambda r:r['onset']),read(p.SOURCE),EXTRA)


def first(row):
    return min((v[0] for v in json.loads(row['intervals'])),default=None)


def evaluate(extra=False, *, candidate=None, destination=None):
    val = {r['video_id']:r for r in p.load_locked(p.LOCKED) if r['split']=='val'}
    eligible = {k for k,r in val.items() if (first(r) or 0)>=3}
    models = {'V1':previous.load_model(data.V1),'crossfit':previous.load_model(ROOT)}
    models['crossfit_fixed'] = (models['crossfit'][0],dict(models['crossfit'][1],
                                                           threshold=models['V1'][1]['threshold']))
    if candidate is not None:
        if destination is None or destination.exists():
            raise ValueError('A fresh experiment output path is required')
        models.pop('crossfit_fixed')
        models['trial'] = candidate
    blocked = set()
    for _,state in models.values():
        blocked.update(state['fit_ids']+state['dev_ids'])
    for root in (data.V1,ROOT):
        blocked.update(read(root/'provisional.json')['source_ids'])
    caches = [(previous.ROOT,'inputs','features'),(OUT/'fresh_proxy_trial_v2','inputs','features')]
    caches.extend((OUT/name,'inputs','features') for name in (*p.FULL_RUNS,'whole_recording_coldstart_v1'))
    caches += [(OUT/'fresh_frozen_controls_v1','inputs','embeddings'),
               (OUT/'temporal_frozen_v1','long_controls_inputs','long_controls_embeddings'),
               (p.BASE,'colab_bundle/gpu_inputs','cpu128_embeddings')]
    if extra:
        caches.append((EXTRA,'inputs','features'))
    groups = set()
    batches = []
    for root,inputs,directory in caches:
        contexts,folder,enc = bundle(root,inputs,directory)
        keep = []
        for c in contexts:
            key = c['video_id']
            if key not in val or c['group'] in groups:
                continue
            row = val[key]
            if key in blocked or c['group'] != row['leakage_group']:
                raise ValueError('Group conflict '+key)
            t = first(row)
            if t is not None and (key not in eligible or c['start']!=0 or t>=c['end']):
                raise ValueError('Ineligible event')
            if t is None and not key.startswith('n_'):
                raise ValueError('Ambiguous control')
            groups.add(c['group'])
            keep.append(c)
        if keep:
            batches.append(('UBI',keep,folder,enc,{c['video_id']:first(val[c['video_id']]) for c in keep}))
    if extra and {k for _,_,_,_,labels in batches for k,t in labels.items() if t is not None} != eligible:
        raise ValueError('Incomplete validation set')
    for name,root,dirname in [('CAVIAR','caviar_rgb_transfer_v3','features'),
                              ('BEHAVE','behave_transfer_v1','embeddings'),
                              ('RWF','rwf_negative_transfer_v1','embeddings'),
                              ('dance','redid_dancing_screen_v1','features')]:
        contexts,folder,enc = bundle(OUT/root,'inputs',dirname)
        keep = [c for c in contexts if c['video_id'] not in blocked]
        labels = {c['video_id']:c['onset'] for c in keep}
        if name=='CAVIAR':
            labels = {r['source']:r['contact_s'] for r in read(OUT/root/'result.json')['baseline']['sources']}
        batches.append((name,keep,folder,enc,labels))
    report = {}
    for version,(model,state) in models.items():
        by_dataset = {}
        for name,contexts,folder,enc,labels in batches:
            endpoints = {k:dict(contact_s=t,kind='weak_proxy',frame_interval_s=0.) for k,t in labels.items()}
            scores = p.forecasts(contexts,model,folder,enc,
                feature_loader=lambda c,d,r:p.features_for(c,d,r,pose=False))
            summary,_ = p.replay(contexts,scores,endpoints,state['threshold'],scene_identity=True,
                                 policy_config=state.get('trial_config'))
            by_dataset.setdefault(name,[]).extend(summary['sources'])
        report[version] = {}
        for name,rows in by_dataset.items():
            if len({r['source'] for r in rows}) != len(rows):
                raise ValueError('Repeated video')
            positives = [r for r in rows if r['contact_s'] is not None]
            negatives = [r for r in rows if r['contact_s'] is None]
            seconds = sum(r['end_s']-r['start_s'] for r in negatives)
            alarms = sum(len(r['warnings']) for r in negatives)
            hits = p.first_warning_audit(dict(sources=positives))
            if name=='UBI':
                checked = timing(positives)
                if checked['counts'].get('timely',0)!=hits['timely']:
                    raise ValueError('First warning audit mismatch')
            stats = dict(events=len(positives),timely=hits['timely'],
                         recall=hits['timely']/len(positives) if positives else None,
                         any_timely=sum(r['hit'] for r in positives),controls=len(negatives),
                         control_seconds=seconds,false_alarms=alarms,per_hour=3600*alarms/seconds if seconds else None)
            print(version,name,stats,flush=True)
            for r in rows:
                r['proxy_time_s'] = r.pop('contact_s')
            report[version][name]=dict(stats=stats,records=rows)
    p.write_json(destination or ROOT/('comparison.json' if extra else 'partial_check.json'),report)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('prepare','train','check','evaluate'))
    torch.manual_seed(42)
    torch.set_num_threads(2)
    args=parser.parse_args()
    if args.mode=='prepare':
        prepare()
    elif args.mode=='train':
        train()
    else:
        evaluate(args.mode=='evaluate')
