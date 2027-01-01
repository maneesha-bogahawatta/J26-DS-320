"""New source comparison. UBI publisher onset only, never verified contact."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from src import paired_data_cpu as data
from src import prepare_rwf_negatives as rwf
from src.whole_recording_pilot import expanded_cohort
from src.audit_first_alarm import timing

p, read = data.p, data.paired.read
ROOT = Path('outputs/new_source_cpu_v1')


def new_clips(locked):
    old = read(Path('outputs/rwf_negative_transfer_v1/inputs/roster.json'))
    groups = {r['group'] for r in old['selected']}
    known = {r['content_sha256'] for r in locked}
    signatures = list(read(Path(p.LOCKED).with_name('video_fingerprints.json')).values())
    signatures.extend(r['signature'] for r in old['selected'])
    for folder, count in [('Fight',16), ('NonFight',8)]:
        base = Path('data/dataset/RWF-2000/train')/folder
        paths = sorted(base.glob('*.avi'),key=lambda f:hashlib.sha256(('c3-new:'+f.name).encode()).digest())
        for path in paths:
            group = rwf.source_group(path)
            if group in groups:
                continue
            sig = rwf.perceptual_signature(path)
            digest = p.sha256(path)
            if (not 4 <= sig['duration_s'] <= 6 or digest in known or
                    any(rwf.frame_overlap(sig,s) for s in signatures)):
                continue
            groups.add(group)
            known.add(digest)
            signatures.append(sig)
            yield dict(video_id=f'new_{folder}_{count}', video=str(path), group=group,
                       content_sha256=digest, role='fit', category=folder)
            count -= 1
            if not count:
                break
        if count:
            raise ValueError('Insufficient RWF clips')


def evaluation(locked):
    val = {r['video_id']:r for r in locked if r['split']=='val'}
    original = read(p.SOURCE)
    exclude = set()
    for name in (*p.FULL_RUNS,'whole_recording_coldstart_v1','fresh_proxy_trial_v2'):
        exclude.update(c['group'] for c in read(Path('outputs')/name/'inputs/benchmark.json')['contexts'])
    exclude.update(c['group'] for c in original['contexts'])
    controls = expanded_cohort(original,val,exclude,minimum_s=8,maximum_s=80,control_count=5)[4:]
    ids = {c['video_id'] for c in controls}
    for key,r in val.items():
        intervals = json.loads(r['intervals'])
        onset = min((v[0] for v in intervals),default=None)
        if r['leakage_group'] in exclude or r['annotation_status']!='weak':
            continue
        if key not in ids and not (key.startswith('f_') and onset is not None and 3 <= onset <= 20):
            continue
        yield dict(video_id=key,video=r['video'],group=r['leakage_group'],
                   content_sha256=r['content_sha256'],role='evaluation',onset=onset)


def prepare():
    original = read(p.SOURCE)
    if original['locked_manifest_sha256'] != p.sha256(p.LOCKED):
        raise ValueError('Split mismatch')
    locked = p.load_locked(p.LOCKED)
    roster = list(new_clips(locked))+list(evaluation(locked))
    export_roster(roster, original, ROOT)


def export_roster(roster, original, root, prefix=20.):
    for field in ('group','content_sha256','video_id'):
        if len(set(r[field] for r in roster)) != len(roster):
            raise ValueError('Duplicate '+field)
    rgb = root/'inputs/rgb'
    rgb.mkdir(parents=True,exist_ok=False)
    p.write_json(root/'roster.json',roster)
    contexts = []
    for r in roster:
        key = r['video_id']
        cap = cv2.VideoCapture(r['video'])
        fps,count = cap.get(cv2.CAP_PROP_FPS),int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if fps<8 or count<25:
            raise ValueError(key)
        end = min(count/fps,max(prefix,r['onset']+1.)) if r.get('onset') is not None else count/fps
        indices = np.floor(np.arange(0,end,.4)*fps).astype(np.int64)
        indices = indices[indices<count]
        records = [dict(t_s=float(i/fps),source_frame_number=int(i),score=None,ids=[],
                        segment_id=0,train_target=None) for i in indices]
        data.archive_context(rgb,{key:'export'},r,{},dict(segment_id=np.zeros(len(indices)),frame_index=indices),
                             dict(source_fps=fps,source_frames=count),records)
        contexts.append(dict(**r,records=records,rgb_sha256=p.sha256(rgb/(key+'.npz')),
                             start=0.,end=end,duration=count/fps))
    p.write_json(root/'inputs/benchmark.json',dict(schema=original['schema'],contexts=contexts,
        roster_sha256=p.sha256(root/'roster.json'),locked_sha256=p.sha256(p.LOCKED)))
    print('Frozen',len(contexts),'sources',flush=True)
    encode(root)


def encode(root=ROOT):
    subprocess.run([sys.executable,'-B','src/vjepa21_extract.py','--inputs',str(root/'inputs'),
        '--repo',str(p.BASE/'meta_vjepa2'),'--weights',str(p.BASE/'vjepa21_encoder_range.safetensors'),
        '--out',str(root/'features'),'--device','cpu','--crop-size','128','--batch-size','4'],check=True)


def load_model(folder):
    state = torch.load(folder/'experimental_head.pt',weights_only=True,map_location='cpu')
    model = data.paired.LinearReadout(state['state']['mean'].numel()).eval()
    model.load_state_dict(state['state'])
    return model,state


def partition(contexts, locked):
    validation = {r['video_id']:r for r in locked if r['split']=='val'}
    for field in ('content_sha256','group','video_id'):
        if len({r[field] for r in contexts}) != len(contexts):
            raise ValueError('Duplicate '+field)
    fit, evaluation_rows = [], []
    for c in contexts:
        if c['role']=='fit':
            if (Path(c['video']).parent != Path('data/dataset/RWF-2000/train')/c['category']
                    or c['category'] not in ('Fight','NonFight')
                    or c['group'] != rwf.source_group(Path(c['video']))):
                raise ValueError('Unexpected augmentation source')
            fit.append(c)
        else:
            row = validation[c['video_id']]
            onset = min((a for a,_ in json.loads(row['intervals'])),default=None)
            if (c['role']!='evaluation' or row['content_sha256']!=c['content_sha256']
                    or row['leakage_group']!=c['group'] or onset!=c['onset'] or c['start']!=0
                    or (onset is None and abs(c['end']-c['duration'])>.001)
                    or (onset is not None and not 3 <= onset < c['end'])):
                raise ValueError('Invalid evaluation source')
            evaluation_rows.append(c)
    if (len(fit),len(evaluation_rows),sum(r['onset'] is not None for r in evaluation_rows)) != (24,14,9):
        raise ValueError('Unexpected study size')
    return fit,evaluation_rows


def provisional(category, a, b):
    if a is None or b is None or not np.isfinite([a,b]).all():
        return None
    if category=='NonFight' and max(a,b) <= .4:
        return 0
    if category=='Fight' and min(a,b) >= .6:
        return 1
    return None


def study():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    bundle = ROOT/'inputs/benchmark.json'
    manifest = read(bundle)
    features = ROOT/'features'
    enc = read(features/'encoding.json')
    ref = read(p.EMBEDDINGS/'encoding.json')
    if (manifest['locked_sha256'] != p.sha256(p.LOCKED)
            or manifest['roster_sha256'] != p.sha256(ROOT/'roster.json')
            or enc['input_manifest_sha256'] != p.sha256(bundle)
            or any(enc[k]!=ref[k] for k in ('model','upstream_rev','algorithm','weights_sha256','crop_size'))):
        raise ValueError('Source or encoder changed')
    fit,evaluation_rows = partition(manifest['contexts'],p.load_locked(p.LOCKED))
    def loader(c,d,r):
        return p.features_for(c,d,r,pose=False)
    features_by_id = {c['video_id']:loader(c,features,enc) for c in fit}
    prior, old = load_model(data.V1)
    original, _ = load_model(data.trial.ORIGINAL)
    excluded = set(old['fit_ids']+old['dev_ids']+read(data.V1/'provisional.json')['source_ids'])
    for name in (*p.FULL_RUNS,'whole_recording_coldstart_v1','fresh_proxy_trial_v2'):
        excluded.update(c['video_id'] for c in read(Path('outputs')/name/'inputs/benchmark.json')['contexts'])
    if any(c['video_id'] in excluded for c in manifest['contexts']):
        raise ValueError('Previously used source')
    predictions = [p.forecasts(fit,model,features,enc,feature_loader=loader) for model in (prior,original)]
    added,labels = [],[]
    for c,left,right in zip(fit,*predictions,strict=True):
        for row,a,b in zip(c['records'],left,right,strict=True):
            y = provisional(c['category'],a,b)
            row['train_target'] = y
            labels.append(dict(video_id=c['video_id'],time_s=row['t_s'],v1=a,original=b,
                               provisional=y,human_verified=False))
        if any(r['train_target'] is not None for r in c['records']):
            added.append(c)
    if not added:
        raise ValueError('No usable proposals')
    def augment(base,inputs,receipt,training,blocked):
        result = data.trial.augment(base,inputs,receipt,training,blocked)
        if result!=read(data.V1/'provisional.json') or [c['video_id'] for c in base]!=old['fit_ids']:
            raise ValueError('Original training cohort changed')
        if blocked.intersection(c['group'] for c in fit):
            raise ValueError('Overlapping sources')
        base.extend(added)
        result.update(rwf_rows=labels,rwf_accepted_sources=[c['video_id'] for c in added],
                      rwf_contact_times_available=False,roster_sha256=manifest['roster_sha256'])
        return result
    folder = ROOT/'retrained'
    p.run(folder,True,augment=augment,extra_features=features_by_id,fit_only=True)
    model,new = load_model(folder)
    if new['dev_ids']!=old['dev_ids'] or new['fit_ids']!=old['fit_ids']+[c['video_id'] for c in added]:
        raise ValueError('Unpaired training split')
    endpoints = {c['video_id']:dict(contact_s=c['onset'],kind='weak_publisher_proxy',frame_interval_s=0.)
                 for c in evaluation_rows}
    report = dict(endpoint='UBI weak onset only',verified_contact=False,old_six_replayed=False,
                  added_sources=len(added),new_positive=sum(r['provisional']==1 for r in labels),
                  new_negative=sum(r['provisional']==0 for r in labels))
    for name,head,limit in [('V1',prior,old['threshold']),('retrained',model,new['threshold']),
                            ('retrained_fixed',model,old['threshold'])]:
        scores = p.forecasts(evaluation_rows,head,features,enc,feature_loader=loader)
        result,_ = p.replay(evaluation_rows,scores,endpoints,limit,scene_identity=True)
        summary = timing(result['sources'])
        rows = result['sources']
        for row in rows:
            row['weak_onset_s'] = row.pop('contact_s')
            row.pop('conservative_hit')
        report[name] = dict(summary=summary,recordings=rows)
        print(name,summary['counts'],summary['alarms_per_hour'])
    p.write_json(ROOT/'comparison.json',report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study',action='store_true')
    study() if parser.parse_args().study else prepare()
