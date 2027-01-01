"""Replay frozen policies from frame zero on a bounded CPU diagnostic cohort."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import torch
from src.compare_first_contact import CHECKPOINT, LOCKED, POSE_MODEL, STEP_S, baseline, replay
from src.contact_gpu_inputs import archive_context, compact
from src.cpu_early_fusion import features_for
from src.early_onset_experiment import collect
from src.foundation_io import sha256, write_json, write_csv, read_csv, video_id
from src.lock_splits import load_locked
from src.pose_sequences import extract_video
from src.rgb_onset_pilot import LinearReadout
from src.vjepa_contact_probe import current_scores, forecasts
from src.vjepa_temporal_probe import ENCODER_FIELDS


def expanded_cohort(original, locked, excluded_groups=(), minimum_s=96, maximum_s=320, control_count=3):
    """Freeze complete controls from unused groups and previously unplayed full fights."""
    base = Path('outputs')
    previous = json.loads((base/'whole_recording_pilot_v1/plan.json').read_text())
    used = {c['group'] for c in original['contexts']}
    used.update(excluded_groups)
    roster = json.loads((base/'fresh_frozen_controls_v1/inputs/control_roster.json').read_text())
    used.update(w['group'] for w in roster['windows'])
    for filename, digest in roster['additional_exclusion_hashes'].items():
        if sha256(filename) != digest:
            raise ValueError('Prior source history changed')
        data = json.loads(Path(filename).read_text())
        used.update(locked[k]['leakage_group'] for k in data.get('entries', {}) if k in locked)
        used.update(c['group'] for c in data.get('contexts', []))
    for row in read_csv(base/'v4_evaluation/no_fight_control_results_v4.csv'):
        k = video_id(row['video'])
        if k in locked:
            used.add(locked[k]['leakage_group'])
    def ordering(key):
        return hashlib.sha256(('c3-full-replay-round2:'+key).encode()).digest()
    positives = sorted((c for c in original['contexts'] if c['role']=='external_evaluation'
        and original['external_labels'][c['video_id']]['kind']=='redid_contact'
        and c['video_id'] not in previous['source_ids']),key=lambda c:ordering(c['video_id']))[:4]
    negatives = []
    for k in sorted(locked,key=ordering):
        r = locked[k]
        if (r['leakage_group'] in used or not k.startswith('n_') or r['annotation_status']!='weak'
                or json.loads(r['intervals']) or not minimum_s <= float(r['duration_s']) <= maximum_s):
            continue
        used.add(r['leakage_group'])
        negatives.append(dict(video_id=k,group=r['leakage_group'],duration=float(r['duration_s'])))
        if len(negatives)==control_count:
            break
    if len(negatives)!=control_count or len(positives)!=4:
        raise ValueError('Insufficient eligible sources')
    return positives+negatives


def cold_start_cohort(base, original, media):
    summary = json.loads((base/'colab_bundle/current_summary.json').read_text())
    timebases = json.loads(Path('outputs/first_contact_annotations_v1/redid_avi_timebases.json').read_text())['timebases']
    recordings, labels = [], {}
    for row in summary['excluded']:
        if row['reason'] != 'insufficient_pre_contact_context':
            continue
        key = row['source']
        tb = timebases[key]
        fps = tb['fps_numerator']/tb['fps_denominator']
        frame = media[key]['first_contact_frame']
        if frame != row['contact_frame'] or fps != row['fps'] or key in original['external_labels']:
            raise ValueError('Cold-start media or prior exposure mismatch')
        contact = frame/fps
        if 1 <= contact < 3:
            recordings.append(dict(video_id=key,group=key,duration=tb['frame_count']/fps))
            labels[key] = dict(kind='redid_short_prehistory',contact_s=contact,
                               frame_interval_s=1/fps,contact_frame=frame)
    if not recordings:
        raise ValueError('No eligible cold-start recording')
    return recordings, labels


def run(out, expanded=False, cold_start=False, long_control=False, fresh_proxy=False):
    base = Path('outputs/first_contact_full_v1')
    original_file = base/'colab_bundle/gpu_inputs/benchmark.json'
    original = json.loads(original_file.read_text())
    release = base/'redid/download.json'
    if sha256(release) != original['redid_media_receipt_sha256'] or sha256(LOCKED) != original['locked_manifest_sha256']:
        raise ValueError('Release or split mismatch')
    media = {Path(r['file']).stem:r for r in json.loads(release.read_text())['members']}
    locked = {r['video_id']:r for r in load_locked(LOCKED) if r['split']=='val'}
    external = [c for c in original['contexts'] if c['role']=='external_evaluation']
    selected = []
    for kind in ('redid_contact','ubi_no_fight_control'):
        pool = [c for c in external if original['external_labels'][c['video_id']]['kind']==kind]
        selected.extend(sorted(pool,key=lambda c:(c['duration'],c['video_id']))[:2])
    if len(selected) != 4:
        raise ValueError('Incomplete original cohort')
    names = ('mean_ranking_control',) if expanded or cold_start or long_control else ('mean_ranking_control','temporal_pairs_03')
    source_labels = dict(original['external_labels'])
    rule = 'Two shortest complete previously screened recordings per cohort, ID tie break'
    if expanded:
        selected = expanded_cohort(original, locked)
        rule = 'Stable SHA order: four previously cropped Re-DID sources outside first full pilot; three unused UBI val no-fight groups of 96-320 s each. Entire recordings.'
    if cold_start:
        primary = expanded_cohort(original, locked)
        pool = expanded_cohort(original, locked, [c['group'] for c in primary], minimum_s=180)
        selected, extra_labels = cold_start_cohort(base, original, media)
        source_labels.update(extra_labels)
        selected.extend(c for c in pool if c['video_id'] in locked)
        rule = 'All previously excluded short-history Re-DID sources with contact at 1 to <3 seconds. Three additional unused UBI validation no-fight groups 180-320 s, same stable hash ordering.'
    if long_control:
        pool = expanded_cohort(original, locked, minimum_s=600, maximum_s=900, control_count=1)
        selected = [c for c in pool if c['video_id'] in locked]
        rule = 'One complete unused UBI validation no-fight group of 10 to 15 minutes in the same stable hash order.'
    if fresh_proxy:
        key = 'f_188_0_0_1_1'
        row = locked[key]
        if (row['annotation_status'] != 'weak' or json.loads(row['intervals']) != [[3.366667,32.0]]
                or row['leakage_group'] in {c['group'] for c in original['contexts']}):
            raise ValueError('Unexpected proxy source')
        selected = [dict(video_id=key,group=row['leakage_group'],duration=float(row['duration_s']))]
        selected.extend(expanded_cohort(original,locked,minimum_s=8,maximum_s=80,control_count=6)[4:])
        rule = 'Unused 3s-history weak onset and six short validation controls. No contact ground truth.'
        names = ()
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/'plan.json',dict(rule=rule,
        source_ids=[c['video_id'] for c in selected],start_s=0,end='EOF',step_s=STEP_S,
        source_groups=[c['group'] for c in selected],durations=[c['duration'] for c in selected],
        hashes={str(p):sha256(p) for p in [Path(CHECKPOINT),*[Path('outputs/cpu_temporal_pairwise_final_v1/trials')/(n+'.pt') for n in names]]},
        policies=['current_stgcn',*names],training=False))
    rgb = out/'inputs/rgb'
    rgb.mkdir(parents=True)
    rows, entries, labels = {}, {}, {}
    for c in selected:
        k = c['video_id']
        labels[k] = source_labels.get(k,dict(kind='fresh_ubi_no_fight_control',contact_s=None))
        if k in media:
            video, digest = base/'redid'/media[k]['file'], media[k]['sha256']
        else:
            row = locked[k]
            if (json.loads(row['intervals']) and not (fresh_proxy and k == key)) or row['annotation_status'] != 'weak':
                raise ValueError('Invalid control')
            video, digest = row['video'], row['content_sha256']
        rows[k] = dict(video_id=k,video=str(video),content_sha256=digest,intervals='[]',
                       duration_s=c['duration'],leakage_group=c['group'])
        path, meta = extract_video(rows[k],out/'pose',start=0,end=None)
        if meta['extracted_start_s'] != 0 or abs(meta['extracted_end_s']-c['duration']) > 1/meta['source_fps']:
            raise ValueError('Incomplete recording')
        entries[k] = dict(path=str(path),cache_sha256=sha256(path))
        print('Full recording decoded:', k, flush=True)
    roles = dict.fromkeys(rows,'external_evaluation')
    def archive(row,entry,arrays,meta,records):
        archive_context(rgb,roles,row,entry,arrays,meta,records)
    model, ck = baseline(LOCKED,CHECKPOINT,POSE_MODEL)
    contexts = [compact(c,rgb) for c in collect(model,rows,entries,roles,ck['feature_contract'],
                step_s=STEP_S,attach_features=archive,inference_only=True)]
    input_file = out/'inputs/benchmark.json'
    write_json(input_file,dict(schema=original['schema'],contexts=contexts))
    features = out/'features'
    env = dict(os.environ,PYTHONPATH=str((base/'vjepa_deps').resolve()))
    subprocess.run([sys.executable,'-B','src/vjepa21_extract.py','--inputs',str(rgb.parent),
                    '--repo',str(base/'meta_vjepa2'),'--weights',str(base/'vjepa21_encoder_range.safetensors'),
                    '--out',str(features),'--device','cpu','--crop-size','128','--batch-size','4'],env=env,check=True)
    receipt = json.loads((features/'encoding.json').read_text())
    if receipt['input_manifest_sha256'] != sha256(input_file):
        raise ValueError('Embedding manifest mismatch')
    if fresh_proxy:
        return
    policies = {'current_stgcn':(ck['thresholds'][0],current_scores(contexts))}
    for name in names:
        frozen = torch.load(Path('outputs/cpu_temporal_pairwise_final_v1/trials')/(name+'.pt'),weights_only=True,map_location='cpu')
        if frozen['input_sha256'] != sha256(original_file) or any(receipt[k]!=frozen['encoding'][k] for k in ENCODER_FIELDS):
            raise ValueError('Model provenance mismatch')
        head = LinearReadout(frozen['state']['mean'].numel()).eval()
        head.load_state_dict(frozen['state'])
        policies[name] = frozen['threshold'],forecasts(contexts,head,features,receipt,
            feature_loader=lambda c,d,r: features_for(c,d,r,pose=False))
    result = {}
    for name,(threshold,scores) in policies.items():
        result[name],timeline = replay(contexts,scores,labels,threshold)
        write_csv(out/(name+'.csv'),timeline)
    write_json(out/'results.json',result)
    print({k:(v['contact_hits'],v['contact_sources'],v['negative_false_alarms'],v['negative_hours']) for k,v in result.items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    cohort=parser.add_mutually_exclusive_group()
    cohort.add_argument('--expanded',action='store_true')
    cohort.add_argument('--cold-start',action='store_true')
    cohort.add_argument('--long-control',action='store_true')
    cohort.add_argument('--fresh-proxy',action='store_true')
    torch.set_num_threads(4)
    args=parser.parse_args()
    run(args.out,args.expanded,args.cold_start,args.long_control,args.fresh_proxy)
