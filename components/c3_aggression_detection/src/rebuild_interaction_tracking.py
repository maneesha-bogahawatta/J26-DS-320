"""Frozen-model comparison after global detector resolution/recovery changes."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from src.compare_first_contact import baseline, CHECKPOINT, LOCKED, POSE_MODEL, replay
from src.early_onset_experiment import collect
from src.foundation_io import sha256, write_json, write_csv
from src.interaction_cpu import cache_roster, interaction_features
from src.pose_sequences import extract_video, load_cache
from src.rgb_onset_pilot import LinearReadout
from src.vjepa_contact_probe import current_scores


CANDIDATE = Path('outputs/interaction_cpu_final_v1/candidate.pt')


def coverage(arrays, contact):
    counts = np.diff(arrays['frame_offsets'])
    selection = np.ones(len(counts),bool) if contact is None else ((contact-arrays['t'] >= 1) & (contact-arrays['t'] <= 3))
    return dict(frames=int(selection.sum()),two_tracked_frames=int(((counts >= 2)&selection).sum()),
                tracked_observations=int(counts[selection].sum()),scene_cuts=int(arrays['scene_cut'].sum()))


def run(out, cohort):
    original = Path('outputs')/f'whole_recording_{cohort}_v1'
    previous = json.loads((original/'results.json').read_text())
    old_contexts = json.loads((original/'inputs/benchmark.json').read_text())['contexts']
    labels = {s['source']:{k:s[k] for k in ('contact_s','kind','contact_frame','frame_interval_s') if k in s}
              for s in previous['current_stgcn']['sources']}
    roster = cache_roster(original/'pose')
    frozen = torch.load(CANDIDATE,weights_only=True,map_location='cpu')
    if frozen['plan_sha256'] != sha256(CANDIDATE.parent/'plan.json'):
        raise ValueError('Interaction checkpoint plan changed')
    head = LinearReadout(49).eval()
    head.load_state_dict(frozen['state'],strict=True)
    model, checkpoint = baseline(LOCKED,CHECKPOINT,POSE_MODEL)
    plan = dict(cohort=cohort,sources=[c['video_id'] for c in old_contexts],
                detection_confidence=.10,image_size=960,sample_fps=15,start=0,end='EOF',
                candidate_sha256=sha256(CANDIDATE),baseline_sha256=sha256(CHECKPOINT),
                original_manifest_sha256=sha256(original/'inputs/benchmark.json'),
                original_pose_receipts=roster,locked_sha256=sha256(LOCKED),
                extraction_code_sha256=sha256(Path('src/pose_sequences.py')),
                comparison_code_sha256=sha256(__file__),fitting=False,threshold_selection=False)
    out.mkdir(parents=True,exist_ok=True)
    if (out/'plan.json').exists():
        previous_plan = json.loads((out/'plan.json').read_text())
        previous_plan.pop('comparison_code_sha256')
        resumed_plan = dict(plan)
        resumed_plan.pop('comparison_code_sha256')
        if previous_plan != resumed_plan:
            raise ValueError('Resume configuration differs from frozen plan')
        write_json(out/('runner_'+sha256(__file__)[:12]+'.json'),dict(code_sha256=sha256(__file__)))
    else:
        write_json(out/'plan.json',plan)
    contexts, scores, quality, entries = [], [], {}, {}
    started = time.perf_counter()
    for c in old_contexts:
        key = c['video_id']
        old_arrays, meta = load_cache(roster[key]['path'])
        row = dict(video_id=key,video=meta['source_video'],content_sha256=meta['source_sha256'],
                   duration_s=c['duration'],leakage_group=c['group'],intervals='[]')
        print('START',key,'duration',c['duration'],flush=True)
        tick = time.perf_counter()
        path, new_meta = extract_video(row,out/'pose',detection_confidence=.10,image_size=960)
        if new_meta['extracted_start_s'] != 0 or abs(new_meta['extracted_end_s']-c['duration']) > 1/new_meta['source_fps']:
            raise ValueError('Incomplete recording')
        entry = dict(path=str(path),cache_sha256=sha256(path))
        fresh = collect(model,{key:row},{key:entry},{key:'external_evaluation'},
                        checkpoint['feature_contract'],step_s=.4,inference_only=True)[0]
        compact = dict(fresh, records=[dict(t_s=r['t_s'],segment_id=r['segment_id'],ids=r.get('ids',[]),
                        score=float(r['baseline'][0]) if r['valid_pose'] else None) for r in fresh['records']])
        if [r['t_s'] for r in compact['records']] != [r['t_s'] for r in c['records']]:
            raise ValueError('Decision timestamps changed')
        arrays, _ = load_cache(path)
        indices, values = interaction_features(arrays, compact['records'])
        prediction = [None]*len(compact['records'])
        if len(indices):
            with torch.inference_mode():
                for i, value in zip(indices,head(torch.from_numpy(values)).sigmoid().tolist(),strict=True):
                    prediction[int(i)] = value
        contexts.append(compact)
        scores.append(prediction)
        contact = labels[key]['contact_s']
        quality[key] = dict(old=coverage(old_arrays,contact),new=coverage(arrays,contact),
            extraction_and_inference_s=time.perf_counter()-tick,source_sha256=meta['source_sha256'])
        entries[key]=entry
        progress_path = out/(key+'_progress.json')
        if not progress_path.exists():
            write_json(progress_path,dict(quality=quality[key],entry=entry))
        print('DONE',key,'old/new two-person frames',quality[key]['old']['two_tracked_frames'],
              quality[key]['new']['two_tracked_frames'],flush=True)
    interaction,timeline = replay(contexts,scores,labels,frozen['threshold'])
    stgcn,baseline_timeline = replay(contexts,current_scores(contexts),labels,checkpoint['thresholds'][0])
    write_csv(out/'interaction_scores.csv',timeline)
    write_csv(out/'stgcn_scores.csv',baseline_timeline)
    write_json(out/'results.json',dict(interaction_new_tracking=interaction,stgcn_new_tracking=stgcn,
        stgcn_original=previous['current_stgcn'],quality=quality,elapsed_s=time.perf_counter()-started))
    write_json(out/'contexts.json',dict(contexts=contexts,entries=entries,labels=labels))
    print('FINISHED',cohort,'interaction',interaction['contact_hits'],interaction['negative_false_alarms'],
          'ST-GCN',stgcn['contact_hits'],stgcn['negative_false_alarms'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--cohort',choices=('expanded','coldstart','long_control'),required=True)
    torch.set_num_threads(2)
    args=parser.parse_args()
    run(args.out,args.cohort)
