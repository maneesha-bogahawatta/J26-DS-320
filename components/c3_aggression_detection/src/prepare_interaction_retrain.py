"""Rebuild existing fitting/development contexts with frozen recovery settings."""
import argparse
import json
from pathlib import Path

import torch

from src.compare_first_contact import baseline, LOCKED, CHECKPOINT, POSE_MODEL
from src.early_onset_experiment import collect, onset_target
from src.foundation_io import sha256, write_json
from src.interaction_cpu import ROOT
from src.lock_splits import load_locked
from src.pose_sequences import extract_video


def prepare(out, role, offset=0, stop=None):
    original=json.loads(ROOT.read_text())
    if sha256(LOCKED)!=original['locked_manifest_sha256']:
        raise ValueError('Locked sources changed')
    selected=[c for c in original['contexts'] if c['role']==role]
    rows={r['video_id']:r for r in load_locked(LOCKED)}
    if any(rows[c['video_id']]['split']!='train' or rows[c['video_id']]['leakage_group']!=c['group'] for c in selected):
        raise ValueError('Requires original training groups')
    directory=out/role
    directory.mkdir(parents=True,exist_ok=True)
    write_json(directory/'plan.json',dict(original_sha256=sha256(ROOT),role=role,
        sources=[c['video_id'] for c in selected],detector_confidence=.1,image_size=960,
        sample_fps=15,labels='Existing weak publisher-onset labels',test_sources_used=0))
    model,ck=baseline(LOCKED,CHECKPOINT,POSE_MODEL)
    contexts,entries=[],{}
    for n,c in enumerate(selected[offset:stop],offset+1):
        key=c['video_id']; row=rows[key]
        path,meta=extract_video(row,directory/'pose',start=c['start'],end=c['end'],
                               detection_confidence=.1,image_size=960)
        entry=dict(path=str(path),cache_sha256=sha256(path),source_sha256=meta['source_sha256'])
        fresh=collect(model,{key:row},{key:entry},{key:role},ck['feature_contract'],inference_only=True)[0]
        records=[dict(t_s=r['t_s'],segment_id=r['segment_id'],ids=r.get('ids',[]),
            score=float(r['baseline'][0]) if r['valid_pose'] else None,
            train_target=onset_target(r['t_s'],c['onset'],c['duration'],training=True) if role=='fit' else None)
            for r in fresh['records']]
        context=dict(fresh,records=records)
        write_json(directory/(key+'.json'),dict(context=context,entry=entry))
        contexts.append(context);entries[key]=entry
        print('PREPARED',role,n,'/',len(selected),key,flush=True)
    if offset == 0 and stop is None:
        write_json(directory/'contexts.json',dict(contexts=contexts,entries=entries))


def merge(out):
    original=json.loads(ROOT.read_text())
    parts=[]
    for role in ('fit','dev'):
        selected=[c for c in original['contexts'] if c['role']==role]
        contexts=[];entries={}
        for source in selected:
            key=source['video_id']
            payload=json.loads((out/role/(key+'.json')).read_text())
            context,entry=payload['context'],payload['entry']
            if context['video_id']!=key or context['group']!=source['group'] or context['role']!=role:
                raise ValueError('Prepared source identity mismatch')
            if sha256(entry['path'])!=entry['cache_sha256']:
                raise ValueError('Prepared cache hash mismatch')
            contexts.append(context);entries[key]=entry
        part=dict(contexts=contexts,entries=entries)
        write_json(out/role/'contexts.json',part)
        parts.append(part)
    contexts=[c for p in parts for c in p['contexts']]
    entries={k:v for p in parts for k,v in p['entries'].items()}
    write_json(out/'benchmark.json',dict(original,contexts=contexts,external_labels={}))
    write_json(out/'pose_index.json',dict(entries=entries,locked_manifest_sha256=sha256(LOCKED)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--role',choices=('fit','dev','merge'),required=True)
    p.add_argument('--offset',type=int,default=0,help='Precompute a suffix of sources without writing the aggregate manifest')
    p.add_argument('--stop',type=int,help='Exclusive source index for a cache preparation chunk')
    args=p.parse_args()
    torch.set_num_threads(2)
    if args.role=='merge':
        merge(args.out)
    else:
        if args.offset < 0:
            p.error('Offset must be nonnegative')
        if args.stop is not None and args.stop <= args.offset:
            p.error('Stop must exceed offset')
        prepare(args.out,args.role,args.offset,args.stop)
