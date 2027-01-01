"""Causal scene-relative V-JEPA probe; reused embeddings, source-separated fit."""
import json
from pathlib import Path
import numpy as np
import torch
from src.vjepa_contact_probe import load_features, fitted_head, forecasts, choose_threshold, current_scores
from src.compare_first_contact import replay, LOCKED
from src.foundation_io import sha256, write_json
from src.lock_splits import load_locked

ROOT=Path('outputs/first_contact_full_v1/colab_bundle/gpu_inputs/benchmark.json')
EMBED=Path('outputs/first_contact_full_v1/cpu128_embeddings')
COHORTS=('expanded','coldstart','long_control')


def relative_features(context, directory, receipt):
    indices, values=load_features(context,directory,receipt)
    if not len(indices):
        return indices,np.zeros((0,values.shape[1]+3),np.float32)
    times=np.array([float(context['records'][i]['t_s']) for i in indices])
    segments=np.array([context['records'][i]['segment_id'] for i in indices])
    out=[]; history=[]; previous=None
    for t,segment,vector in zip(times,segments,values):
        if previous is None or segment!=previous[0] or t-previous[1]>2:
            history=[]
        history=[(h,v) for h,v in history if t-h<=15]
        if history:
            baseline=np.mean([v for _,v in history],axis=0)
            delta=vector-baseline
            distance=float(np.linalg.norm(delta)/np.sqrt(len(vector)))
            span=min(1.,(t-history[0][0])/15)
            available=1.
        else:
            delta=np.zeros_like(vector);distance=span=available=0.
        out.append(np.r_[delta,distance,span,available])
        history.append((t,vector));previous=(segment,t)
    return indices,np.asarray(out,np.float32)


def run(out):
    manifest=json.loads(ROOT.read_text())
    receipt=json.loads((EMBED/'encoding.json').read_text())
    if receipt['input_manifest_sha256']!=sha256(ROOT) or manifest['locked_manifest_sha256']!=sha256(LOCKED):
        raise ValueError('Source or embedding provenance changed')
    fit=[c for c in manifest['contexts'] if c['role']=='fit']
    dev=[c for c in manifest['contexts'] if c['role']=='dev']
    locked={r['video_id']:r for r in load_locked(LOCKED)}
    if {c['group'] for c in fit}&{c['group'] for c in dev} or any(locked[c['video_id']]['split']!='train' for c in fit+dev):
        raise ValueError('Fit/development source overlap or locked test access')
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/'plan.json',dict(manifest_sha256=sha256(ROOT),encoding_sha256=sha256(EMBED/'encoding.json'),
        fit_sources=len(fit),dev_sources=len(dev),feature='past 15-second same-scene embedding delta',test_sources_used=0))
    candidates={}
    for penalty in (.1,1.,10.):
        head,counts=fitted_head(fit,EMBED,receipt,feature_loader=relative_features,penalty=penalty,
            rank_weight=.5,pairwise_ranking=True)
        threshold,reference,selection=choose_threshold(dev,forecasts(dev,head,EMBED,receipt,feature_loader=relative_features),manifest['baseline_threshold'])
        candidates[str(penalty)]=(head,counts,threshold,selection)
        print('development',penalty,counts,selection['contact_hits'],selection['negative_false_alarms'],selection['off_window_warnings'],flush=True)
    selected=max(candidates,key=lambda name:(candidates[name][3]['contact_hits'],-candidates[name][3]['negative_false_alarms'],-candidates[name][3]['off_window_warnings'],float(name)))
    head,counts,threshold,selection=candidates[selected]
    torch.save(dict(state=head.state_dict(),threshold=threshold,plan_sha256=sha256(out/'plan.json')) ,out/'candidate.pt')
    write_json(out/'development.json',dict(selected=selected,counts=counts,threshold=threshold,result=selection,reference=reference))
    seen={c['group'] for c in fit+dev}; diagnostics={}
    for name in COHORTS:
        folder=Path('outputs')/f'whole_recording_{name}_v1'
        contexts=json.loads((folder/'inputs/benchmark.json').read_text())['contexts']
        if seen&{c['group'] for c in contexts}: raise ValueError('Evaluation group overlap')
        seen.update(c['group'] for c in contexts)
        external=json.loads((folder/'features/encoding.json').read_text())
        if external['input_manifest_sha256']!=sha256(folder/'inputs/benchmark.json') or external['weights_sha256']!=receipt['weights_sha256']:
            raise ValueError('Evaluation embedding mismatch')
        old=json.loads((folder/'results.json').read_text())
        labels={s['source']:{k:s[k] for k in ('kind','contact_s','frame_interval_s','contact_frame') if k in s}
            for s in old['current_stgcn']['sources']}
        candidate,_=replay(contexts,forecasts(contexts,head,folder/'features',external,feature_loader=relative_features),labels,threshold)
        diagnostics[name]=dict(candidate=candidate,baseline=old['current_stgcn'],previous_rgb=old['mean_ranking_control'])
        print('replay',name,candidate['contact_hits'],candidate['contact_sources'],candidate['negative_false_alarms'],flush=True)
    write_json(out/'comparison.json',dict(diagnostics=diagnostics,selected=selected,threshold=threshold,test_sources_used=0))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    torch.set_num_threads(2);torch.manual_seed(73)
    run(p.parse_args().out)
