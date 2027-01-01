"""CPU auxiliary task: forecast observed pair separation without fight annotations."""
import json
from pathlib import Path
import numpy as np

from src.early_onset_cohort import load_index
from src.foundation_io import sha256
from src.lock_splits import load_locked
from src.pose_sequences import load_cache


def samples(arrays, diagonal):
    """Use continuous runs of the same two IDs with both shoulder pairs observed."""
    times = arrays['t']
    offsets = arrays['frame_offsets']
    run = []
    previous = None
    rows = []
    for i, t in enumerate(times):
        lo, hi = offsets[i:i+2]
        if hi-lo != 2 or not arrays['observed'][lo:hi,5:7].all():
            run.clear()
            previous = None
            continue
        key = (arrays['segment_id'][i], *sorted(arrays['track_ids'][lo:hi]))
        if key != previous or t-times[i-1] > 0.15:
            run.clear()
        previous = key
        centers = arrays['raw_keypoints'][lo:hi,5:7,:2].mean(axis=1)
        run.append((t, np.linalg.norm(centers[1]-centers[0])/diagonal))
        if len(run) < 19:
            continue
        # At 15 Hz: two past increments of ~0.2 s; future target ~0.8 s.
        # Only the last value is a target. Exclude irregular time intervals.
        a,b,c,d = (run[j] for j in (-19,-16,-13,-1))
        if max(abs((b[0]-a[0])-.2),abs((c[0]-b[0])-.2),abs((d[0]-c[0])-.8)) <= .065:
            rows.append([b[1]-a[1], c[1]-b[1], d[1]-c[1]])
    return np.asarray(rows).reshape(-1,3)


def pilot(root):
    locked = root/'data/foundation/v1/ubi_locked.csv'
    registry = {r['video_id']:r for r in load_locked(locked)}
    entries = load_index(root/'outputs/data_quality_v1/train_index.json',sha256(locked),registry,'train')
    manifest = root/'outputs/first_contact_full_v1/colab_bundle/gpu_inputs/benchmark.json'
    groups = {}
    split = {'fit':{}, 'dev':{}}
    for c in json.loads(manifest.read_text())['contexts']:
        role, key = c['role'], c['video_id']
        if role not in split:
            continue
        g = registry[key]['leakage_group']
        if groups.setdefault(g, role) != role:
            raise ValueError('Source group crosses roles')
        e = entries[key]
        if sha256(e['path']) != e['cache_sha256']:
            raise ValueError('Cache checksum mismatch')
        arrays, meta = load_cache(e['path'])
        if meta['source_sha256'] != e['source_sha256']:
            raise ValueError('Wrong cached source')
        split[role][key] = samples(arrays,np.linalg.norm(meta['frame_wh']))
    # Equal source weights. Fit future displacement from two past increments.
    fit = [v for v in split['fit'].values() if len(v)]
    x = np.concatenate([v[:,:2]/np.sqrt(len(v)) for v in fit])
    y = np.concatenate([v[:,2]/np.sqrt(len(v)) for v in fit])
    coef = np.linalg.lstsq(x,y,rcond=None)[0]
    dev = [v for v in split['dev'].values() if len(v)]
    def error(weights):
        return float(np.mean([np.abs(v[:,:2]@weights-v[:,2]).mean() for v in dev]))
    return {'target':'change in shoulder-center separation at +0.8 s, in image diagonals',
            'roles':{k:{'sources':len(v),'eligible_sources':sum(len(a)>0 for a in v.values()),
                        'eligible_windows':sum(map(len,v.values()))} for k,v in split.items()},
            'learned_weights':coef.tolist(), 'held_source_macro_MAE':{
                'persistence':error([0,0]), 'constant_velocity':error([2,2]), 'learned_linear':error(coef)}}


if __name__ == '__main__':
    print(json.dumps(pilot(Path(__file__).resolve().parents[1]),indent=2))
