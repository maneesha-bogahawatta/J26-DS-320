"""Versioned cohorts, independent reviews, trailing windows and sealed final data."""
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.foundation_io import sha256, write_json
from src.pose_sequences import load_cache
from . import SCHEMA, LANGUAGES
from .model import SPEECH_DIM

COMPONENT = Path(__file__).resolve().parents[2]
ROLES = ('fit', 'dev', 'final')


def new_output(path):
    target = Path(path).resolve()
    if not target.is_relative_to(COMPONENT) or target.exists():
        raise ValueError('Choose a new output directory inside Component 03')
    target.mkdir(parents=True)
    return target


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def covered(coverage, start, end=None):
    end = start if end is None else end
    return any(a <= start <= end <= b for a, b in coverage)


def ranges(items, bounds):
    previous = -math.inf
    result = []
    for value in sorted(items):
        if len(value) != 2:
            raise ValueError('Intervals require two original-video timestamps')
        a, b = map(float, value)
        if not np.isfinite([a, b]).all() or not bounds[0] <= a < b <= bounds[1] or a < previous:
            raise ValueError('Invalid or overlapping intervals')
        result.append([a, b]); previous = b
    return result


def review_semantics(review, row):
    if review.get('independent_human_review') is not True or not str(review.get('reviewer', '')).strip():
        raise ValueError('Human identity and independent-review attestation required')
    if review.get('timestamp_basis') != 'original_video_seconds':
        raise ValueError('Review timestamps must use original_video_seconds')
    if review.get('source_sha256') != row['source_sha256']:
        raise ValueError('Review/source hash mismatch')
    coverage = ranges(review.get('coverage_s', []), row['bounds_s'])
    state = review.get('contact_state', 'uncertain')
    if state not in ('confirmed_visible', 'not_observed', 'uncertain', 'already_in_progress'):
        raise ValueError('Unknown contact state')
    contact = review.get('contact_s')
    if contact is not None:
        contact = float(contact)
        if not math.isfinite(contact) or not covered(coverage, contact):
            raise ValueError('Contact lies outside reviewed coverage')
    if state == 'confirmed_visible':
        if review.get('contact_definition') != 'visible_strike_push_kick_or_grapple_v1':
            raise ValueError('Explicit first harmful-contact definition required')
        if contact is None or review.get('contact_personally_observed') is not True or review.get('contact_not_from_dataset_boundary') is not True:
            raise ValueError('Contact requires direct observation, not an imported fight onset')
    elif contact is not None:
        raise ValueError('Uncertain/absent contact cannot assert a timestamp')
    physical = ranges(review.get('physical_intervals_s', []), row['bounds_s'])
    cues = ranges(review.get('cue_intervals_s', []), row['bounds_s'])
    if any(not covered(coverage, a, b) for a, b in physical+cues):
        raise ValueError('Labels exceed reviewed coverage')
    if contact is not None and (any(b >= contact for a, b in cues) or any(a < contact for a, b in physical)):
        raise ValueError('Cue/contact/physical timing contradicts first contact')
    if state == 'not_observed' and physical:
        raise ValueError('Physical aggression contradicts a no-contact control')
    if contact is not None and review.get('physical_review_complete') is True and not any(abs(a-contact) <= .1 for a, b in physical):
        raise ValueError('Complete physical labels must include the observed first contact')
    verbal = []
    for item in review.get('verbal', []):
        a, b = ranges([[item['start_s'], item['end_s']]], row['bounds_s'])[0]
        if not covered(coverage, a, b) or item['language'] not in LANGUAGES:
            raise ValueError('Verbal label coverage/language invalid')
        if item['label'] not in ('threat', 'insult', 'non_aggressive', 'uncertain'):
            raise ValueError('Unknown verbal label')
        verbal.append(dict(start_s=a, end_s=b, label=item['label'], language=item['language']))
    return dict(coverage_s=coverage, contact_state=state, contact_s=contact,
                contact_review_complete=review.get('contact_review_complete') is True,
                physical_review_complete=review.get('physical_review_complete') is True,
                physical_intervals_s=physical, cue_intervals_s=cues,
                verbal=sorted(verbal, key=lambda v: (v['start_s'], v['end_s'], v['language'])))


def reconcile(row, submissions):
    semantic = []
    people = set()
    for review in submissions:
        who = str(review.get('reviewer', '')).strip().casefold()
        if who in people:
            raise ValueError('Duplicate reviewer cannot supply independent agreement')
        people.add(who)
        semantic.append(review_semantics(review, row))
    if len(semantic) < 2:
        return None, 'needs_two_independent_reviews'
    if any(s != semantic[0] for s in semantic[1:]):
        return None, 'review_disagreement'
    if not semantic[0]['coverage_s']:
        return None, 'unreviewed'
    return semantic[0], 'independently_reviewed'


def load_cohort(path, review_paths=()):
    path = Path(path).resolve()
    cohort = read_json(path)
    if cohort.get('schema') != SCHEMA or not isinstance(cohort.get('sources'), list):
        raise ValueError('Expected RCF cohort manifest')
    source_ids = [r['source_id'] for r in cohort['sources']]
    if len(source_ids) != len(set(source_ids)):
        raise ValueError('Duplicate source IDs')
    evidence = defaultdict(list)
    for location in review_paths:
        form = read_json(location)
        if form.get('manifest_sha256') != sha256(path):
            raise ValueError('Review form belongs to a different cohort version')
        for record in form.get('records', []):
            if record.get('source_id') not in source_ids:
                raise ValueError('Unknown review source')
            evidence[record['source_id']].append(record)
    groups = {}
    contents = {}
    locked = COMPONENT/'data/foundation/v1/ubi_locked.csv'
    protected = set()
    locked_roles = {}
    if locked.exists():
        from src.foundation_io import read_csv
        for original in read_csv(locked):
            digest = original['content_sha256']
            locked_roles[digest] = original['split']
            if original['split'] == 'test':
                protected.add(digest)
    rows = []
    occupied = defaultdict(list)
    for raw in cohort['sources']:
        row = dict(raw)
        role = row.get('role')
        if role not in ROLES or not row.get('source_group'):
            raise ValueError('Explicit fit/dev/final role and parent recording group required')
        if row.get('kind', 'video') not in ('video', 'speech'):
            raise ValueError('Source kind must be video or speech')
        bounds = row.get('bounds_s')
        if not bounds or len(bounds) != 2 or not np.isfinite(bounds).all() or not 0 <= bounds[0] < bounds[1]:
            raise ValueError('Finite original-video source bounds required')
        for field in ('media', 'pose_cache', 'speech_cache'):
            if row.get(field):
                candidate = Path(row[field])
                row[field] = str((candidate if candidate.is_absolute() else path.parent/candidate).resolve())
        if not row.get('media') or sha256(row['media']) != row.get('source_sha256'):
            raise ValueError('Source media missing or changed')
        digest = row['source_sha256']
        if any(max(a, bounds[0]) < min(b, bounds[1]) for a, b in occupied[digest]):
            raise ValueError('Overlapping excerpts of the same media would duplicate evaluation time')
        occupied[digest].append(bounds)
        if digest in protected:
            raise ValueError('Existing locked UBI test sources are excluded from the new experiment')
        if locked_roles.get(digest) == 'val' and role == 'fit':
            raise ValueError('Existing locked validation source cannot become fitting data')
        if role == 'final' and digest in locked_roles:
            raise ValueError('Use fresh external sources for the new sealed final cohort')
        identifiers = [('group', row['source_group'])] + [('speaker', str(s)) for s in row.get('speaker_groups', [])]
        for identity in identifiers:
            if identity in groups and groups[identity] != role:
                raise ValueError('Parent recording/speaker leakage across roles')
            groups[identity] = role
        if digest in contents and contents[digest] != role:
            raise ValueError('Renamed/duplicate media crosses roles')
        contents[digest] = role
        if row.get('purpose', 'contexts') not in ('contexts', 'normal_hours'):
            raise ValueError('Unknown source purpose')
        row['review'], row['review_status'] = reconcile(row, evidence[row['source_id']])
        row['raw_reviews'] = evidence[row['source_id']]
        if row['review'] and row.get('purpose') == 'normal_hours':
            r = row['review']
            if r['contact_state'] != 'not_observed' or not r['contact_review_complete'] or r['physical_intervals_s']:
                raise ValueError('Normal-hour evaluation requires explicitly reviewed no-contact footage')
        rows.append(row)
    return rows, dict(schema=SCHEMA, manifest_sha256=sha256(path),
                     reviews_sha256=[sha256(p) for p in review_paths], split_seed=73,
                     counts=dict(Counter(r['role'] for r in rows)))


def assign_roles(sources, seed=73):
    """New external sources only: deterministic group-stratified 60/20/20 assignment."""
    grouped = defaultdict(list)
    for row in sources:
        if 'outcome_stratum' not in row:
            raise ValueError('Declare contact/control stratum before assigning roles')
        grouped[row['source_group']].append(row)
    strata = defaultdict(list)
    for group, rows in grouped.items():
        labels = {r['outcome_stratum'] for r in rows}
        if len(labels) != 1:
            raise ValueError('One parent group must have one declared split stratum')
        strata[next(iter(labels))].append(group)
    assignment = {}
    for groups in strata.values():
        groups = sorted(groups, key=lambda g: hashlib.sha256(f'{seed}:{g}'.encode()).hexdigest())
        n = len(groups); a = round(.6*n); b = a+round(.2*n)
        for i, group in enumerate(groups):
            assignment[group] = 'fit' if i < a else 'dev' if i < b else 'final'
    return [dict(row, role=assignment[row['source_group']]) for row in sources]


def targets_at(t, review, boundary=.1):
    y = np.zeros(3, np.int64); mask = np.zeros(3, bool); language = ''
    if review is None or not covered(review['coverage_s'], t):
        return y, mask, language
    contact = review['contact_s']
    state = review['contact_state']
    if review['contact_review_complete'] and state in ('confirmed_visible', 'not_observed'):
        if contact is not None and t < contact:
            remaining = contact-t
            if covered(review['coverage_s'], t, min(t+3., contact)) and all(abs(remaining-k) >= boundary for k in range(4)):
                y[0] = int(math.ceil(remaining)) if remaining <= 3 else 0
                mask[0] = True
        elif contact is None and covered(review['coverage_s'], t, t+3.):
            mask[0] = True
    if review['physical_review_complete']:
        edges = [edge for pair in review['physical_intervals_s'] for edge in pair]
        if not any(abs(t-edge) < boundary for edge in edges):
            y[1] = int(any(a <= t < b for a, b in review['physical_intervals_s']))
            mask[1] = True
    speech = [v for v in review['verbal'] if v['start_s'] <= t <= v['end_s']]
    known = {(v['label'], v['language']) for v in speech}
    if len(known) == 1:
        label, language = next(iter(known))
        if label != 'uncertain':
            y[2] = int(label in ('threat', 'insult')); mask[2] = True
    return y, mask, language


def trailing_window(arrays, cutoff, frames=91):
    """Anchor identities to the current frame; reset at cuts, ID changes or gaps."""
    ix = int(np.searchsorted(arrays['t'], cutoff, side='right'))-1
    shape = (frames, 17, 2)
    result = dict(sk=np.zeros((*shape, 3), np.float32), observed_mask=np.zeros(shape, bool),
                  temporal_mask=np.zeros(frames, bool), frame_times=np.full(frames, -1., np.float64),
                  selected_ids=np.full(2, -1, np.int64), quality=np.float32(0.),
                  valid_pose=False, segment_id=-1)
    if ix < 0 or cutoff-arrays['t'][ix] > .1:
        return result
    offsets = arrays['frame_offsets']
    begin, end = offsets[ix:ix+2]
    current = [j for j in range(begin, end) if arrays['observed'][j].sum() >= 6]
    if len(current) != 2:  # no silent top-two selection in crowds
        return result
    selected = sorted(int(arrays['track_ids'][j]) for j in current)
    start = ix
    while start > 0 and ix-start+1 < frames:
        previous = start-1
        if arrays['segment_id'][previous] != arrays['segment_id'][ix] or arrays['t'][start]-arrays['t'][previous] > .35:
            break
        a, b = offsets[previous:previous+2]
        ids = {int(arrays['track_ids'][j]) for j in range(a, b) if arrays['observed'][j].sum() >= 6}
        if ids and not ids.issubset(set(selected)):
            break
        if arrays['t'][ix]-arrays['t'][previous] > (frames-1)/15.+1e-6:
            break
        start = previous
    quality = []
    for position, i in enumerate(range(start, ix+1), start=frames-(ix-start+1)):
        result['temporal_mask'][position] = True
        result['frame_times'][position] = arrays['t'][i]
        a, b = offsets[i:i+2]
        for j in range(a, b):
            track = int(arrays['track_ids'][j])
            if track in selected:
                slot = selected.index(track)
                result['sk'][position, :, slot] = arrays['keypoints'][j]
                result['observed_mask'][position, :, slot] = arrays['observed'][j]
                quality.append(float(arrays['quality'][j, 4]))
    result.update(selected_ids=np.array(selected), quality=np.float32(np.mean(quality)),
                  segment_id=int(arrays['segment_id'][ix]))
    result['valid_pose'] = bool(result['temporal_mask'].sum() >= 8 and result['quality'] >= .45)
    return result


def load_source(row, authenticate=True):
    if authenticate and sha256(row['media']) != row['source_sha256']:
        raise ValueError('Source changed after preparation')
    arrays = None
    if row.get('pose_cache'):
        if row.get('pose_cache_sha256') and sha256(row['pose_cache']) != row['pose_cache_sha256']:
            raise ValueError('Changed pose cache')
        arrays, meta = load_cache(row['pose_cache'])
        if meta['source_sha256'] != row['source_sha256'] or abs(meta['sample_fps']-15) > 1e-8:
            raise ValueError('Pose cache must match source and 15 FPS contract')
        if meta.get('extracted_start_s', 0) > row['bounds_s'][0]+.1 or meta['extracted_end_s'] < row['bounds_s'][1]-.1:
            raise ValueError('Pose cache does not cover declared recording bounds')
    speech = None
    if row.get('speech_cache'):
        from .speech import load_speech_cache
        speech = load_speech_cache(row['speech_cache'], row['source_sha256'])
        if row.get('speech_cache_sha256') and sha256(row['speech_cache']) != row['speech_cache_sha256']:
            raise ValueError('Changed speech cache')
    return arrays, speech


def source_samples(row, frames=91, step=.2):
    arrays, speech = load_source(row)
    start, stop = row['bounds_s']
    cutoffs = (speech['t'][(speech['t'] >= start) & (speech['t'] <= stop)]
               if row.get('kind') == 'speech' and speech is not None else np.arange(start, stop-1e-8, step))
    for t in cutoffs:
        sample = trailing_window(arrays, float(t), frames) if arrays is not None else trailing_empty(frames)
        sample['cutoff_s'] = float(t)
        sample['speech'] = np.zeros(SPEECH_DIM, np.float32)
        sample['speech_available'] = False
        sample['speech_end_s'] = -1.
        sample['language'] = ''
        if speech is not None:
            j = int(np.searchsorted(speech['t'], t, side='right'))-1
            if j >= 0 and 0 <= t-speech['t'][j] <= 1.01:
                sample['speech'] = speech['features'][j]
                sample['speech_available'] = bool(speech['available'][j])
                sample['speech_end_s'] = float(speech['t'][j])
                sample['language'] = str(speech['language'][j])
        y, mask, language = targets_at(float(t), row.get('review'))
        if sample['speech_available']:
            voice_y, voice_mask, language = targets_at(sample['speech_end_s'], row.get('review'))
            y[2], mask[2] = voice_y[2], voice_mask[2]
        mask[:2] &= sample['valid_pose']
        mask[2] &= sample['speech_available']
        if language and language != sample['language']:
            mask[2] = False
        sample.update(targets=y, target_mask=mask, source_id=row['source_id'],
                      source_group=row['source_group'], language=language or sample['language'])
        review = row.get('review')
        sample['contrastive_control'] = bool(review and review['contact_state'] == 'not_observed' and review['contact_review_complete'])
        sample['verbal_key'] = ''
        if row.get('review'):
            matches = [v for v in row['review']['verbal'] if v['start_s'] <= sample['speech_end_s'] <= v['end_s']]
            if len(matches) == 1:
                v = matches[0]
                sample['verbal_key'] = f"{row['source_id']}:{v['start_s']}:{v['end_s']}:{v['language']}"
        mask_pose = sample['observed_mask'][-1]
        xy = sample['sk'][-1, ..., :2]
        centers = (xy*mask_pose[..., None]).sum(0)/np.maximum(1, mask_pose.sum(0))[:, None]
        motion = 0.
        if sample['temporal_mask'][-2:].all():
            both = sample['observed_mask'][-1] & sample['observed_mask'][-2]
            motion = float(np.linalg.norm(sample['sk'][-1, ..., :2]-sample['sk'][-2, ..., :2], axis=-1)[both].mean()) if both.any() else 0.
        sample['nuisance'] = np.asarray([np.linalg.norm(centers[0]-centers[1]), motion, sample['quality']], np.float32)
        yield sample


def trailing_empty(frames):
    return dict(sk=np.zeros((frames, 17, 2, 3), np.float32), observed_mask=np.zeros((frames, 17, 2), bool),
                temporal_mask=np.zeros(frames, bool), frame_times=np.full(frames, -1., np.float64),
                selected_ids=np.full(2, -1, np.int64), quality=np.float32(0), valid_pose=False, segment_id=-1)


FIELDS = ('sk', 'observed_mask', 'temporal_mask', 'frame_times', 'speech', 'speech_available',
          'targets', 'target_mask', 'nuisance', 'contrastive_control', 'cutoff_s', 'source_id', 'source_group', 'language', 'verbal_key')


def materialize(rows, frames, target):
    values = defaultdict(list)
    for row in rows:
        if row.get('review') is None:
            continue
        for sample in source_samples(row, frames):
            if sample['target_mask'].any():
                for key in FIELDS:
                    values[key].append(sample[key])
    if not values:
        return dict(windows=0, labels=[0, 0, 0], positives=[0, 0, 0])
    arrays = {key: np.asarray(value) for key, value in values.items()}
    with Path(target).open('xb') as stream:
        np.savez_compressed(stream, **arrays)
    return dict(windows=len(arrays['sk']), labels=arrays['target_mask'].sum(0).tolist(),
                positives=((arrays['targets'] > 0)*arrays['target_mask']).sum(0).tolist())


def prepare(manifest, review_paths, output, frames=91, extract_missing=False, weights=None, speech_index=None):
    if frames not in (48, 91):
        raise ValueError('Predeclared histories are 48 and 91 frames')
    rows, provenance = load_cohort(manifest, review_paths)
    output = new_output(output)
    index = read_json(speech_index) if speech_index else {}
    for row in rows:
        if row['source_id'] in index:
            row['speech_cache'] = str(Path(index[row['source_id']]).resolve())
        if extract_missing and row['role'] != 'final' and row.get('review') and row.get('kind', 'video') == 'video' and not row.get('pose_cache'):
            from src.pose_sequences import extract_video
            cache, _ = extract_video(dict(video=row['media'], video_id=row['source_id'], content_sha256=row['source_sha256']),
                output/'pose_cache', weights=weights or str(COMPONENT/'yolo11n-pose.pt'),
                start=row['bounds_s'][0], end=row['bounds_s'][1], device='cpu')
            row['pose_cache'] = str(cache.resolve())
        for key in ('pose_cache', 'speech_cache'):
            if row.get(key):
                row[key+'_sha256'] = sha256(row[key])
    summary = {}
    for role in ('fit', 'dev'):
        summary[role] = materialize([r for r in rows if r['role'] == role and r.get('purpose') != 'normal_hours'], frames, output/(role+'.npz'))
        eligible = [r for r in rows if r['role'] == role and r.get('review') and r.get('purpose') != 'normal_hours']
        summary[role]['contact_source_groups'] = len({r['source_group'] for r in eligible if r['review']['contact_state'] == 'confirmed_visible' and r['review']['contact_review_complete']})
        summary[role]['control_source_groups'] = len({r['source_group'] for r in eligible if r['review']['contact_state'] == 'not_observed' and r['review']['contact_review_complete']})
    provenance.update(frames=frames, source_records=rows, summary=summary,
                      review_status=dict(Counter(r['review_status'] for r in rows)),
                      final_features_materialized=False,
                      array_sha256={r: sha256(output/(r+'.npz')) for r in ('fit', 'dev') if (output/(r+'.npz')).exists()})
    write_json(output/'metadata.json', provenance)
    write_json(output/'readiness.json', readiness(summary))
    return provenance


def readiness(summary, task='physical'):
    blockers = []
    head = 2 if task == 'verbal' else 0
    for role in ('fit', 'dev'):
        report = summary.get(role, {})
        n = report.get('labels', [0, 0, 0])[head]
        positive = report.get('positives', [0, 0, 0])[head]
        if positive == 0 or n-positive == 0:
            blockers.append(f'{role} needs usable independently reviewed positive and negative {task} windows')
        if task == 'physical' and (not report.get('contact_source_groups') or not report.get('control_source_groups')):
            blockers.append(f'{role} needs independently reviewed contact and non-escalating control source groups')
    return dict(ready=not blockers, blockers=blockers, task=task, scientific_performance_established=False)


class WindowDataset(Dataset):
    def __init__(self, folder, role):
        if role not in ('fit', 'dev'):
            raise ValueError('Final sources cannot enter a training dataset')
        self.meta = read_json(Path(folder)/'metadata.json')
        path = Path(folder)/(role+'.npz')
        if self.meta.get('schema') != SCHEMA or sha256(path) != self.meta['array_sha256'][role]:
            raise ValueError('Prepared dataset provenance mismatch')
        with np.load(path, allow_pickle=False) as z:
            self.arrays = {key: z[key] for key in z.files}

    def __len__(self):
        return len(self.arrays['sk'])

    def __getitem__(self, index):
        result = {}
        for key, value in self.arrays.items():
            item = value[index]
            result[key] = str(item) if value.dtype.kind in ('U', 'S') else torch.as_tensor(np.array(item, copy=True))
        return result
