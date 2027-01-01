"""Blank independent review exports; never relabel AI or weak evidence as human."""
from pathlib import Path
import json

from src.foundation_io import read_csv, sha256, write_json, write_new
from . import SCHEMA
from .data import COMPONENT, read_json, new_output


def blank_review(row):
    return dict(source_id=row['source_id'], source_sha256=row['source_sha256'], reviewer='',
        independent_human_review=False, timestamp_basis='original_video_seconds', coverage_s=[],
        contact_state='uncertain', contact_s=None, contact_personally_observed=False,
        contact_definition='visible_strike_push_kick_or_grapple_v1',
        contact_not_from_dataset_boundary=False, contact_review_complete=False,
        physical_review_complete=False, physical_intervals_s=[], cue_intervals_s=[], verbal=[], notes='')


def export_forms(manifest, output):
    manifest = Path(manifest).resolve(); cohort = read_json(manifest)
    if cohort.get('schema') != SCHEMA:
        raise ValueError('Expected RCF cohort')
    form = dict(schema=SCHEMA, manifest_sha256=sha256(manifest), records=[blank_review(r) for r in cohort['sources']])
    for name in ('reviewer_A', 'reviewer_B'):
        write_json(output/(name+'.json'), form)
    media = []
    for row in cohort['sources']:
        path = Path(row['media'])
        path = path if path.is_absolute() else manifest.parent/path
        media.append(dict(source_id=row['source_id'], url=path.resolve().as_uri(), bounds=row['bounds_s'], role=row['role']))
    config = json.dumps(dict(form=form, media=media), ensure_ascii=True).replace('<', '\\u003c')
    template = Path(__file__).with_name('review.html').read_text(encoding='utf-8')
    write_new(output/'review.html', template.replace('__RCF_CONFIG__', config))


def pilot(output, pack=None):
    pack_path = Path(pack) if pack else COMPONENT/'data/reviewed_annotations/quick_human_v1/pack.json'
    pack = read_json(pack_path)
    locked = {r['video_id']: r for r in read_csv(COMPONENT/'data/foundation/v1/ubi_locked.csv')}
    caches = {}
    for index_path in (COMPONENT/'data/pose_cache/quick_v1/pilot_train_index.json',
                       COMPONENT/'data/pose_cache/advanced_v1/val_index.json'):
        if index_path.exists():
            caches.update(read_json(index_path)['entries'])
    sources = []
    for clip in pack['clips']:
        original = locked[clip['video_id']]
        if original['split'] == 'test':
            raise ValueError('Protected test footage cannot enter annotation pilot')
        source = dict(source_id=clip['clip_id'], media=original['video'], source_sha256=original['content_sha256'],
            source_group=original['leakage_group'], role='fit' if original['split'] == 'train' else 'dev',
            bounds_s=[clip['clip_start_s'], clip['clip_end_s']], kind='video', purpose='contexts',
            note='Original video clock; blank reviews; no imported precursor/contact label')
        entry = caches.get(original['video_id'])
        if entry:
            from src.pose_sequences import load_cache
            _, meta = load_cache(entry['path'])
            if meta.get('extracted_start_s', 0) <= source['bounds_s'][0]+.1 and meta['extracted_end_s'] >= source['bounds_s'][1]-.1:
                source['pose_cache'] = entry['path']
        sources.append(source)
    output = new_output(output)
    write_json(output/'cohort.json', dict(schema=SCHEMA, sources=sources,
        purpose='Existing 20-clip annotation pilot, not the new external final benchmark'))
    export_forms(output/'cohort.json', output)
    write_json(output/'status.json', dict(clips=len(sources), verified_labels_created=0,
        model_trained=False, sealed_final_sources=0, next_action='Two humans independently complete and export review forms'))
    return output
