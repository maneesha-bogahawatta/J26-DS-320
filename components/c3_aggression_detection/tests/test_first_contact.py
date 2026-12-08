import json
from types import SimpleNamespace

import numpy as np

from src.compare_first_contact import replay
from src.foundation_io import sha256
from src.vjepa_contact_probe import compare


def context(key, role, *, onset=None, dev_scores=None):
    times = (.8, 1.2, 1.6, 2., 2.4, 2.8, 3.2, 3.6, 4., 4.4, 4.8, 5.2)
    records = [dict(t_s=t, ids=[1, 2], segment_id=0, score=(dev_scores or [.1]*len(times))[i],
        train_target=int(1. <= onset-t <= 3.) if role == 'fit' and onset is not None else 0)
        for i, t in enumerate(times)]
    return dict(video_id=key, group=key, role=role, start=0., end=6., onset=onset, records=records)


def test_paired_evaluation_keeps_abstaining_fights_and_counts_control_hours():
    clips = [context('hit', 'external_evaluation'), context('miss', 'external_evaluation'),
        context('control', 'external_evaluation')]
    labels = {key: dict(kind='redid_contact', contact_s=4., frame_interval_s=.04) for key in ('hit', 'miss')}
    labels['control'] = dict(kind='ubi_no_fight_control', contact_s=None)
    report, timeline = replay(clips, [[.9]*12, [None]*12, [.9]*12], labels, .6)
    assert report['contact_recall_1_to_3_s'] == .5
    assert report['conservative_contact_hits'] == 1
    assert report['negative_false_alarms'] == 1
    assert report['negative_hours'] == 6./3600.
    assert len(timeline) == 36


def test_exported_receipt_fits_then_compares_on_unseen_sources(tmp_path):
    clips = [context('fit_fight', 'fit', onset=4.6), context('fit_control', 'fit'),
        context('dev_fight', 'dev', onset=4.6, dev_scores=[.1]*12), context('dev_control', 'dev'),
        context('external_fight', 'external_evaluation'), context('external_control', 'external_evaluation')]
    labels = dict(external_fight=dict(kind='redid_contact', contact_s=4.6, frame_interval_s=.04),
        external_control=dict(kind='ubi_no_fight_control', contact_s=None))
    manifest = tmp_path/'benchmark.json'
    manifest.write_text(json.dumps(dict(schema='c3_vjepa_contact_input_v1', baseline_threshold=.6,
        external_labels=labels, checkpoint_sha256='synthetic', annotation_sha256='synthetic', contexts=clips)))
    hashes = {}
    for clip in clips:
        key = clip['video_id']
        features = np.asarray([[int('fight' in key and 1.6 <= row['t_s'] <= 3.6), 0.]
            for row in clip['records']], np.float32)
        path = tmp_path/f'{key}.npz'
        np.savez(path, indices=np.arange(len(features)), embeddings=features)
        hashes[key] = sha256(path)
    (tmp_path/'encoding.json').write_text(json.dumps(dict(model='V-JEPA 2.1 ViT-B/16',
        input_manifest_sha256=sha256(manifest), embeddings_sha256=hashes)))
    out = tmp_path/'results'
    compare(SimpleNamespace(manifest=manifest, features=tmp_path, out=out))
    result = json.loads((out/'comparison.json').read_text())
    assert result['current_stgcn']['contact_hits'] == 0
    assert result['vjepa21']['contact_hits'] == 1
    assert result['vjepa21']['negative_false_alarms'] == 0
    assert json.loads((out/'selection.json').read_text())['frozen_before_external_scoring'] is True
