"""Scientific-integrity and causal-behaviour checks, not an accuracy benchmark."""
import copy
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.causal_pose import PoseConfig
from src.foundation_io import sha256, write_json
from src.pose_sequences import pack_frames, save_cache
from src.response_forecast import SCHEMA, VARIANTS
from src.response_forecast.data import (COMPONENT, trailing_window, targets_at, review_semantics,
    reconcile, load_cohort, assign_roles, prepare, readiness, source_samples, WindowDataset)
from src.response_forecast.model import ResponseForecastNet, research_loss, normalize_pose
from src.response_forecast.speech import cache_speech, load_speech_cache, audio_prefix
from src.response_forecast.evaluation import (continuous_report, warning_episodes, select_threshold,
    classification_report, paired_bootstrap)
from src.response_forecast.training import fit, load_selected


def fixture(n=110, cut=None, identity_change=None):
    frames = []
    for i in range(n):
        joints = np.zeros((2, 17, 3), np.float32)
        for p in range(2):
            joints[p, :, 0] = 60+p*130+np.arange(17)+i*.1
            joints[p, :, 1] = 30+np.arange(17)*3
            joints[p, :, 2] = .9
        ids = [1, 2 if identity_change is None or i < identity_change else 3]
        frames.append(dict(t=i/15., frame_index=i, keypoints=joints, boxes=np.array([[30, 10, 120, 100], [160, 10, 250, 100]]),
                           track_ids=np.array(ids), scene_cut=i == cut))
    return pack_frames(frames, (320, 200)), frames


def tensor_fixture():
    torch.manual_seed(73)
    x = torch.rand(2, 91, 17, 2, 3); x[..., 2] = .9
    return dict(sk=x, observed_mask=torch.ones(x.shape[:-1], dtype=torch.bool),
                temporal_mask=torch.ones((2, 91), dtype=torch.bool),
                frame_times=torch.arange(91).double().repeat(2, 1)/15)


def raw_review(row, who='A', contact=5.):
    return dict(source_id=row['source_id'], source_sha256=row['source_sha256'], reviewer=who,
        independent_human_review=True, timestamp_basis='original_video_seconds', coverage_s=[row['bounds_s']],
        contact_state='confirmed_visible' if contact is not None else 'not_observed', contact_s=contact,
        contact_definition='visible_strike_push_kick_or_grapple_v1', contact_personally_observed=contact is not None,
        contact_not_from_dataset_boundary=True, contact_review_complete=True, physical_review_complete=True,
        physical_intervals_s=[[contact, row['bounds_s'][1]]] if contact is not None else [],
        cue_intervals_s=[[3., 4.5]] if contact is not None else [], verbal=[])


class ResponseModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_variants_budget_monotone_horizons_and_gradients(self):
        batch = tensor_fixture()
        for variant in VARIANTS:
            model = ResponseForecastNet(variant).eval()
            self.assertLess(sum(p.numel() for p in model.parameters()), 1_000_000)
            out = model(**batch)
            self.assertEqual(out['forecast_logits'].shape, (2, 4))
            self.assertTrue((torch.diff(out['risk_scores'], dim=-1) >= 0).all())
            out['forecast_logits'].sum().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_person_slot_swap_and_ignored_padding(self):
        batch = tensor_fixture(); model = ResponseForecastNet().eval()
        first = model(**batch)
        swapped = dict(batch, sk=batch['sk'].flip(3), observed_mask=batch['observed_mask'].flip(3))
        second = model(**swapped)
        torch.testing.assert_close(first['forecast_logits'], second['forecast_logits'], atol=1e-6, rtol=1e-6)
        padded = {key: value.clone() for key, value in batch.items()}
        padded['temporal_mask'][:, :10] = False; padded['observed_mask'][:, :10] = False
        before = model(**padded)
        padded['sk'][:, :10] = float('nan'); padded['frame_times'][:, :10] = float('nan')
        after = model(**padded)
        torch.testing.assert_close(before['forecast_logits'], after['forecast_logits'])

    def test_backbone_does_not_read_future_frames(self):
        batch = tensor_fixture(); model = ResponseForecastNet().eval()
        def encode(n):
            x, *_ = normalize_pose(batch['sk'][:, :n], batch['observed_mask'][:, :n], batch['frame_times'][:, :n])
            for layer in model.blocks:
                x = layer(x, batch['observed_mask'][:, :n])
            return x
        prefix = encode(40)
        batch['sk'][:, 40:, ..., :2] += 100
        torch.testing.assert_close(prefix, encode(91)[:, :40])

    def test_empty_pose_and_missing_speech_cannot_assert_results(self):
        batch = tensor_fixture(); model = ResponseForecastNet().eval()
        batch['observed_mask'][:] = False; batch['temporal_mask'][:] = False
        out = model(**batch, speech=torch.full((2, 780), float('nan')), speech_available=torch.zeros(2, dtype=torch.bool))
        self.assertFalse(out['valid_pose'].any()); self.assertFalse(out['verbal_available'].any())
        self.assertTrue(torch.isfinite(out['forecast_logits']).all())

    def test_loss_masks_unknown_labels_and_supports_audio_only_examples(self):
        batch = tensor_fixture(); model = ResponseForecastNet().eval()
        batch.update(speech=torch.randn(2, 780), speech_available=torch.ones(2, dtype=torch.bool))
        out = model(**batch)
        labels = dict(targets=torch.tensor([[1, 1, 1], [0, 0, 0]]),
            target_mask=torch.zeros(2, 3, dtype=torch.bool), nuisance=torch.zeros(2, 3))
        self.assertEqual(float(research_loss(out, labels)['total'].detach()), 0.)
        labels['target_mask'][:, 2] = True
        labels['target_mask'][:, :2] = False
        losses = research_loss(out, labels)
        self.assertGreater(float(losses['verbal'].detach()), 0.)
        self.assertEqual(float(losses['forecast'].detach()), 0.)


class ResponseDataTests(unittest.TestCase):
    def test_six_second_prefix_scene_cut_and_identity_reset(self):
        arrays, _ = fixture()
        sample = trailing_window(arrays, 6.)
        self.assertEqual(sample['temporal_mask'].sum(), 91)
        self.assertAlmostEqual(sample['frame_times'][-1]-sample['frame_times'][0], 6.)
        arrays['keypoints'][arrays['frame_offsets'][91]:, :, :2] = 99
        replay = trailing_window(arrays, 6.)
        np.testing.assert_array_equal(sample['sk'], replay['sk'])
        for arrays, _ in (fixture(cut=85), fixture(identity_change=85)):
            sample = trailing_window(arrays, 6.)
            self.assertEqual(sample['temporal_mask'].sum(), 6)
            self.assertFalse(sample['valid_pose'])

    def test_target_semantics_unknown_followup_and_after_contact(self):
        row = dict(source_id='x', source_sha256='a', bounds_s=[0, 10])
        review = review_semantics(raw_review(row), row)
        for t, target in ((1.5, 0), (2.5, 3), (3.5, 2), (4.5, 1)):
            y, mask, _ = targets_at(t, review)
            self.assertTrue(mask[0]); self.assertEqual(y[0], target)
        self.assertFalse(targets_at(5.2, review)[1][0])
        normal = review_semantics(raw_review(row, contact=None), row)
        self.assertTrue(targets_at(6., normal)[1][0])
        self.assertFalse(targets_at(8., normal)[1][0])
        self.assertFalse(targets_at(4.95, review)[1][0])
        self.assertFalse(targets_at(4., None)[1].any())

    def test_independence_disagreement_and_visible_contact_attestation(self):
        row = dict(source_id='x', source_sha256='a', bounds_s=[0, 10])
        a = raw_review(row); b = raw_review(row, 'B')
        self.assertEqual(reconcile(row, [a, b])[1], 'independently_reviewed')
        with self.assertRaises(ValueError): reconcile(row, [a, a])
        b['contact_s'] = 5.1; b['physical_intervals_s'] = [[5.1, 10]]
        self.assertIsNone(reconcile(row, [a, b])[0])
        a['contact_not_from_dataset_boundary'] = False
        with self.assertRaises(ValueError): review_semantics(a, row)

    def test_group_speaker_and_renamed_content_leakage(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); a = root/'a.bin'; b = root/'b.bin'; a.write_bytes(b'a'); b.write_bytes(b'b')
            rows = [dict(source_id='a', source_group='g', role='fit', media=str(a), source_sha256=sha256(a), bounds_s=[0, 10]),
                    dict(source_id='b', source_group='g', role='dev', media=str(b), source_sha256=sha256(b), bounds_s=[0, 10])]
            path = root/'manifest.json'
            for mode in ('group', 'speaker', 'content'):
                copied = copy.deepcopy(rows)
                if mode != 'group': copied[1]['source_group'] = 'other'
                if mode == 'speaker':
                    for row in copied: row['speaker_groups'] = ['same-speaker']
                if mode == 'content': copied[1].update(media=str(a), source_sha256=sha256(a))
                path.write_text(json.dumps(dict(schema=SCHEMA, sources=copied)))
                with self.assertRaises(ValueError): load_cohort(path)

    def test_stratified_split_is_deterministic_and_grouped(self):
        rows = [dict(source_group=f'{label}_{i}', outcome_stratum=label) for label in ('contact', 'control') for i in range(10)]
        result = assign_roles(rows)
        self.assertEqual(result, assign_roles(rows))
        for label in ('contact', 'control'):
            self.assertEqual([sum(r['role'] == role and r['outcome_stratum'] == label for r in result) for role in ('fit','dev','final')], [6,2,2])


class ResponseSpeechTests(unittest.TestCase):
    def test_prefix_cache_never_requests_future_and_binds_original_recording(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); media = root/'recording'; media.write_bytes(b'original')
            calls = []
            class Encoder:
                provenance = dict(frozen_encoders=True)
                def encode(self, path, start, end):
                    calls.append((start, end)); return np.ones(780, np.float32), True, 'ta', 'fixture'
            cache = root/'speech.npz'
            cache_speech(media, cache, 0, 10, encoder=Encoder())
            arrays = load_speech_cache(cache, sha256(media))
            self.assertTrue(all(b-a <= 6 for a,b in calls)); self.assertEqual(calls[-1], (4., 10.))
            self.assertTrue((arrays['prefix_end'] == arrays['t']).all())
            with self.assertRaises(ValueError): load_speech_cache(cache, 'unrelated-recording')

    def test_native_audio_is_cropped_before_resampling(self):
        full = np.arange(40, dtype=np.float32)
        class Frame:
            pts = 0; time_base = 1.; layout = types.SimpleNamespace(channels=[0]); format = types.SimpleNamespace(is_planar=True)
            def to_ndarray(self): return full[None]
        class Container:
            streams = types.SimpleNamespace(audio=[types.SimpleNamespace(codec_context=types.SimpleNamespace(sample_rate=10))])
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def seek(self, *args, **kwargs): pass
            def decode(self, stream): return iter([Frame()])
        signal = types.SimpleNamespace(resample_poly=lambda x, up, down: x.copy())
        with patch.dict('sys.modules', {'av': types.SimpleNamespace(open=lambda p: Container()),
                                      'scipy': types.SimpleNamespace(signal=signal), 'scipy.signal': signal}):
            before, _ = audio_prefix('fixture', 0, 2, sample_rate=10)
            full[20:] += 10000
            after, _ = audio_prefix('fixture', 0, 2, sample_rate=10)
        np.testing.assert_array_equal(before, after)


class ResponseEvaluationTests(unittest.TestCase):
    def recording(self):
        result = []
        for i in range(50):
            t = i/5
            high = 2.5 <= t <= 4.
            result.append(dict(source_id='a', source_group='parent', t_s=t, segment_id=0, track_ids=[1,2],
                risk_scores=[.1,.2,.9 if high else .1], valid_pose=True, target_mask=[False]*3,
                targets=[0]*3, physical_score=None, verbal_score=None, language=''))
        return result

    def test_episode_matching_and_unobservable_events_are_misses(self):
        records = self.recording(); review = dict(contact_s=5., contact_state='confirmed_visible', coverage_s=[[0,10]])
        rows = [dict(source_id='a', source_group='parent', review=review)]
        report = continuous_report(records, rows, .5)
        self.assertEqual(report['detected'], 1); self.assertEqual(len(warning_episodes(records, .5)), 1)
        self.assertEqual(report['first_warning_detected'], 1)
        self.assertEqual(report['first_warning_recall'], 1.)
        for r in records: r['valid_pose'] = False; r['risk_scores'] = None
        missed = continuous_report(records, rows, .5)
        self.assertEqual(missed['events'], 1); self.assertEqual(missed['detected'], 0)
        self.assertEqual(missed['first_warning_detected'], 0)

    def test_repeated_warning_does_not_count_as_timely_first_warning(self):
        records = self.recording()
        for row in records:
            high = .6 <= row['t_s'] <= 1.6 or 6.4 <= row['t_s'] <= 7.6
            row['risk_scores'][2] = .9 if high else .1
        rows = [dict(source_id='a', source_group='parent',
            review=dict(contact_s=9., contact_state='confirmed_visible', coverage_s=[[0,10]]))]
        report = continuous_report(records, rows, .5)
        self.assertEqual(report['detected'], 1)
        self.assertEqual(report['first_warning_detected'], 0)
        self.assertEqual(report['premature_first_warnings'], 1)

    def test_threshold_budget_is_not_claimed_from_short_contexts(self):
        records = self.recording(); rows = [dict(source_id='a', source_group='parent',
            review=dict(contact_s=5., contact_state='confirmed_visible', coverage_s=[[0,10]]))]
        selected = select_threshold(records, rows)
        self.assertFalse(selected['budget_supported'])
        current = continuous_report(records, rows, .5)
        paired = paired_bootstrap(current, current, repetitions=30)
        self.assertEqual(paired['paired_source_bootstrap_95'], [0.,0.])
        self.assertFalse(paired['established_improvement'])

    def test_missing_languages_are_reported_as_insufficient(self):
        result = classification_report(self.recording())
        for language in ('si', 'ta', 'en'):
            self.assertEqual(result['verbal_by_language'][language]['evidence_status'], 'insufficient_evidence')


class ResponseTrainingSmokeTests(unittest.TestCase):
    def test_training_freeze_and_final_data_gate_on_synthetic_fixture_only(self):
        torch.set_num_threads(2)
        temp_root = COMPONENT/'tmp'; temp_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='rcf_test_', dir=temp_root) as folder:
            root = Path(folder); rows = []; forms = [[], []]
            arrays, _ = fixture(n=151)
            for i, role in enumerate(('fit', 'fit', 'dev', 'dev', 'final', 'final')):
                media = root/f'media_{i}.bin'; media.write_bytes(f'fixture-{i}'.encode())
                cache = root/f'pose_{i}.npz'
                meta = dict(schema='c3_pose_sequences_v1', preprocessing=PoseConfig().metadata(),
                    source_sha256=sha256(media), sample_fps=15., extracted_start_s=0., extracted_end_s=10.)
                save_cache(cache, arrays, meta)
                row = dict(source_id=f's{i}', source_group=f'parent{i}', role=role, media=str(media),
                    source_sha256=sha256(media), bounds_s=[0,10], pose_cache=str(cache))
                rows.append(row)
                for j, who in enumerate(('A','B')): forms[j].append(raw_review(row, who, contact=6. if i % 2 == 0 else None))
            manifest = root/'cohort.json'; write_json(manifest, dict(schema=SCHEMA, sources=rows))
            paths = []
            for j in range(2):
                path = root/f'review{j}.json'; write_json(path, dict(manifest_sha256=sha256(manifest), records=forms[j])); paths.append(path)
            prepared = root/'prepared'; meta = prepare(manifest, paths, prepared)
            self.assertTrue(readiness(meta['summary'])['ready'])
            self.assertFalse((prepared/'final.npz').exists())
            with self.assertRaises(ValueError): WindowDataset(prepared, 'final')
            selected = fit(prepared, root/'fit', variant='temporal', epochs=1)
            checkpoint = root/'fit/model.pt'; policy = root/'fit/selection.json'
            _, ck, _ = load_selected(checkpoint, policy, prepared)
            self.assertFalse(ck['scientific_performance_established'])
            selected['threshold'] += .1; policy.write_text(json.dumps(selected))
            with self.assertRaises(ValueError): load_selected(checkpoint, policy, prepared)


if __name__ == '__main__':
    unittest.main()
