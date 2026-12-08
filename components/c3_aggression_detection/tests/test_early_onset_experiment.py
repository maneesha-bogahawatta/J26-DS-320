from collections import Counter

import pytest
import torch

from src.advanced_experiment import build_model
from src.early_onset_cohort import fresh_contexts
from src.early_onset_experiment import onset_target, role_assignment, select


def test_fit_masks_ambiguous_and_late_onset_targets():
    assert onset_target(8., 10., 12., training=True) == 1
    assert onset_target(6., 10., 12., training=True) == 0
    assert onset_target(7., 10., 12., training=True) is None
    assert onset_target(9.8, 10., 12., training=True) is None
    assert onset_target(10., 10., 12., training=False) is None
    assert onset_target(9., 10., 12., training=False) == 1
    assert onset_target(9.8, 10., 12., training=False) == 0
    assert onset_target(9.5, None, 12., training=True) is None


def test_source_group_cannot_cross_training_roles():
    rows = {key: {'leakage_group': 'duplicate'} for key in ('a', 'b')}
    with pytest.raises(ValueError, match='group crosses fitting'):
        role_assignment(rows, rows, {'a': 'fit'}, {'b': 'dev'})


def test_fresh_context_selection_excludes_protected_roles_and_duplicate_groups():
    rows = {key: dict(video_id=key, split=split, leakage_group=group, duration_s='20',
        intervals=intervals, annotation_status='weak') for key, split, group, intervals in (
        ('f_new', 'val', 'fight', '[[10, 11]]'), ('f_reupload', 'val', 'fight', '[[10, 11]]'),
        ('f_old', 'val', 'previous', '[[10, 11]]'), ('f_test', 'test', 'test', '[[10, 11]]'),
        ('f_conflicting', 'val', 'conflict', '[]'), ('n_new', 'val', 'normal', '[]'))}
    selected = [job['video_id'] for job in fresh_contexts(rows, {'previous'}, 8)]
    assert set(selected) <= {'f_new', 'f_reupload', 'n_new'}
    assert Counter(rows[key]['leakage_group'] for key in selected) == {'fight': 1, 'normal': 1}


def test_additional_validation_context_can_start_at_video_beginning():
    row = dict(video_id='f_new', split='val', leakage_group='new', duration_s='10',
        intervals='[[5, 7]]', annotation_status='weak')
    assert fresh_contexts({'f_new': row}, set(), 8) == []
    assert fresh_contexts({'f_new': row}, set(), 8, minimum_prehistory=4.25) == [
        dict(video_id='f_new', onset_s=5., start_s=0., end_s=8.)]


def test_threshold_selection_checks_issued_warning_and_negative_budget():
    def context(onset):
        return dict(start=6., end=11., onset=onset, video_id=str(onset), records=[
            dict(t_s=time, valid_pose=True, segment_id=0, ids=[1, 2]) for time in (7., 7.2, 7.4)])

    positive, negative = context(10.), context(None)
    positive_scores = [(.8, .1)]*3
    negative_scores = [(.65, .1)]*3
    objective, report = select([positive_scores, negative_scores], [positive, negative],
        dict(off_target_notifications=0, no_fight_notifications=0))
    assert .65 < objective[-1] <= .8
    assert report['one_to_three_second_check']['warned_contexts'] == 1
    assert report['no_fight_notifications'] == 0


def test_runtime_variant_preserves_active_head_and_loads_strictly():
    model = build_model('early_onset_ubi').eval()
    reloaded = build_model('early_onset_ubi').eval()
    reloaded.load_state_dict(model.state_dict(), strict=True)
    skeleton = torch.rand(1, 12, 17, 2, 3)
    temporal = torch.ones(1, 12, dtype=torch.bool)
    joint = torch.ones(1, 12, 17, 2, dtype=torch.bool)
    times = torch.arange(12, dtype=torch.float32)[None, :]/15
    with torch.inference_mode():
        expected = model.baseline(skeleton, temporal, joint)['fight_logits']
        result = reloaded(skeleton, temporal, joint, times)
    assert torch.equal(expected, result['fight_logits'])
    assert torch.isfinite(result['weak_onset_logits']).all()
