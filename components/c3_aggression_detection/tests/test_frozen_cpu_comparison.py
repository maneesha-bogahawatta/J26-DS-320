import pytest

from src.foundation_io import sha256
from src.frozen_cpu_comparison import validate_control_sources, validate_frozen_plan


def test_models_changed_after_prospective_freeze_cannot_be_evaluated_as_original(tmp_path):
    baseline = tmp_path/'baseline.pt'
    candidate = tmp_path/'candidate.pt'
    baseline.write_bytes(b'baseline fixture')
    candidate.write_bytes(b'candidate fixture')
    plan = dict(frozen_policies={str(path): sha256(path) for path in (baseline, candidate)})
    validate_frozen_plan(plan, [candidate, baseline])
    with pytest.raises(ValueError, match='exactly match'):
        validate_frozen_plan(plan, [baseline])
    candidate.write_bytes(b'changed threshold or weights')
    with pytest.raises(ValueError, match='frozen before collection'):
        validate_frozen_plan(plan, [candidate, baseline])


def test_protected_sources_and_weak_fight_intervals_cannot_inflate_negative_exposure():
    context = dict(video_id='normal_a', group='group_a', role='external_evaluation')
    row = dict(split='val', annotation_status='weak', intervals='[]', leakage_group='group_a')
    labels = dict(normal_a=dict(contact_s=None))
    validate_control_sources([context], labels, dict(normal_a=row))
    for changed in (dict(row, split='test'), dict(row, split='train'),
            dict(row, intervals='[[1.0, 3.0]]'), dict(row, annotation_status='uncertain')):
        with pytest.raises(ValueError, match='no-fight validation'):
            validate_control_sources([context], labels, dict(normal_a=changed))
