import pytest
from types import SimpleNamespace

from src.vjepa_contact_probe import temporal_ranking_pairs
from src import cpu_pairwise_experiment


def test_rank_pairs_do_not_cross_contexts_scenes_or_use_later_negative_observations():
    # Labels come only from fitting windows. A negative after the positive must
    # not be misinterpreted as a pre-onset comparison example.
    labels = [0, 1, 0, 0, 1, 0, 1]
    timeline = [('a', 0, 1.), ('a', 0, 3.), ('a', 0, 4.),
        ('b', 0, 1.), ('b', 1, 3.), ('c', 0, 2.), ('c', 0, 4.)]
    assert temporal_ranking_pairs(labels, timeline) == [([1], [0]), ([6], [5])]
    with pytest.raises(ValueError):
        temporal_ranking_pairs([0], [('a', 0, float('nan'))])


def test_baseline_only_replay_cannot_fit_or_select_thresholds(monkeypatch):
    observed = []
    def forbidden(*args, **kwargs):
        raise AssertionError('A diagnostics-only run attempted model fitting')
    monkeypatch.setattr(cpu_pairwise_experiment, 'run', forbidden)
    monkeypatch.setattr(cpu_pairwise_experiment, 'diagnose_trials', lambda args: observed.append(args))
    args = SimpleNamespace(diagnose_only=True)
    cpu_pairwise_experiment.execute(args)
    assert observed == [args]
