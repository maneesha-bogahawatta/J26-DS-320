import pytest

from src.predict_advanced import CausalDecision


def test_faster_confirmation_preserves_scene_reset_and_missing_evidence():
    policy = CausalDecision([.8, 1.000001], alpha=.75, confirmation_window=2)
    assert not policy.update(0., (.9,0.), True, 0, [1])[2]
    assert policy.update(.4, (.9,0.), True, 0, [1])[2]
    assert not policy.update(.8, (.9,0.), True, 1, [1])[2]
    assert not policy.update(1.2, None, False, 1, [1])[2]
    assert not policy.update(1.6, (.9,0.), True, 1, [1])[2]
    assert policy.update(2., (.9,0.), True, 1, [1])[2]


def test_default_confirmation_keeps_three_observation_warmup():
    policy = CausalDecision([.8, 1.000001])
    assert not policy.update(0., (.9,0.), True, 0)[2]
    assert not policy.update(.4, (.9,0.), True, 0)[2]
    assert policy.update(.8, (.9,0.), True, 0)[2]
    with pytest.raises(ValueError, match='Confirmation'):
        CausalDecision([.8,1.], confirmation_window=1)
