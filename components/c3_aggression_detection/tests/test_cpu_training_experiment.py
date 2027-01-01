import torch
import pytest

from src.vjepa_contact_probe import hard_negative_weights


def test_hard_negative_mining_keeps_source_balance_and_detaches_scores():
    weights = torch.tensor([.1, .1, .3, .5])
    labels = torch.tensor([0., 0., 0., 1.])
    probabilities = torch.tensor([.1, .9, .8, .9], requires_grad=True)
    result = hard_negative_weights(weights, labels, ['a', 'a', 'b', 'b'], probabilities, 3.)
    assert result[:2].sum().item() == pytest.approx(.2)
    assert result[1] > result[0]
    torch.testing.assert_close(result[2:], weights[2:])
    assert not result.requires_grad
    torch.testing.assert_close(hard_negative_weights(weights, labels, ['a', 'a', 'b', 'b'],
        probabilities, 0.), weights)


def test_hard_negative_mining_rejects_invalid_scores():
    with pytest.raises(ValueError):
        hard_negative_weights(torch.ones(1), torch.zeros(1), ['a'], torch.tensor([float('nan')]), 3.)
