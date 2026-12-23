import numpy as np
import pytest
from src.entry_transition import Transition


def run_counts(counts, *, proposal=True, cut=False, gap=0):
    gate = Transition()
    for i, n in enumerate(counts):
        final = i == len(counts) - 1
        boxes = np.tile([0., 0., 10., 20., .9], (n, 1))
        output = gate.step(i * .4 + gap * final, int(final and cut),
                           boxes, 100, False, final and proposal)
    return output


def test_entry():
    modes = run_counts([0, 0, 0, 1])
    assert 'entry' in modes and 'transition' in modes and 'v1_entry' not in modes


def test_pair_only():
    modes = run_counts([1, 1, 1, 2])
    assert 'entry' not in modes and 'transition' in modes


def test_no_proposal():
    assert not run_counts([0, 0, 0, 2], proposal=False)


@pytest.mark.parametrize('cut,gap', [(True, 0), (False, 1)])
def test_reset(cut, gap):
    assert 'transition' not in run_counts([0, 0, 0, 2], cut=cut, gap=gap)
