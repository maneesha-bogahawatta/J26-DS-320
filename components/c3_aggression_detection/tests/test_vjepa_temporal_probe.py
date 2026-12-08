import numpy as np

from src.vjepa_temporal_probe import causal_pairs


def test_reference_uses_only_available_past_windows_in_same_scene():
    records = [dict(t_s=t, segment_id=scene) for t, scene in
        ((0., 0), (.4, 0), (.8, 0), (1.2, 0), (1.6, 1), (2.4, 1), (4.5, 1))]
    embedded_indices = np.array([0, 1, 3, 4, 5, 6])
    current, previous, lag = causal_pairs(records, embedded_indices)

    # The skipped .8-second decision cannot be used as a reference. The
    # first new-scene decision cannot pair with an observation before the cut.
    assert current.tolist() == [2, 4]
    assert previous.tolist() == [0, 3]
    np.testing.assert_allclose(lag, [1.2, .8])
