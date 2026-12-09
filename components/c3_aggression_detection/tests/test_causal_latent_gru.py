import numpy as np
import torch

from src.causal_latent_gru import CausalLatentGRU, future_targets, histories
from src.prepare_dense_sequence_inputs import select_fit
from src.vjepa21_extract import matched_windows
from src import train_causal_gru


def test_past_histories_unchanged_by_future_and_reset_on_gaps_and_scenes():
    records = [dict(t_s=t, segment_id=scene) for t, scene in ((0., 0), (.4, 0), (.8, 0), (1.2, 1), (4., 1))]
    latent = np.arange(10, dtype=np.float32).reshape(5, 2)
    x, lengths = histories(records, np.arange(5), latent)
    prefix, _ = histories(records[:3], np.arange(3), latent[:3])
    np.testing.assert_array_equal(prefix, x[:3])
    assert lengths.tolist() == [1, 2, 3, 1, 1]
    np.testing.assert_array_equal(x[3, 0, :-1], latent[3])
    assert not x[3, 1:].any()
    target, valid = future_targets(records, np.arange(5), latent)
    assert valid.tolist() == [True, False, False, False, False]
    np.testing.assert_array_equal(target[0], latent[2])


def test_gru_does_not_read_padded_future_slots():
    torch.manual_seed(9)
    model = CausalLatentGRU(dimensions=2, hidden=4).eval()
    x = torch.randn(2, 5, 3)
    lengths = torch.tensor([2, 5])
    changed = x.clone()
    changed[0, 2:] = 10000.
    with torch.inference_mode():
        original = model(x, lengths)
        altered = model(changed, lengths)
    for a, b in zip(original, altered):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_inference_never_constructs_future_training_targets(monkeypatch):
    monkeypatch.setattr(train_causal_gru, 'load_features', lambda *args:
        (np.arange(2), np.ones((2, 2), np.float32)))
    def forbidden(*args):
        raise AssertionError('Inference accessed future targets')
    monkeypatch.setattr(train_causal_gru, 'future_targets', forbidden)
    context = dict(records=[dict(t_s=0., segment_id=0), dict(t_s=.4, segment_id=0)])
    projection = dict(mean=torch.zeros(2), scale=torch.ones(2), basis=None)
    data = train_causal_gru.tables([context], None, None, projection)
    assert not data[0]['future_mask'].any()


def test_dense_selection_never_uses_dev_or_test_roles_or_duplicate_groups():
    def context(key, group, role, onset):
        return dict(video_id=key, group=group, role=role, onset=onset, start=0.)
    rows = [context('fit_fight', 'a', 'fit', 8.), context('alias', 'a', 'fit', 8.),
        context('fit_normal', 'b', 'fit', None), context('dev', 'c', 'dev', 8.),
        context('protected', 'd', 'external_evaluation', 8.), context('too_short', 'e', 'fit', 2.)]
    result = select_fit(rows, 1)
    assert {c['group'] for c in result} == {'a', 'b'}
    assert all(c['role'] == 'fit' for c in result)


def test_partial_feature_reuse_requires_exact_pixels_and_matching_cutoff(tmp_path):
    def archive(path, blob, indices, windows):
        with path.open('xb') as stream:
            np.savez(stream, jpeg=np.frombuffer(blob, np.uint8), offsets=np.arange(len(blob)+1),
                decision_indices=np.array(indices), clip_frames=np.array(windows))
    old, new = tmp_path/'old.npz', tmp_path/'new.npz'
    archive(old, b'abcdefgh', [3], [list(range(8))])
    archive(new, b'abcdefghX', [3, 4], [list(range(8)), list(range(1, 9))])
    indices, matches = matched_windows(new, old, np.array([3]))
    assert indices.tolist() == [3, 4] and matches == {0: 0}
    changed = tmp_path/'changed.npz'
    archive(changed, b'abcdefgX', [3], [list(range(8))])
    assert matched_windows(changed, old, np.array([3]))[1] == {}
