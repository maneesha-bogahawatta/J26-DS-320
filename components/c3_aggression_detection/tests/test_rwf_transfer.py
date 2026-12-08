from pathlib import Path

import numpy as np
import pytest
import torch

from src import vjepa_contact_probe
from src.prepare_rwf_negatives import PREFIX, frame_overlap, source_group


def test_public_video_segments_stay_in_one_source_group_and_sparse_crops_are_screened():
    assert source_group(Path('K_7hT4N2QCE_0.avi')) == source_group(Path('K_7hT4N2QCE_3.avi'))
    assert source_group(Path('other_0.avi')) != source_group(Path('K_7hT4N2QCE_0.avi'))
    short = dict(textured_frames=8, hashes=['00', '01', '02', '03', '04', '05', '06', '07'])
    long = dict(textured_frames=8, hashes=short['hashes'], duration_s=100.)
    assert frame_overlap(short, long)
    assert not frame_overlap(dict(short, textured_frames=0), long)


def test_negative_transfer_changes_only_negative_class_mass(monkeypatch):
    captured = []
    monkeypatch.setattr(vjepa_contact_probe, 'fit_readout',
        lambda model, features, labels, weights, pairs, **kwargs: captured.append((labels, weights.clone())))
    contexts = [dict(group='ubi', records=[dict(train_target=1), dict(train_target=0)]),
        dict(group=PREFIX+'source', records=[dict(train_target=0), dict(train_target=0)])]

    def loader(context, directory, receipt):
        return np.arange(2), np.array([[1., 0.], [0., 1.]], np.float32)

    vjepa_contact_probe.fitted_head(contexts, None, None, feature_loader=loader,
        negative_domain_prefix=PREFIX, negative_domain_share=.25)
    labels, weights = captured[0]
    assert weights[labels == 1].sum().item() == pytest.approx(.5)
    assert weights[labels == 0].sum().item() == pytest.approx(.5)
    assert weights[2:].sum().item() == pytest.approx(.125)
    contexts[-1]['records'][0]['train_target'] = 1
    with pytest.raises(ValueError, match='exclusively negative'):
        vjepa_contact_probe.fitted_head(contexts, None, None, feature_loader=loader,
            negative_domain_prefix=PREFIX, negative_domain_share=.25)
