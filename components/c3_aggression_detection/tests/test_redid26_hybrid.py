import numpy as np
import pytest
import torch
from src.redid26_hybrid_cv import Head, Experiment, fit_chunks


def test_hybrid_roundtrip():
    x = np.array([[1.,0.],[0.,1.],[1.,1.]])
    c = dict(records=[dict(train_target=t) for t in (0,1,None)])
    head, counts = Experiment.fit([c], None, None, lambda *_: (range(3), x))
    assert counts == dict(negative=1, positive=1)
    assert len(head.z) == 2
    values = torch.from_numpy(x)
    torch.testing.assert_close(Head(head.state_dict())(values), head(values))
    assert torch.isfinite(head(values)).all()
    cache = {'A': (c,[0,2],values[:2],{})}
    _, scores = Experiment.predict(cache,['A'],dict(head.state_dict(), keys=['B']))
    assert scores[0][1] is None
    with pytest.raises(ValueError, match='overlap'):
        Experiment.predict(cache,['A'],dict(keys=['A']))


def test_hybrid_missing_class():
    with pytest.raises(ValueError, match='Missing'):
        fit_chunks([(1, torch.ones(2,3))])
