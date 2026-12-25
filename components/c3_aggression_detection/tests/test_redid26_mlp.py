import pytest
import torch
from src.redid26_mlp_cv import fit_chunks, Experiment
from src.redid26_paired_audit import outcome


def test_roundtrip():
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        x = torch.tensor([[0.,1.],[1.,1.]])
        head = fit_chunks([(0,x[:1]),(1,x[1:])])
        state = dict(head.state_dict(), keys=['train'])
        cache = {'test':({'records':[{}, {}, {}]}, [0,2],x,{})}
        _, scores = Experiment.predict(cache,['test'],state)
        assert scores[0][1] is None
        assert scores[0][::2] == pytest.approx(head(x).sigmoid().tolist())
        with pytest.raises(ValueError, match='overlap'):
            Experiment.predict(cache,['train'],state)
    finally:
        torch.set_num_threads(old)


def test_first_only():
    for times, label in [([], 'silent'),([6,8],'premature'),([7],'timely'),([9],'timely'),([9.5],'late')]:
        assert outcome(dict(warnings=times,contact_s=10)) == label
