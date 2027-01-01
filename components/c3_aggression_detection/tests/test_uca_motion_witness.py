import pytest
import torch
from src.uca_motion_witness import gate,calibrate


def test_semantic_max_per_source():
    assert calibrate([(torch.tensor([1.,2.,2.]),torch.tensor([4.,1.,6.])),
                      (torch.tensor([2.]),torch.tensor([2.]))])==(2.,2)


def test_no_evidence():
    with pytest.raises(ValueError):
        calibrate([(torch.tensor([-torch.inf]),torch.tensor([1.]))])
    with pytest.raises(ValueError):
        calibrate([(torch.tensor([1.]),torch.tensor([]))])


def test_rejection_does_not_start_cooldown():
    sem=torch.ones(5)
    motion=torch.tensor([torch.nan,.5,1.,1.,1.])
    t=[0.,1.,2.,3.,7.]
    assert gate(t,sem,motion,.1,.5)==[2.,7.]
    assert gate(t[:3],sem[:3],motion[:3],.1,.5)==[2.]
    assert gate(t,sem,motion,1.,.5)==[]


def test_fail_closed():
    with pytest.raises(ValueError):
        gate([],torch.ones(1),torch.ones(1),1.,1.)
    with pytest.raises(ValueError):
        gate([0],torch.ones(1),torch.ones(1),float('nan'),1.)
