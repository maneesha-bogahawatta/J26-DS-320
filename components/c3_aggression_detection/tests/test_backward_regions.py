import numpy as np
import torch
import pytest
from src import backward_regions as b, backward_trial as trial


def test_known_translation_without_reading_earlier_labels():
    im=np.random.default_rng(3).integers(0,255,(80,120),dtype=np.uint8)
    frames={i:np.roll(im,i,axis=1) for i in range(6)}
    out=b.walk(frames,[0]*6,5,[35,20,40,40],{0,2})
    assert sorted(out)==[0,2]
    assert b.overlap(out[0]['rect'],[30,20,40,40])>.95


def test_cut_terminates_backward_path():
    im=np.random.default_rng(4).integers(0,255,(80,120),dtype=np.uint8)
    out=b.walk([im]*4,[0,0,1,1],3,[25,15,50,50],{0,1,2})
    assert set(out)=={2}


def test_no_artificial_region_on_blank_frame():
    im=np.zeros((80,100),dtype=np.uint8)
    assert b.walk([im,im],[0,0],1,[10,10,30,30],{0})=={}


def test_proposals_restricted_to_train_and_half_weight():
    pack=(torch.ones(1,1),torch.ones(1,44),torch.tensor([.5]))
    data={'train':(torch.zeros(1,1),torch.tensor([3.]),5.,None,[30])}
    item=dict(rect=[20,30,30,50],seed=40,frame=30,support=6)
    inputs={'train':{'0':[item]},'held':{'invalid':[]}}
    groups=trial.augment(([],[],[pack]),['train'],data,inputs)
    assert len(groups[2])==2
    assert groups[2][1][2].item()==groups[2][0][2].item()*.5
    assert pack[2].item()==.5
    item['seed']=29
    with pytest.raises(ValueError):
        trial.augment(([],[],[pack]),['train'],data,inputs)


def test_overlap_boundaries():
    assert b.overlap([1,1,2,2],[3,1,2,2])==0
    assert b.overlap([1,1,2,2],[1,1,2,2])==1


def test_threshold_only_training_negatives(monkeypatch):
    from src import backward_calibration as cal
    monkeypatch.setattr(cal.g.pm,'predict',lambda nets,x:(x,None))
    def stream(values,c):
        return torch.tensor(values),torch.tensor([1.,5.]),c,None,None
    data={'a':stream([2.,3.],None),'b':stream([4.,99.],7.),'held':stream([90.,90.],None)}
    assert cal.thresholds([],dict(level=1.,train=['a','b']),data)==dict(normal=3.,strict=4.)


def test_order_check_requires_causal_history():
    from src import backward_guard as guard
    x=torch.randn(2,9,18,32)
    loc=torch.tensor([[0,0],[20,6]])
    assert not guard.flags(x,[0.,.4],[0,0],loc).any()
