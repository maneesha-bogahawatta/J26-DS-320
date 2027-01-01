import pytest
import torch
import numpy as np
from src import region_witness as w,region_attribution as a,region_specificity as s


def test_crops_use_same_elevation():
    im=np.arange(360*640,dtype=np.float32).reshape(360,640)
    for x in range(0,21,2):
        for y in range(0,7,2):
            p=w.focus(im,[x,y],0)
            q=w.focus(im,s.opposite([x,y]),0)
            assert p.shape==q.shape==(240,240)
            assert abs(p[0,0]-q[0,0])>=200
            assert w.focus(im,[x,y],40).shape==(320,320)


def test_equal_context_cannot_support_spatial_claim():
    result=s.accept(torch.ones(3,4))
    assert result['language'] and not result['spatial'] and not result['specific']


def test_negative_voting_and_past():
    scores=torch.tensor([[1.,1.,1.,-2.],[0.,0.,0.,-3.],[0.,0.,1.,-3.]])
    out=s.accept(scores)
    assert out['spatial'] and not out['rising'] and not out['specific']
    scores[0,1]=float('nan')
    with pytest.raises(ValueError):
        s.accept(scores)


def test_mask_frame_coordinates_and_padding():
    mask=a.masks([[[0,0,20,20]],[],[[620,340,20,20]]])
    assert mask.shape==(9,18,32)
    assert mask.sum()==24 and mask[0,0,0] and mask[-1,-1,-1]
    assert not mask[3:6].any()
    with pytest.raises(ValueError):
        a.masks([[],[],[[20,10,-1,2]]])


def test_missing_regions_are_unscored():
    assert a.measure([],torch.zeros(9,18,32),[[],[],[]],0.) is None
