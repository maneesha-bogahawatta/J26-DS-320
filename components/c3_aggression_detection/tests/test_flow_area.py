import pytest
import torch
from src import flow_area_trial as fa


def test_reversing_sample_order():
    x=torch.randn(5,9,12,12)
    y=x.reshape(5,3,3,12,12).flip(1).reshape_as(x)
    torch.testing.assert_close(fa.encode(x,'magnitude'),fa.encode(y,'magnitude'))
    a,b=fa.encode(x,'signed'),fa.encode(y,'signed')
    torch.testing.assert_close(a[:,:,:24],b[:,:,:24])
    torch.testing.assert_close(a[:,:,24:],-b[:,:,24:])
    assert a[:,:,24:].abs().max()>0


def test_mirror():
    x=torch.randn(3,9,12,12)
    torch.testing.assert_close(fa.encode(x,'signed').flip(1),fa.encode(fa.m.flip(x),'signed'))


def test_invalid_input():
    with pytest.raises(ValueError):
        fa.encode(torch.full((1,9,12,12),torch.nan),'signed')
