import numpy as np
import pytest
import torch
from src import uca_transport as ot,uca_video_cache as cache,uca_transfer_trial as trial


@pytest.mark.parametrize('fps',[25,30,29.97])
def test_prefix(fps):
    for end in (5.,10.2,130.):
        t=cache.schedule(end,fps)/fps
        assert len(t)>5 and np.all(t<end) and min(t)>=end-12


def test_balancing_and_order():
    x=torch.tensor([[1.,0.],[1.,.1],[0.,1.]],dtype=torch.double)
    y=torch.eye(2,dtype=torch.double)
    a=ot.transport(x,y)
    assert torch.allclose(a.sum(1),torch.ones(3,dtype=torch.double))
    assert torch.allclose(a.sum(0),torch.full((2,),1.5,dtype=torch.double))
    assert a[0,0]>a[0,1] and a[2,1]>a[2,0]
    assert torch.allclose(a.flip(0),ot.transport(x.flip(0),y))


def test_no_future_or_missing_caption():
    x=torch.randn(10,4)
    t=np.arange(10)*.4
    with pytest.raises(ValueError):
        ot.example(x,t,[0]*10,3.6,torch.zeros(4))
    with pytest.raises(ValueError):
        ot.example(x,t,[0]*10,6,None)
    assert ot.example(x,t,list(range(10)),5,torch.ones(4)) is None


def test_duplicate_window():
    eye=torch.eye(5,dtype=torch.double)
    ids=torch.tensor([0,0,0,1,1])
    assert trial.matches(eye,eye,ids)==[0]
    assert trial.matches(eye[1:],eye,ids)==[]


def test_fit_and_causal_inference():
    g=torch.Generator().manual_seed(31)
    x=torch.randn(9,14,6,generator=g,dtype=torch.double)
    t=np.arange(14)*.4
    pos=[ot.example(v,t,[0]*14,5.6,v[5]) for v in x[:4]]
    normal=[ot.example(v,t,[0]*14) for v in x[4:8]]
    for mode in ot.MODES:
        w,a=ot.train(pos,normal,mode)
        z=ot.infer(x[8],t,[0]*14,w)
        assert torch.allclose(ot.infer(x[8,:9],t[:9],[0]*9,w),z[:9])
        assert torch.isneginf(z[:5]).all()


def test_exclude_ucf_test():
    f=cache.fetch
    excluded={f.Path(s.strip()).stem for s in (f.PILOT/'Anomaly_Test.txt').read_text().splitlines()}
    assert len(f.sources())==35
    assert not {r['source'] for r in f.sources()}&excluded
