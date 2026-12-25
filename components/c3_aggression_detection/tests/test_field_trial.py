import numpy as np
import torch
import cv2
from src import field_trial as m


def test_opposing_motion_and_periphery():
    field=torch.zeros((2,18,32,2))
    field[1,2:6,1,0]=30
    field[1,2:6,4,0]=-30
    valid=torch.ones(2,dtype=torch.bool)
    seg=torch.zeros(2,dtype=torch.long)
    x,ok=m.descriptors(field,valid,seg,'full')
    assert x[1,0]>0 and x[1,1]==0 and ok.tolist()==[False,True]
    assert torch.all(m.descriptors(field,valid,seg,'center')[0]==0)
    assert m.interaction(-field)[1,1]>0


def test_consistent_pan_is_not_convergence():
    field=torch.ones((4,18,32,2))*45
    assert not m.interaction(field)[:,:2].any()


def test_unobservable_frames_and_cuts():
    valid=torch.tensor([False,True,True,True,False,True])
    segment=torch.tensor([0,0,0,1,1,1])
    x=torch.zeros((6,18,32,2))
    x[4]=40
    f,ok=m.descriptors(x,valid,segment,'full')
    assert ok.tolist()==[False,False,True,False,False,True]
    assert torch.all(f[5]==0)


def test_future_is_unused():
    gen=torch.Generator().manual_seed(4)
    x=torch.randn(14,18,32,2,generator=gen)*12
    v=torch.ones(14,dtype=torch.bool)
    s=torch.zeros(14,dtype=torch.long)
    for mode in m.MODES:
        short,_=m.descriptors(x[:7],v[:7],s[:7],mode)
        longer,_=m.descriptors(x,v,s,mode)
        assert torch.allclose(short,longer[:7])


def test_texture_and_static():
    flow=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
    gray=np.zeros((144,256),np.uint8)
    assert m.fc.measure(gray,gray,flow) is None
    x=np.random.default_rng(7).integers(0,256,(144,256),dtype=np.uint8)
    field=m.fc.measure(x,x,flow)
    assert field is not None and np.max(np.abs(field))<.1


def test_stream_respects_warmup_and_cooldown():
    from src.field_monitor import Stream
    import pytest
    head=dict(center=torch.zeros(10,dtype=torch.double),scale=torch.ones(10,dtype=torch.double),
              weight=torch.zeros(10,dtype=torch.double),bias=2.,level=1.)
    s=Stream(head)
    x=np.random.default_rng(3).integers(0,256,(144,256,3),dtype=np.uint8)
    emitted=[]
    for i in range(101):
        s.add(i,16,x)
        if i%8==0:
            score,alarm=s.score(i/16)
            assert (score is None)==(i<16)
            if alarm:
                emitted.append(i/16)
    assert emitted==[1.,6.]
    assert len(s.images)==3 and len(s.values)==9
    with pytest.raises(ValueError):
        s.add(102,16,x)


def test_recount_rejects_later_rescue():
    from src.field_audit import recount
    row=dict(key='case',cohort='fight',times=[1.,7.8],contact=10.,total=2,
             full_scores=[.8,.9],full=[1.,7.8])
    assert not recount(row,'full',.7)['timely']
